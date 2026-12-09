"""DermNet — mô hình chính, tự thiết kế, train từ đầu.

Kiến trúc (xem docs/architecture-research.md, docs/baseline-analysis.md):

  ảnh ─ Stem (2× conv3x3 s2) ─ Stage1 ─ Stage2 ─ Stage3 ─ Stage4 (+ MHSA) ─┬─ Attention pooling (giám sát bằng mask)
                                 │        │        │         │            ├─ GeM pooling
                                 └────────┴────────┴─────────┴─ FPN ─ mask │
  metadata ─ MLP ─────────────────────────────── (FiLM ở stage 3-4 | concat ở head) ─ FC ─ 8 lớp

  LesionBlock: depthwise ĐA TỈ LỆ (7x7 d1 | 5x5 d2 | 5x5 d3) → BN → MLP 1x1 (×4, GELU) → SE → layer-scale → drop-path → +x

Mọi thành phần đều có công tắc trong config để chạy ablation:
  multiscale, se, attn_blocks, seg_head, attn_pool, meta_fusion (none|concat|film), drop_path
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dermnet.data.meta import META_DIM, META_FIELDS, drop_metadata


# ----------------------------------------------------------------------------- khối cơ bản
class DropPath(nn.Module):
    """Stochastic depth: bỏ ngẫu nhiên cả nhánh residual của một mẫu khi train."""

    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep


class SqueezeExcite(nn.Module):
    """Channel attention — cho mạng tự cân trọng số các kênh (màu sắc, kết cấu)."""

    def __init__(self, c, rd=0.25):
        super().__init__()
        h = max(8, int(c * rd))
        self.fc1, self.fc2 = nn.Conv2d(c, h, 1), nn.Conv2d(h, c, 1)

    def forward(self, x):
        s = x.mean((2, 3), keepdim=True)
        return x * torch.sigmoid(self.fc2(F.gelu(self.fc1(s))))


class MultiScaleDW(nn.Module):
    """Depthwise conv đa tỉ lệ: chia kênh làm 3 nhóm với trường nhìn 7 / 9 / 13 px
    (chấm-hạt nhỏ / mạng sắc tố / vệt-cấu trúc lớn). Gần như không tốn thêm tham số so với 1 nhánh 7x7."""

    def __init__(self, c, multiscale=True):
        super().__init__()
        if not multiscale:
            self.splits = [c]
            self.convs = nn.ModuleList([nn.Conv2d(c, c, 7, padding=3, groups=c)])
            return
        c1 = c // 3
        c2 = c // 3
        self.splits = [c - c1 - c2, c1, c2]
        specs = [(7, 1), (5, 2), (5, 3)]  # (kernel, dilation)
        self.convs = nn.ModuleList([
            nn.Conv2d(ci, ci, k, padding=d * (k - 1) // 2, dilation=d, groups=ci)
            for ci, (k, d) in zip(self.splits, specs)])

    def forward(self, x):
        if len(self.convs) == 1:
            return self.convs[0](x)
        xs = torch.split(x, self.splits, dim=1)
        return torch.cat([conv(xi) for conv, xi in zip(self.convs, xs)], dim=1)


class LesionBlock(nn.Module):
    def __init__(self, c, drop_path=0.0, multiscale=True, se=True, expand=4, ls_init=1e-6):
        super().__init__()
        self.dw = MultiScaleDW(c, multiscale)
        self.norm = nn.BatchNorm2d(c)
        self.pw1 = nn.Conv2d(c, c * expand, 1)
        self.pw2 = nn.Conv2d(c * expand, c, 1)
        self.se = SqueezeExcite(c) if se else nn.Identity()
        self.gamma = nn.Parameter(ls_init * torch.ones(1, c, 1, 1))
        self.drop = DropPath(drop_path)

    def forward(self, x):
        y = self.pw2(F.gelu(self.pw1(self.norm(self.dw(x)))))
        return x + self.drop(self.gamma * self.se(y))


class ResBlock(nn.Module):
    """Khối residual 3×3 (DermNet v2): conv-BN-ReLU → conv-BN → SE → (+ shortcut) → ReLU.

    - Đa tỉ lệ (tùy chọn): conv thứ hai chia đôi kênh, nửa dilation 1, nửa dilation 2 (trường nhìn 3 và 5 px).
    - Giảm kích thước kiểu ResNet-D: shortcut = AvgPool + conv 1×1 (giữ thông tin tốt hơn conv 1×1 stride 2).
    - BN cuối nhánh khởi tạo γ = 0 → lúc đầu mỗi khối là hàm đồng nhất, mạng sâu train ổn định hơn.
    """

    def __init__(self, cin, cout, stride=1, se=True, multiscale=False, drop_path=0.0, shortcut="avg"):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        if multiscale:
            h = cout // 2
            self.conv2 = nn.ModuleList([nn.Conv2d(cout, h, 3, 1, 1, bias=False),
                                        nn.Conv2d(cout, cout - h, 3, 1, 2, dilation=2, bias=False)])
        else:
            self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.se = SqueezeExcite(cout) if se else nn.Identity()
        self.short = nn.Identity()
        if stride != 1 or cin != cout:
            if shortcut == "avg":   # ResNet-D
                self.short = nn.Sequential(nn.AvgPool2d(stride) if stride > 1 else nn.Identity(),
                                           nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))
            else:                   # ResNet gốc: conv 1×1 stride 2
                self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
        self.drop = DropPath(drop_path)

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)), inplace=True)
        y = torch.cat([c(y) for c in self.conv2], 1) if isinstance(self.conv2, nn.ModuleList) else self.conv2(y)
        y = self.se(self.bn2(y))
        return F.relu(self.short(x) + self.drop(y), inplace=True)


class AttnBlock(nn.Module):
    """Transformer block nhẹ cho stage cuối (8×8 token). Vị trí mã hóa bằng depthwise conv (CPVT)
    → không phụ thuộc kích thước ảnh, fine-tune ở độ phân giải cao không cần nội suy."""

    def __init__(self, c, heads=8, drop_path=0.0, ls_init=1e-6):
        super().__init__()
        self.pos = nn.Conv2d(c, c, 3, padding=1, groups=c)
        self.n1, self.n2 = nn.LayerNorm(c), nn.LayerNorm(c)
        self.qkv, self.proj = nn.Linear(c, 3 * c), nn.Linear(c, c)
        self.mlp = nn.Sequential(nn.Linear(c, 4 * c), nn.GELU(), nn.Linear(4 * c, c))
        self.heads = heads
        self.g1 = nn.Parameter(ls_init * torch.ones(c))
        self.g2 = nn.Parameter(ls_init * torch.ones(c))
        self.drop = DropPath(drop_path)

    def forward(self, x):
        x = x + self.pos(x)
        b, c, h, w = x.shape
        t = x.flatten(2).transpose(1, 2)  # B, N, C
        q, k, v = self.qkv(self.n1(t)).reshape(b, h * w, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, h * w, c)
        t = t + self.drop(self.g1 * self.proj(a))
        t = t + self.drop(self.g2 * self.mlp(self.n2(t)))
        return t.transpose(1, 2).reshape(b, c, h, w)


class GeM(nn.Module):
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(p))
        self.eps = eps

    def forward(self, x):
        x = x.float().clamp(min=self.eps).pow(self.p)
        return x.mean((2, 3)).pow(1.0 / self.p)


class AttentionPool(nn.Module):
    """Pooling theo bản đồ chú ý học được A (softmax trên không gian).
    Khi có mask thật, A được kéo về phía vùng tổn thương bằng loss KL (xem losses.py) → mô hình nhìn vào
    tổn thương thay vì viền tối / thước đo / miếng dán."""

    def __init__(self, c):
        super().__init__()
        self.score = nn.Sequential(nn.Conv2d(c, c // 4, 1), nn.GELU(), nn.Conv2d(c // 4, 1, 1))

    def forward(self, x):
        logits = self.score(x).float().flatten(1)          # B, HW
        logA = torch.log_softmax(logits, dim=1)
        pooled = torch.einsum("bn,bcn->bc", logA.exp(), x.float().flatten(2))
        return pooled, logA.view(x.shape[0], 1, *x.shape[2:])


class SegDecoder(nn.Module):
    """FPN nhẹ: gộp 4 stage → mask tổn thương ở 1/4 độ phân giải (nhiệm vụ phụ).

    Mỗi nhánh vào được chuẩn hóa (BN) và cả decoder chạy fp32: bản đầu không chuẩn hóa, cộng dồn đặc trưng
    thô của 4 stage → giá trị ~36.000, sát ngưỡng fp16 (65.504) → loss NaN ở epoch 16 (lần chạy AWS v1)."""

    def __init__(self, dims, c=64):
        super().__init__()
        self.lat = nn.ModuleList([nn.Sequential(nn.Conv2d(d, c, 1, bias=False), nn.BatchNorm2d(c)) for d in dims])
        self.smooth = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c), nn.GELU(),
                                    nn.Conv2d(c, 1, 1))

    def forward(self, feats):
        with torch.autocast(device_type=feats[0].device.type, enabled=False):
            feats = [f.float() for f in feats]
            y = self.lat[-1](feats[-1])
            for f, lat in zip(reversed(feats[:-1]), reversed(self.lat[:-1])):
                y = F.interpolate(y, size=f.shape[2:], mode="bilinear", align_corners=False) + lat(f)
            return self.smooth(y)


class FiLM(nn.Module):
    """Metadata điều chỉnh feature map: x * (1 + γ) + β (γ, β sinh từ metadata; khởi tạo = 0 → ban đầu không đổi)."""

    def __init__(self, meta_c, c):
        super().__init__()
        self.lin = nn.Linear(meta_c, 2 * c)

    def forward(self, x, e):
        g, b = self.lin(e).chunk(2, dim=1)
        return x * (1 + g[:, :, None, None]) + b[:, :, None, None]


# ----------------------------------------------------------------------------- mô hình
class DermNet(nn.Module):
    def __init__(self, num_classes, dims=(48, 96, 192, 384), depths=(2, 2, 6, 2), drop_path=0.1,
                 multiscale=True, se=True, attn_blocks=1, seg_head=True, attn_pool=True,
                 meta_fusion="concat", meta_hidden=64, head_dropout=0.3, ls_init=1e-6,
                 backbone="lesion", multiscale_stages=(2, 3), stem="deep", shortcut="avg", pool="gem",
                 zero_init_res=True, final_bnrelu=True, kc_head=False, kc_classes=(1, 2, 3)):
        """backbone: "lesion" (v1 — LesionBlock kiểu ConvNeXt) | "res" (v2 — ResBlock 3×3 residual).
        Với "res": dims/depths mặc định nên đặt [64,128,256,512] / [2,2,2,2] (trong config);
        multiscale áp cho các stage trong multiscale_stages (chỉ số 0-3).
        Các tùy chọn để dựng đúng ResNet-18 gốc làm nền (E6) rồi thêm từng thành phần:
          stem "deep" (3 conv 3×3, ResNet-C) | "resnet" (conv 7×7 + maxpool, gốc)
          shortcut "avg" (ResNet-D) | "conv" (gốc) · pool "gem" | "avg" (gốc)
          zero_init_res: γ=0 ở BN cuối mỗi khối · final_bnrelu: thêm BN+ReLU sau stage cuối"""
        super().__init__()
        self.backbone = backbone
        rates = torch.linspace(0, drop_path, sum(depths) + attn_blocks).tolist()
        self.downs, self.stages = nn.ModuleList(), nn.ModuleList()
        k = 0
        if backbone == "res":
            c0 = dims[0]
            if stem == "resnet":  # stem gốc ResNet: conv 7×7 s2 + maxpool → 1/4 độ phân giải
                self.stem = nn.Sequential(nn.Conv2d(3, c0, 7, 2, 3, bias=False), nn.BatchNorm2d(c0),
                                          nn.ReLU(inplace=True), nn.MaxPool2d(3, 2, 1))
            else:                 # stem 3 conv kiểu ResNet-C + maxpool
                self.stem = nn.Sequential(
                    nn.Conv2d(3, c0 // 2, 3, 2, 1, bias=False), nn.BatchNorm2d(c0 // 2), nn.ReLU(inplace=True),
                    nn.Conv2d(c0 // 2, c0 // 2, 3, 1, 1, bias=False), nn.BatchNorm2d(c0 // 2), nn.ReLU(inplace=True),
                    nn.Conv2d(c0 // 2, c0, 3, 1, 1, bias=False), nn.BatchNorm2d(c0), nn.ReLU(inplace=True),
                    nn.MaxPool2d(3, 2, 1))
            cin = c0
            for i, (d, n) in enumerate(zip(dims, depths)):
                self.downs.append(nn.Identity())
                blocks = [ResBlock(cin if j == 0 else d, d, stride=2 if (j == 0 and i > 0) else 1, se=se,
                                   multiscale=multiscale and i in multiscale_stages, drop_path=rates[k + j],
                                   shortcut=shortcut)
                          for j in range(n)]
                k += n
                cin = d
                if i == len(dims) - 1:
                    blocks += [AttnBlock(d, heads=max(1, d // 64), drop_path=rates[k + j], ls_init=ls_init)
                               for j in range(attn_blocks)]
                self.stages.append(nn.Sequential(*blocks))
            # đặc trưng cuối: BN + ReLU → không âm (GeM cần giá trị dương; v1 dùng BN rồi GeM kẹp mất phần âm)
            self.final_norm = (nn.Sequential(nn.BatchNorm2d(dims[-1]), nn.ReLU(inplace=True)) if final_bnrelu
                               else nn.Identity())
        else:
            self.stem = nn.Sequential(
                nn.Conv2d(3, dims[0] // 2, 3, 2, 1, bias=False), nn.BatchNorm2d(dims[0] // 2), nn.GELU(),
                nn.Conv2d(dims[0] // 2, dims[0], 3, 2, 1, bias=False), nn.BatchNorm2d(dims[0]))
            for i, (d, n) in enumerate(zip(dims, depths)):
                self.downs.append(nn.Identity() if i == 0 else
                                  nn.Sequential(nn.BatchNorm2d(dims[i - 1]), nn.Conv2d(dims[i - 1], d, 2, 2)))
                blocks = [LesionBlock(d, rates[k + j], multiscale, se, ls_init=ls_init) for j in range(n)]
                k += n
                if i == len(dims) - 1:
                    blocks += [AttnBlock(d, heads=max(1, d // 48), drop_path=rates[k + j], ls_init=ls_init)
                               for j in range(attn_blocks)]
                self.stages.append(nn.Sequential(*blocks))
            self.final_norm = nn.BatchNorm2d(dims[-1])

        self.meta_fusion = meta_fusion
        if meta_fusion != "none":
            self.meta = nn.Sequential(nn.Linear(META_DIM, meta_hidden), nn.LayerNorm(meta_hidden), nn.GELU(),
                                      nn.Dropout(0.1), nn.Linear(meta_hidden, meta_hidden), nn.GELU())
        empty = np.zeros(META_DIM, dtype=np.float32)
        empty[META_FIELDS.index("modality_dermoscopy")] = 1.0
        self.register_buffer("empty_meta", torch.from_numpy(drop_metadata(empty))[None], persistent=False)
        if meta_fusion == "film":
            self.film = nn.ModuleList([FiLM(meta_hidden, dims[2]), FiLM(meta_hidden, dims[3])])

        self.seg = SegDecoder(dims) if seg_head else None
        self.attn = AttentionPool(dims[-1]) if attn_pool else None
        self.gem = GeM() if pool == "gem" else None
        feat = dims[-1] * (2 if attn_pool else 1) + (meta_hidden if meta_fusion == "concat" else 0)
        self.head = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(feat, num_classes))
        # kc_head: head phụ cho nhóm tế bào sừng (chỉ số lớp BCC, SCC, AK trong CLASSES) — xem forward()
        self.kc_head = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(feat, len(kc_classes))) if kc_head else None
        self.register_buffer("kc_idx", torch.tensor(list(kc_classes), dtype=torch.long), persistent=False)
        self.apply(self._init)
        if backbone == "res":
            # v2: conv của THÂN MẠNG khởi tạo Kaiming (chuẩn cho CNN train từ đầu; v1 dùng std 0.02 kiểu Transformer).
            # Không áp cho nhánh đầu ra: lần thử đầu áp toàn mạng → logit phân vùng ~32, attention dồn vào 1 điểm.
            for part in (self.stem, self.stages):
                for m in part.modules():
                    if isinstance(m, nn.Conv2d):
                        nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                    if isinstance(m, ResBlock) and zero_init_res:
                        nn.init.zeros_(m.bn2.weight)
            # lớp cuối nhánh phân vùng & điểm attention = 0 → ban đầu mask 0.5, attention trải đều
            if self.seg is not None:
                nn.init.zeros_(self.seg.smooth[-1].weight)
                nn.init.zeros_(self.seg.smooth[-1].bias)
            if self.attn is not None:
                nn.init.zeros_(self.attn.score[-1].weight)
                nn.init.zeros_(self.attn.score[-1].bias)
        for m in self.modules():  # FiLM khởi tạo 0 → lúc đầu metadata không làm nhiễu đặc trưng ảnh
            if isinstance(m, FiLM):
                nn.init.zeros_(m.lin.weight)
                nn.init.zeros_(m.lin.bias)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, image, meta=None):
        if self.meta_fusion != "none" and meta is None:
            # không có metadata (vd. demo người dùng không nhập) → vector "thiếu toàn bộ", mặc định dermoscopy
            meta = self.empty_meta.expand(image.shape[0], -1)
        e = self.meta(meta.float()) if self.meta_fusion != "none" else None
        x = self.stem(image)
        feats = []
        for i, (down, stage) in enumerate(zip(self.downs, self.stages)):
            x = stage(down(x))
            if self.meta_fusion == "film" and i >= 2:
                x = self.film[i - 2](x, e)
            feats.append(x)
        x = self.final_norm(x)
        out = {}
        pooled = [self.gem(x) if self.gem is not None else x.float().mean((2, 3))]
        if self.attn is not None:
            ap, logA = self.attn(x)
            pooled.append(ap)
            out["attn_logmap"] = logA
        if self.meta_fusion == "concat":
            pooled.append(e.float())
        f = torch.cat(pooled, dim=1)
        logits = self.head(f)
        if self.kc_head is not None:
            # Phân loại phân cấp TRONG cùng một mạng: head chính cho P(nhóm tế bào sừng = BCC+SCC+AK),
            # head phụ (chỉ học BCC/SCC/AK) chia xác suất trong nhóm. Train: loss dùng riêng từng head;
            # suy luận: logit 8 lớp = log P đã ghép → mọi chỗ dùng softmax(logits) không phải sửa.
            kc = self.kc_head(f)
            out["kc_logits"] = kc
            if not self.training:
                logp = torch.log_softmax(logits.float(), 1)
                idx = self.kc_idx
                g = torch.logsumexp(logp[:, idx], 1, keepdim=True)
                logp = logp.clone()
                logp[:, idx] = g + torch.log_softmax(kc.float(), 1)
                logits = logp
        out["logits"] = logits
        if self.seg is not None:
            out["seg_logits"] = self.seg(feats)  # 1/4 độ phân giải; dùng cho loss phụ và hiển thị demo
        return out
