"""LG-EffNet (Lesion-Guided EfficientNet) — mô hình 2, train từ đầu (weights=None, không pretrain).

Nền: EfficientNet-B2 của torchvision (khối MBConv = expand 1×1 → depthwise → SE → project 1×1).
Câu hỏi của mô hình: DermNet dùng mask tổn thương ở CUỐI mạng (attention pooling); đưa mask vào BÊN TRONG
backbone — điều khiển attention kênh (SE) của từng khối — có giúp thêm không?

  ảnh ─ stem ─ S1 ─ S2 ─ S3 ─ S4 ──┬── S5 ─ S6 ─ S7 ─ conv 1×1 ─┬─ avg pool ───────────────┐
                    │    │    │    │   (SE dẫn hướng bằng mask)  └─ attention pooling (tùy) ─┤
                    └────┴────┴─ FPN ─ mask (giám sát bằng mask thật) ──► mask cho S5–S7     │
  metadata ─ MLP ─────────────────────────────────────────────────────────────── concat ─ FC ─ 8 lớp

Mask-guided SE (khối ở stage trong `mask_se_stages`):
    s = (1 − α)·mean(x) + α·Σ(m·x)/Σm        (m = xác suất tổn thương, α = sigmoid(a) học được, mỗi khối một α)
  SE gốc lấy trung bình TOÀN ẢNH (da lành, lông, thước đo, viền tối đều được tính) để chọn kênh;
  bản dẫn hướng lấy trung bình chủ yếu trên VÙNG TỔN THƯƠNG. α để mạng tự quyết dựa vào mask bao nhiêu
  (giá trị α sau train báo cáo được). Không thêm tham số nào ngoài 1 số α mỗi khối.

Các cấu hình ablation (configs/e18_*):
  A: B2 gốc + metadata                          seg_head=none, mask_se_stages=[], attn_pool=false
  B: B2 + thành phần DermNet ở cuối             seg_head=end,  mask_se_stages=[], attn_pool=true
  C: LG-EffNet (MÔ HÌNH CHÍNH)                  seg_head=mid,  mask_se_stages=[5,6,7], attn_pool=false
  D: C + attention pooling ở cuối               seg_head=mid,  mask_se_stages=[5,6,7], attn_pool=true
  E: chỉ nhánh phân vùng giữa mạng (bổ sung)   seg_head=mid,  mask_se_stages=[], attn_pool=false
  F (E19): E + cổng không gian theo mask         seg_head=mid,  gate_stages=[5,6,7]
     — E18 cho thấy mask-guided SE không có tác dụng riêng (C ≈ E); E19 thử dùng mask theo KHÔNG GIAN
       (nhân trực tiếp bản đồ đặc trưng) thay vì theo kênh.
Mọi cấu hình ghép metadata ở head giống ResNet18Meta / DermNet (meta_fusion=concat).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.ops.misc import SqueezeExcitation

from dermnet.data.meta import META_DIM, META_FIELDS, drop_metadata
from dermnet.models.dermnet import AttentionPool, SegDecoder

# chỉ số trong torchvision efficientnet.features: 0 = stem, 1–7 = 7 stage MBConv, 8 = conv 1×1 cuối
SEG_STAGES = {"mid": (2, 3, 4),      # 1/4, 1/8, 1/16 — mask có TRƯỚC stage 5 → dẫn hướng được S5–S7
              "end": (2, 3, 5, 7)}   # 1/4 … 1/32 — như DermNet: FPN trên cả mạng, mask chỉ là nhiệm vụ phụ


class MaskGuidedSE(nn.Module):
    """Bọc SqueezeExcitation của torchvision: giữ nguyên fc1/fc2 (cùng số tham số), chỉ đổi bước "squeeze"."""

    def __init__(self, se: SqueezeExcitation, ctx: dict, alpha_init=0.0):
        super().__init__()
        self.fc1, self.fc2 = se.fc1, se.fc2
        self.activation, self.scale_activation = se.activation, se.scale_activation
        self.ctx = ctx  # dict dùng chung trong mô hình; ctx["mask"] = xác suất tổn thương (B,1,h,w) hoặc None
        self.a = nn.Parameter(torch.tensor(float(alpha_init)))  # α = sigmoid(a); a = 0 → α = 0.5

    def forward(self, x):
        g = x.mean((2, 3), keepdim=True)
        m = self.ctx.get("mask")
        if m is not None:
            m = F.adaptive_avg_pool2d(m, x.shape[2:]) if m.shape[2:] != x.shape[2:] else m
            w = m / (m.sum((2, 3), keepdim=True) + 1e-6)
            gm = (x.float() * w).sum((2, 3), keepdim=True).to(x.dtype)
            alpha = torch.sigmoid(self.a)
            g = (1 - alpha) * g + alpha * gm
        s = self.scale_activation(self.fc2(self.activation(self.fc1(g))))
        return x * s


class SpatialGate(nn.Module):
    """Lesion-guided spatial gating (E19): x · (1 + β·(2m − 1)),  β = tanh(b), b khởi tạo 0.
    m = xác suất tổn thương. β > 0 → khuếch đại vùng tổn thương, giảm nền (da lành, lông, viền tối).
    Hệ số nằm trong (1 − |β|, 1 + |β|) ⊂ (0, 2) nên không bao giờ triệt tiêu hẳn nền. Lúc khởi tạo
    mask = 0.5 đều (nhánh phân vùng có lớp cuối = 0) → hệ số = 1 → mô hình y hệt E. Mỗi stage 1 tham số."""

    def __init__(self):
        super().__init__()
        self.b = nn.Parameter(torch.zeros(()))

    def beta(self):
        return torch.tanh(self.b)

    def forward(self, x, m):
        m = F.adaptive_avg_pool2d(m, x.shape[2:]) if m.shape[2:] != x.shape[2:] else m
        return x * (1 + self.beta() * (2 * m - 1)).to(x.dtype)


class LGEffNet(nn.Module):
    def __init__(self, num_classes, arch="efficientnet_b2", seg_head="mid", mask_se_stages=(5, 6, 7),
                 attn_pool=False, mask_detach=False, alpha_init=0.0, meta_hidden=64, head_dropout=0.3,
                 stochastic_depth=0.2, gate_stages=()):
        """seg_head: "none" | "mid" (sau stage 4, dẫn hướng được) | "end" (như DermNet).
        mask_se_stages: các stage (1–7) dùng mask-guided SE; cần seg_head="mid".
        gate_stages: các stage (5–7) mà ĐẦU RA được nhân với cổng không gian theo mask (E19); cần seg_head="mid".
        mask_detach: True → mask dẫn hướng không nhận gradient từ loss phân loại (chỉ học từ loss phân vùng).
        stochastic_depth: giữ đúng mặc định của torchvision cho B0–B2 (0.2) — như e9_effb0."""
        super().__init__()
        assert seg_head in ("none", "mid", "end"), seg_head
        mask_se_stages = tuple(mask_se_stages or ())
        gate_stages = tuple(gate_stages or ())
        for name, st in (("mask-guided SE", mask_se_stages), ("spatial gate", gate_stages)):
            assert not st or seg_head == "mid", f"{name} cần seg_head='mid' (mask có trước stage 5)"
            assert all(max(SEG_STAGES["mid"]) < s <= 7 for s in st), f"{name}: chỉ các stage 5–7 (sau nhánh phân vùng)"
        self.gates = nn.ModuleDict({str(s): SpatialGate() for s in gate_stages})
        net = getattr(torchvision.models, arch)(weights=None, stochastic_depth_prob=stochastic_depth)
        self.features = net.features
        feat_c = net.classifier[-1].in_features
        dims = {i: self._out_channels(self.features[i]) for i in range(1, 8)}

        self.seg_head, self.mask_detach = seg_head, mask_detach
        self.seg_idx = SEG_STAGES.get(seg_head, ())
        self.seg = SegDecoder([dims[i] for i in self.seg_idx]) if seg_head != "none" else None
        self.ctx = {}
        self.n_mask_se = 0
        for si in mask_se_stages:
            for blk in self.features[si]:
                for j, layer in enumerate(blk.block):
                    if isinstance(layer, SqueezeExcitation):
                        blk.block[j] = MaskGuidedSE(layer, self.ctx, alpha_init)
                        self.n_mask_se += 1

        self.meta = nn.Sequential(nn.Linear(META_DIM, meta_hidden), nn.LayerNorm(meta_hidden), nn.GELU(),
                                  nn.Dropout(0.1), nn.Linear(meta_hidden, meta_hidden), nn.GELU())
        empty = np.zeros(META_DIM, dtype=np.float32)
        empty[META_FIELDS.index("modality_dermoscopy")] = 1.0
        self.register_buffer("empty_meta", torch.from_numpy(drop_metadata(empty))[None], persistent=False)
        self.attn = AttentionPool(feat_c) if attn_pool else None
        self.head = nn.Sequential(nn.Dropout(head_dropout),
                                  nn.Linear(feat_c * (2 if attn_pool else 1) + meta_hidden, num_classes))
        # như DermNet: lớp cuối nhánh phân vùng & điểm attention = 0 → ban đầu mask 0.5 (dẫn hướng = trung bình
        # đều, tức SE gốc), attention trải đều. Thân mạng giữ khởi tạo của torchvision.
        if self.seg is not None:
            nn.init.zeros_(self.seg.smooth[-1].weight)
            nn.init.zeros_(self.seg.smooth[-1].bias)
        if self.attn is not None:
            nn.init.zeros_(self.attn.score[-1].weight)
            nn.init.zeros_(self.attn.score[-1].bias)

    @staticmethod
    def _out_channels(stage):
        return stage[-1].block[-1][0].out_channels  # conv project 1×1 của khối cuối

    def alphas(self):
        """α của từng khối mask-guided SE (để ghi vào báo cáo)."""
        return [torch.sigmoid(m.a).item() for m in self.modules() if isinstance(m, MaskGuidedSE)]

    def betas(self):
        """β của từng cổng không gian {stage: β} (để ghi vào báo cáo)."""
        return {int(k): g.beta().item() for k, g in self.gates.items()}

    def forward(self, image, meta=None):
        if meta is None:
            meta = self.empty_meta.expand(image.shape[0], -1)
        out, feats = {}, []
        self.ctx["mask"] = None
        x, m = image, None
        for i, f in enumerate(self.features):
            x = f(x)
            if i in self.seg_idx:
                feats.append(x)
            if self.seg_head == "mid" and i == self.seg_idx[-1]:
                s = self.seg(feats)                     # 1/4 độ phân giải, fp32
                out["seg_logits"] = s
                if self.n_mask_se or len(self.gates):
                    m = F.adaptive_avg_pool2d(torch.sigmoid(s.detach() if self.mask_detach else s), x.shape[2:])
                    if self.n_mask_se:
                        self.ctx["mask"] = m            # về 1/16; khối sau tự co tiếp
            if str(i) in self.gates:
                x = self.gates[str(i)](x, m)
        self.ctx["mask"] = None  # không giữ tensor giữa các lượt forward
        if self.seg_head == "end":
            out["seg_logits"] = self.seg(feats)
        pooled = [x.float().mean((2, 3))]
        if self.attn is not None:
            ap, logA = self.attn(x)
            pooled.append(ap)
            out["attn_logmap"] = logA
        pooled.append(self.meta(meta.float()).float())
        out["logits"] = self.head(torch.cat(pooled, 1))
        return out
