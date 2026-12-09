"""Mô hình tự cài đặt, khởi tạo ngẫu nhiên (KHÔNG dùng trọng số pretrain).

- HMVNet (arch "hmvnet"): kiến trúc nhóm tự thiết kế cho ảnh tổn thương da, xem docstring class HMVNet.
- ResNet-D + SE (arch "resnet*"): chỉ dùng làm mốc so sánh.
- Nhánh metadata: MLP, ghép với vector ảnh trước lớp phân loại.
- Nhánh phân vùng: decoder kiểu FPN nhẹ, dự đoán mask tổn thương ở stride 4. Với pool="lesion", mask dự đoán
  được dùng để gộp đặc trưng riêng vùng tổn thương và vùng da xung quanh.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn(cin, cout, k=3, stride=1, act=True):
    layers = [nn.Conv2d(cin, cout, k, stride, k // 2, bias=False), nn.BatchNorm2d(cout)]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class SE(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        h = max(8, c // r)
        self.fc1, self.fc2 = nn.Conv2d(c, h, 1), nn.Conv2d(h, c, 1)

    def forward(self, x):
        s = x.mean((2, 3), keepdim=True)
        return x * torch.sigmoid(self.fc2(F.relu(self.fc1(s), inplace=True)))


def shortcut(cin, cout, stride):
    if stride == 1 and cin == cout:
        return nn.Identity()
    layers = [nn.AvgPool2d(stride, stride, ceil_mode=True, count_include_pad=False)] if stride > 1 else []
    return nn.Sequential(*layers, nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, cin, c, stride, se):
        super().__init__()
        self.body = nn.Sequential(conv_bn(cin, c, 3, stride), conv_bn(c, c, 3, act=False))
        self.se = SE(c) if se else nn.Identity()
        self.short = shortcut(cin, c, stride)

    def forward(self, x):
        return F.relu(self.se(self.body(x)) + self.short(x), inplace=True)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, cin, c, stride, se):
        super().__init__()
        cout = c * 4
        self.body = nn.Sequential(conv_bn(cin, c, 1), conv_bn(c, c, 3, stride), conv_bn(c, cout, 1, act=False))
        self.se = SE(cout) if se else nn.Identity()
        self.short = shortcut(cin, cout, stride)

    def forward(self, x):
        return F.relu(self.se(self.body(x)) + self.short(x), inplace=True)


ARCHS = {
    "resnet18": (BasicBlock, [2, 2, 2, 2]),
    "resnet26": (Bottleneck, [2, 2, 2, 2]),
    "resnet34": (BasicBlock, [3, 4, 6, 3]),
    "resnet50": (Bottleneck, [3, 4, 6, 3]),
}


def init_weights(module):
    """Khởi tạo ngẫu nhiên: Kaiming cho conv, BN gamma=1 beta=0."""
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)


class ResNet(nn.Module):
    def __init__(self, arch="resnet18", se=True, width=64):
        super().__init__()
        block, depths = ARCHS[arch]
        self.stem = nn.Sequential(conv_bn(3, width // 2, 3, 2), conv_bn(width // 2, width // 2),
                                  conv_bn(width // 2, width), nn.MaxPool2d(3, 2, 1))
        cin, stages, self.out_channels = width, [], []
        for i, n in enumerate(depths):
            c = width * 2 ** i
            blocks = []
            for j in range(n):
                blocks.append(block(cin, c, 2 if (j == 0 and i > 0) else 1, se))
                cin = c * block.expansion
            stages.append(nn.Sequential(*blocks))
            self.out_channels.append(cin)
        self.stages = nn.ModuleList(stages)
        self._init()

    def _init(self):
        init_weights(self)
        for m in self.modules():  # zero-init gamma của BN cuối mỗi block: block ban đầu ~ identity
            if isinstance(m, (BasicBlock, Bottleneck)):
                nn.init.zeros_(m.body[-1][1].weight)

    def forward(self, x):
        x = self.stem(x)
        feats = []
        for s in self.stages:
            x = s(x)
            feats.append(x)
        return feats  # stride 4, 8, 16, 32


# ----------------------------------------------------------------------------------------------------------------
# HMVNet: kiến trúc tự thiết kế
# ----------------------------------------------------------------------------------------------------------------
class ColorTextureStem(nn.Module):
    """Ở độ phân giải gốc, tách 2 nhánh song song:
    - nhánh màu: conv 1x1, chỉ trộn kênh R,G,B tại từng điểm ảnh (học một "không gian màu" riêng; màu là dấu hiệu
      chẩn đoán chính: nhiều màu ở MEL, xanh-trắng, đỏ ở VASC);
    - nhánh kết cấu: conv 3x3 (cạnh, chấm, mạng sắc tố nhỏ).
    Ghép lại rồi giảm 4 lần bằng 2 conv stride 2 (không dùng max-pool để không mất chi tiết màu)."""

    def __init__(self, cout=64, cb=16):
        super().__init__()
        self.color = conv_bn(3, cb, 1)
        self.texture = conv_bn(3, cb, 3)
        mid = (2 * cb + cout) // 2
        self.down = nn.Sequential(conv_bn(2 * cb, mid, 3, 2), conv_bn(mid, cout, 3, 2))

    def forward(self, x):
        return self.down(torch.cat([self.color(x), self.texture(x)], 1))


class StatGate(nn.Module):
    """Cổng kênh dùng trung bình VÀ độ lệch chuẩn toàn ảnh của mỗi kênh. Độ lệch chuẩn đo mức "loang lổ"
    (màu / kết cấu không đều), một tiêu chí của quy tắc ABCD."""

    def __init__(self, c, r=8):
        super().__init__()
        h = max(16, c // r)
        self.fc1, self.fc2 = nn.Conv2d(2 * c, h, 1), nn.Conv2d(h, c, 1)

    def forward(self, x):
        var, mean = torch.var_mean(x.float(), dim=(2, 3), keepdim=True, correction=0)
        s = torch.cat([mean, (var + 1e-5).sqrt()], 1).to(x.dtype)
        return x * torch.sigmoid(self.fc2(F.relu(self.fc1(s), inplace=True)))


class MultiScaleBlock(nn.Module):
    """Block residual đa tỉ lệ: conv 3x3 -> chia kênh thành các nhóm, mỗi nhóm một conv 3x3 với độ giãn (dilation)
    khác nhau (1 = chi tiết nhỏ như chấm/hạt; 2 = cấu trúc rộng hơn như mạng sắc tố, mảng màu) -> ghép -> BN
    -> cổng kênh -> cộng tắt. Chi phí ~0.75 lần block 2 conv 3x3 thường."""

    def __init__(self, c, dilations=(1, 2), gate="stat"):
        super().__init__()
        self.conv1 = conv_bn(c, c, 3)
        n = len(dilations)
        sizes = [c // n] * (n - 1) + [c - c // n * (n - 1)]
        self.sizes = sizes
        self.branches = nn.ModuleList(nn.Conv2d(k, k, 3, 1, d, dilation=d, bias=False)
                                      for k, d in zip(sizes, dilations))
        self.bn = nn.BatchNorm2d(c)
        self.gate = StatGate(c) if gate == "stat" else SE(c) if gate == "mean" else nn.Identity()

    def forward(self, x):
        y = self.conv1(x)
        y = torch.cat([b(t) for b, t in zip(self.branches, y.split(self.sizes, 1))], 1)
        return F.relu(self.gate(self.bn(y)) + x, inplace=True)


class DualDown(nn.Module):
    """Giảm kích thước 2 lần bằng 2 đường song song rồi ghép kênh: conv 3x3 stride 2 (học được) và
    max-pool + conv 1x1 (giữ phản hồi mạnh nhất, ví dụ chấm/mạch máu nhỏ không bị trung bình hóa mất)."""

    def __init__(self, cin, cout):
        super().__init__()
        self.conv = conv_bn(cin, cout // 2, 3, 2)
        self.pool = nn.Sequential(nn.MaxPool2d(3, 2, 1), conv_bn(cin, cout - cout // 2, 1))

    def forward(self, x):
        return torch.cat([self.conv(x), self.pool(x)], 1)


HMV_ARCHS = {
    "hmvnet": ([64, 128, 256, 512], [2, 2, 3, 2]),
}


class HMVNet(nn.Module):
    """Backbone tự thiết kế cho ảnh tổn thương da (khởi tạo ngẫu nhiên):

        ảnh -> ColorTextureStem (stride 4)
            -> stage 1: MultiScaleBlock x2                     (stride 4)
            -> stage 2: DualDown + MultiScaleBlock x2          (stride 8)
            -> stage 3: DualDown + MultiScaleBlock x3          (stride 16)
            -> stage 4: DualDown + MultiScaleBlock x2          (stride 32)
    Trả về đặc trưng của 4 stage (cho nhánh phân vùng và lớp phân loại)."""

    def __init__(self, arch="hmvnet", width=64, dilations=(1, 2), gate="stat"):
        super().__init__()
        chs, depths = HMV_ARCHS[arch]
        chs = [c * width // 64 for c in chs]
        self.stem = ColorTextureStem(chs[0])
        stages, cin = [], chs[0]
        for i, (c, n) in enumerate(zip(chs, depths)):
            layers = [DualDown(cin, c)] if i > 0 else []
            layers += [MultiScaleBlock(c, dilations, gate) for _ in range(n)]
            stages.append(nn.Sequential(*layers))
            cin = c
        self.stages = nn.ModuleList(stages)
        self.out_channels = chs
        init_weights(self)
        for m in self.modules():  # block ban đầu ~ identity
            if isinstance(m, MultiScaleBlock):
                nn.init.zeros_(m.bn.weight)

    def forward(self, x):
        x = self.stem(x)
        feats = []
        for s in self.stages:
            x = s(x)
            feats.append(x)
        return feats


# ----------------------------------------------------------------------------------------------------------------
# DenseNet (Huang et al. 2017): chỉ dùng KIẾN TRÚC, tự cài đặt, khởi tạo ngẫu nhiên, không tải trọng số nào.
# ----------------------------------------------------------------------------------------------------------------
class DenseLayer(nn.Module):
    """BN-ReLU-conv1x1 (bottleneck 4k kênh) -> BN-ReLU-conv3x3 (k kênh). Đầu ra được nối thêm vào đầu vào."""

    def __init__(self, cin, growth, bn_size=4, drop_path=0.0):
        super().__init__()
        self.drop_path = drop_path
        mid = bn_size * growth
        self.body = nn.Sequential(nn.BatchNorm2d(cin), nn.ReLU(inplace=True), nn.Conv2d(cin, mid, 1, bias=False),
                                  nn.BatchNorm2d(mid), nn.ReLU(inplace=True), nn.Conv2d(mid, growth, 3, 1, 1, bias=False))

    def forward(self, x):
        y = self.body(x)
        if self.training and self.drop_path > 0:  # DropPath: bỏ ngẫu nhiên đầu ra layer này cho từng ảnh
            keep = torch.rand(y.shape[0], 1, 1, 1, device=y.device) >= self.drop_path
            y = y * keep.to(y.dtype) / (1 - self.drop_path)
        return torch.cat([x, y], 1)


def transition(cin, cout):
    """BN-ReLU-conv1x1 giảm kênh -> avg-pool giảm kích thước 2 lần."""
    return nn.Sequential(nn.BatchNorm2d(cin), nn.ReLU(inplace=True), nn.Conv2d(cin, cout, 1, bias=False),
                         nn.AvgPool2d(2, 2))


DENSE_ARCHS = {  # (growth rate, số layer mỗi block, kênh stem, CSP, mặc định của nhóm: stem màu + StatGate)
    "densenet121": (32, [6, 12, 24, 16], 64, False, False),      # mô hình gốc (Huang et al. 2017)
    "cspdensenet121": (32, [6, 12, 24, 16], 64, True, False),    # cải tiến đã công bố (CSPNet, Wang et al. 2020)
    "hmvdensenet121": (32, [6, 12, 24, 16], 64, True, True),     # của nhóm: CSP + stem màu + StatGate (+ gộp vùng)
}


class CSPStage(nn.Module):
    """Cross Stage Partial, kiểu "fusion last" (CSPNet): chia kênh làm 2 phần; phần 1 đi qua dense block rồi
    partial transition (1x1), phần 2 đi thẳng; ghép lại (transition giữa các stage sẽ trộn tiếp). Dense block chỉ
    xử lý một nửa kênh nên ít tính toán hơn, và gradient của phần đi thẳng không bị lặp lại qua block."""

    def __init__(self, c, n, growth, cout, drop_paths=None):
        super().__init__()
        self.c_skip = c // 2
        cd = c - self.c_skip
        layers = []
        for j in range(n):
            layers.append(DenseLayer(cd, growth, drop_path=drop_paths[j] if drop_paths else 0.0))
            cd += growth
        self.dense = nn.Sequential(*layers)
        self.partial = nn.Sequential(nn.BatchNorm2d(cd), nn.ReLU(inplace=True),
                                     nn.Conv2d(cd, cout - self.c_skip, 1, bias=False))

    def forward(self, x):
        return torch.cat([x[:, :self.c_skip], self.partial(self.dense(x[:, self.c_skip:]))], 1)


class DenseNet(nn.Module):
    """Stem (stride 4) -> 4 stage (dense block thường hoặc CSP), giữa các stage là transition (nén kênh 1/2 + avg-pool).
    Số kênh ra mỗi stage giống DenseNet-121 gốc. Bản của nhóm: stem màu-kết cấu + StatGate cuối mỗi stage.
    Trả về đặc trưng sau mỗi stage (stride 4, 8, 16, 32); stage cuối có thêm BN-ReLU."""

    def __init__(self, arch="densenet121", stem=None, gate=None, blocks=None, drop_path=0.0):
        super().__init__()
        growth, depths, c, csp, ours = DENSE_ARCHS[arch]
        depths = list(blocks or depths)
        # DropPath tăng tuyến tính theo độ sâu: 0 ở layer đầu -> drop_path ở layer cuối
        total, k = sum(depths), 0
        dp = [drop_path * i / max(1, total - 1) for i in range(total)]
        stem = stem or ("color" if ours else "conv7")
        gate = gate or ("stat" if ours else "none")
        if stem == "color":
            self.stem = ColorTextureStem(c)
        else:
            self.stem = nn.Sequential(nn.Conv2d(3, c, 7, 2, 3, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                                      nn.MaxPool2d(3, 2, 1))
        stages, self.out_channels = [], []
        for i, n in enumerate(depths):
            layers = []
            if i > 0:
                layers.append(transition(c, c // 2))
                c //= 2
            cout = c + n * growth
            if csp:
                layers.append(CSPStage(c, n, growth, cout, dp[k:k + n]))
            else:
                for j in range(n):
                    layers.append(DenseLayer(c, growth, drop_path=dp[k + j]))
                    c += growth
            k += n
            c = cout
            if i == len(depths) - 1:
                layers += [nn.BatchNorm2d(c), nn.ReLU(inplace=True)]
            if gate == "stat":
                layers.append(StatGate(c))
            stages.append(nn.Sequential(*layers))
            self.out_channels.append(c)
        self.stages = nn.ModuleList(stages)
        init_weights(self)

    def forward(self, x):
        x = self.stem(x)
        feats = []
        for s in self.stages:
            x = s(x)
            feats.append(x)
        return feats

def lesion_pool(fmap, seg_logits):
    """Gộp đặc trưng riêng trong vùng tổn thương và vùng da xung quanh, theo mask dự đoán (detach: mask chỉ học từ
    loss phân vùng). Bác sĩ so sánh tổn thương với nền da; ảnh soi da thường kín khung -> vùng da xung quanh rỗng,
    khi đó công thức tự lùi về trung bình toàn ảnh (cộng thêm 1 "điểm ảnh ảo" mang giá trị trung bình)."""
    f = fmap.float()
    m = F.adaptive_avg_pool2d(torch.sigmoid(seg_logits.detach().float()), f.shape[-2:])
    g = f.mean((2, 3))
    area, total = m.sum((2, 3)), f.shape[-2] * f.shape[-1]
    f_in = ((f * m).sum((2, 3)) + g) / (area + 1)
    f_out = ((f * (1 - m)).sum((2, 3)) + g) / (total - area + 1)
    return torch.cat([f_in, f_out], 1)


class SegHead(nn.Module):
    def __init__(self, in_chs, ch=64, legacy=False):
        super().__init__()
        if legacy:  # checkpoint train trước 25/11 (nhánh ngang chưa có BN) — chỉ để nạp lại, không dùng để train
            self.lat = nn.ModuleList(nn.Conv2d(c, ch, 1) for c in in_chs)
            self.out = nn.Sequential(conv_bn(ch, ch), nn.Conv2d(ch, 1, 1))
            return
        # BN sau mỗi nhánh ngang: giữ tổng FPN ở thang đo ổn định. Không có BN thì độ lớn trôi dần (BN cuối khử
        # mất thang đo) và tràn fp16 sau vài chục epoch -> NaN (lỗi gặp ở HMV-DenseNet, 25/11).
        self.lat = nn.ModuleList(nn.Sequential(nn.Conv2d(c, ch, 1, bias=False), nn.BatchNorm2d(ch)) for c in in_chs)
        self.out = nn.Sequential(conv_bn(ch, ch), nn.Conv2d(ch, 1, 1))

    def forward(self, feats):
        x = self.lat[-1](feats[-1])
        for i in range(len(feats) - 2, -1, -1):
            x = F.interpolate(x, size=feats[i].shape[-2:], mode="bilinear", align_corners=False) + self.lat[i](feats[i])
        return self.out(x)


class SkinNet(nn.Module):
    def __init__(self, arch="resnet18", num_classes=8, meta_dim=0, meta_hidden=128, se=True, drop=0.3,
                 seg_head=False, width=64, pool="gap", dilations=(1, 2), gate="stat", stem=None, blocks=None,
                 drop_path=0.0, seg_legacy=False):
        super().__init__()
        if arch in HMV_ARCHS:
            self.backbone = HMVNet(arch, width, tuple(dilations), gate)
        elif arch in DENSE_ARCHS:
            self.backbone = DenseNet(arch, stem, gate, blocks, drop_path)
        else:
            self.backbone = ResNet(arch, se, width)
        if pool not in ("gap", "lesion") or (pool == "lesion" and not seg_head):
            raise ValueError("pool phải là gap hoặc lesion (lesion cần seg_head)")
        self.pool = pool
        feat = self.backbone.out_channels[-1] * (2 if pool == "lesion" else 1)
        self.meta_dim = meta_dim
        self.meta = None
        if meta_dim:
            self.meta = nn.Sequential(nn.Linear(meta_dim, meta_hidden), nn.BatchNorm1d(meta_hidden), nn.ReLU(True),
                                      nn.Dropout(0.2), nn.Linear(meta_hidden, meta_hidden),
                                      nn.BatchNorm1d(meta_hidden), nn.ReLU(True))
            feat += meta_hidden
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(feat, num_classes)
        self.seg = SegHead(self.backbone.out_channels, legacy=seg_legacy) if seg_head else None

    def forward(self, x, meta=None, return_seg=True):
        feats = self.backbone(x)
        seg = self.seg(feats) if self.seg is not None and (return_seg or self.pool == "lesion") else None
        f = lesion_pool(feats[-1], seg) if self.pool == "lesion" else feats[-1].mean((2, 3))
        if self.meta is not None:
            if meta is None:
                meta = x.new_zeros(x.shape[0], self.meta_dim)
            f = torch.cat([f, self.meta(meta.to(f.dtype))], 1)
        out = {"logits": self.fc(self.drop(f)), "fmap": feats[-1]}
        if seg is not None:
            out["seg"] = seg
        return out


def build_model(cfg: dict, meta_dim: int) -> SkinNet:
    m = cfg["model"]
    return SkinNet(m["arch"], 8, meta_dim if m["use_meta"] else 0, m.get("meta_hidden", 128), m.get("se", True),
                   m.get("drop_rate", 0.3), m.get("seg_head", False), m.get("width", 64), m.get("pool", "gap"),
                   m.get("dilations", [1, 2]), m.get("gate", "none" if m["arch"] in ("densenet121", "cspdensenet121")
                                                     else "stat"), m.get("stem"),
                   m.get("blocks"), m.get("drop_path", 0.0), m.get("seg_legacy", False))


def load_checkpoint_model(ck: dict, meta_dim: int) -> SkinNet:
    """Dựng mô hình từ checkpoint (dict đã torch.load) và nạp trọng số; tự nhận checkpoint có nhánh phân vùng kiểu cũ."""
    cfg = ck["cfg"]
    if "seg.lat.0.bias" in ck["model"]:
        cfg = {**cfg, "model": {**cfg["model"], "seg_legacy": True}}
    model = build_model(cfg, meta_dim)
    model.load_state_dict(ck["model"])
    return model
