"""Mô hình baseline — khởi tạo ngẫu nhiên, KHÔNG dùng trọng số pretrained."""
import torch.nn as nn
import torchvision


def _conv_bn(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class SimpleCNN(nn.Module):
    """CNN cơ bản 4 khối (~1.2M tham số) — mốc thấp nhất, đại diện cho dự án "CNN tự viết" điển hình."""

    def __init__(self, num_classes: int, widths=(32, 64, 128, 256), dropout=0.3):
        super().__init__()
        layers, cin = [], 3
        for w in widths:
            layers += [_conv_bn(cin, w), _conv_bn(w, w), nn.MaxPool2d(2)]
            cin = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(cin, num_classes))

    def forward(self, image, meta=None):
        return {"logits": self.head(self.features(image))}


class ResNet18Meta(nn.Module):
    """ResNet-18 (từ đầu) + nhánh metadata ghép ở head — cùng cách ghép như DermNet (meta_fusion=concat),
    để so sánh kiến trúc một cách công bằng."""

    def __init__(self, num_classes: int, meta_hidden=64, head_dropout=0.3, arch="resnet18"):
        super().__init__()
        import numpy as np
        import torch
        from dermnet.data.meta import META_DIM, META_FIELDS, drop_metadata
        # resnet34: đối chứng cùng cỡ cho DermNet sâu; efficientnet_b0 / mobilenet_v3_large: kiến trúc hay dùng
        # trong các bài về ảnh da — đều train TỪ ĐẦU (weights=None), cùng cách ghép metadata như DermNet.
        self.net = getattr(torchvision.models, arch)(weights=None)
        if arch.startswith("resnet"):
            feat = self.net.fc.in_features
            self.net.fc = nn.Identity()
        elif arch.startswith("efficientnet"):
            feat = self.net.classifier[-1].in_features  # 1280
            self.net.classifier = nn.Identity()
        elif arch.startswith("mobilenet_v3"):
            feat = self.net.classifier[0].out_features  # giữ lớp ẩn 960→1280 (thuộc kiến trúc gốc), bỏ lớp ra 1000
            self.net.classifier = self.net.classifier[:-1]
        else:
            raise ValueError(arch)
        self.meta = nn.Sequential(nn.Linear(META_DIM, meta_hidden), nn.LayerNorm(meta_hidden), nn.GELU(),
                                  nn.Dropout(0.1), nn.Linear(meta_hidden, meta_hidden), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(feat + meta_hidden, num_classes))
        empty = np.zeros(META_DIM, dtype=np.float32)
        empty[META_FIELDS.index("modality_dermoscopy")] = 1.0
        self.register_buffer("empty_meta", torch.from_numpy(drop_metadata(empty))[None], persistent=False)

    def forward(self, image, meta=None):
        import torch
        if meta is None:
            meta = self.empty_meta.expand(image.shape[0], -1)
        f = self.net(image)
        return {"logits": self.head(torch.cat([f.float(), self.meta(meta.float())], dim=1))}


class ResNet18Scratch(nn.Module):
    """ResNet-18 của torchvision với weights=None (train từ đầu)."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.net = torchvision.models.resnet18(weights=None, num_classes=num_classes)

    def forward(self, image, meta=None):
        return {"logits": self.net(image)}
