"""Augmentation chạy trên GPU cho cả batch (CPU của Kaggle chỉ có 4 nhân nên không làm ở DataLoader).

Ảnh vào: float 0-1, [B, C, H, W]. Mask (nếu có) được ghép làm kênh thứ 4 để biến đổi hình học cùng ảnh.
"""
import math
import random

import torch
import torch.nn.functional as F

_YIQ = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])
_RGB = torch.linalg.inv(_YIQ)
_LUMA = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)


def resize(x: torch.Tensor, size: int) -> torch.Tensor:
    if x.shape[-2:] == (size, size):
        return x
    return F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)


def normalize(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x - mean.view(1, -1, 1, 1)) / std.view(1, -1, 1, 1)


def dihedral(x: torch.Tensor, k: int) -> torch.Tensor:
    """8 phép xoay 90° x lật, dùng cho TTA (k = 0..7)."""
    if k >= 4:
        x = x.flip(-1)
    return torch.rot90(x, k % 4, dims=(-2, -1))


class GpuAugment:
    def __init__(self, cfg: dict):
        self.c = cfg

    @staticmethod
    def _u(n, lo, hi, dev):
        return torch.empty(n, device=dev).uniform_(lo, hi)

    def geometric(self, x: torch.Tensor, out_size: int) -> torch.Tensor:
        """RandomResizedCrop + xoay 0-360° + lật, gộp thành 1 phép affine; vùng ngoài ảnh lấy phản chiếu."""
        c, B, dev = self.c, x.shape[0], x.device
        x = resize(x, min(x.shape[-1], round(out_size * 1.25)))  # thu nhỏ trước có antialias, tránh răng cưa
        area = self._u(B, c["scale"][0], c["scale"][1], dev)
        ar = torch.exp(self._u(B, math.log(c["ratio"][0]), math.log(c["ratio"][1]), dev))
        w = torch.sqrt(area * ar).clamp(max=1.0)
        h = torch.sqrt(area / ar).clamp(max=1.0)
        tx = (torch.rand(B, device=dev) * 2 - 1) * (1 - w)
        ty = (torch.rand(B, device=dev) * 2 - 1) * (1 - h)
        ang = torch.rand(B, device=dev) * 2 * math.pi if c["rotate"] else torch.zeros(B, device=dev)
        if c["hflip"]:
            w = w * torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
        if c["vflip"]:
            h = h * torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
        cos, sin = torch.cos(ang), torch.sin(ang)
        theta = torch.stack([torch.stack([w * cos, -h * sin, tx], 1),
                             torch.stack([w * sin, h * cos, ty], 1)], 1).to(x.dtype)
        grid = F.affine_grid(theta, [B, x.shape[1], out_size, out_size], align_corners=False)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    def color(self, x: torch.Tensor) -> torch.Tensor:
        c, B, dev = self.c, x.shape[0], x.device
        luma = _LUMA.to(dev, x.dtype)
        if c["brightness"]:
            x = x * self._u(B, 1 - c["brightness"], 1 + c["brightness"], dev).view(B, 1, 1, 1)
        if c["contrast"]:
            m = (x * luma).sum(1, keepdim=True).mean((2, 3), keepdim=True)
            x = (x - m) * self._u(B, 1 - c["contrast"], 1 + c["contrast"], dev).view(B, 1, 1, 1) + m
        if c["saturation"]:
            g = (x * luma).sum(1, keepdim=True)
            x = g + (x - g) * self._u(B, 1 - c["saturation"], 1 + c["saturation"], dev).view(B, 1, 1, 1)
        if c["hue"]:
            a = self._u(B, -c["hue"], c["hue"], dev) * 2 * math.pi
            R = torch.zeros(B, 3, 3, device=dev)
            R[:, 0, 0] = 1
            R[:, 1, 1], R[:, 1, 2], R[:, 2, 1], R[:, 2, 2] = a.cos(), -a.sin(), a.sin(), a.cos()
            M = _RGB.to(dev) @ R @ _YIQ.to(dev)
            x = torch.einsum("bij,bjhw->bihw", M.to(x.dtype), x)
        return x.clamp(0, 1)

    def vignette(self, x: torch.Tensor) -> torch.Tensor:
        """Thêm viền tối tròn ngẫu nhiên (giống ống kính soi da) để mô hình không học tắt theo viền."""
        p = self.c["vignette_p"]
        if p <= 0:
            return x
        B, _, H, W = x.shape
        dev = x.device
        sel = torch.rand(B, device=dev) < p
        if not sel.any():
            return x
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=dev), torch.linspace(-1, 1, W, device=dev),
                                indexing="ij")
        cx, cy = self._u(B, -0.15, 0.15, dev), self._u(B, -0.15, 0.15, dev)
        r, soft = self._u(B, 0.8, 1.3, dev), self._u(B, 0.01, 0.08, dev)
        dark = self._u(B, 0.0, 0.12, dev)
        d = torch.sqrt((xx[None] - cx.view(B, 1, 1)) ** 2 + (yy[None] - cy.view(B, 1, 1)) ** 2)
        m = torch.sigmoid((r.view(B, 1, 1) - d) / soft.view(B, 1, 1)).unsqueeze(1)
        xv = x * m + dark.view(B, 1, 1, 1) * (1 - m)
        return torch.where(sel.view(B, 1, 1, 1), xv, x)

    def meta_dropout(self, meta: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
        """Bỏ cả vector metadata (p=meta_dropout) hoặc từng trường (p=meta_field_dropout)."""
        B, dev = meta.shape[0], meta.device
        keep = (torch.rand(B, 1, device=dev) >= self.c["meta_dropout"]).to(meta.dtype)
        pf = self.c.get("meta_field_dropout", 0.0)
        if pf > 0:
            n_groups = int(groups.max()) + 1
            keep_g = (torch.rand(B, n_groups, device=dev) >= pf).to(meta.dtype)
            keep = keep * keep_g[:, groups]
        return meta * keep

    def mix(self, x, y, meta, mask=None, has_mask=None):
        """MixUp hoặc CutMix (mỗi cái 50%) với xác suất mix_p cho cả batch."""
        c = self.c
        if c["mix_p"] <= 0 or random.random() >= c["mix_p"]:
            return x, y, meta, mask, has_mask
        perm = torch.randperm(x.shape[0], device=x.device)
        if random.random() < 0.5:
            lam = random.betavariate(c["mixup_alpha"], c["mixup_alpha"])
            x = lam * x + (1 - lam) * x[perm]
            if mask is not None:
                mask = lam * mask + (1 - lam) * mask[perm]
        else:
            lam = random.betavariate(c["cutmix_alpha"], c["cutmix_alpha"])
            H, W = x.shape[-2:]
            ch, cw = int(H * math.sqrt(1 - lam)), int(W * math.sqrt(1 - lam))
            cy, cx = random.randint(0, H - 1), random.randint(0, W - 1)
            y1, y2 = max(cy - ch // 2, 0), min(cy + ch // 2, H)
            x1, x2 = max(cx - cw // 2, 0), min(cx + cw // 2, W)
            x = x.clone()
            x[:, :, y1:y2, x1:x2] = x[perm][:, :, y1:y2, x1:x2]
            if mask is not None:
                mask = mask.clone()
                mask[:, :, y1:y2, x1:x2] = mask[perm][:, :, y1:y2, x1:x2]
            lam = 1 - (y2 - y1) * (x2 - x1) / (H * W)
        y = lam * y + (1 - lam) * y[perm]
        meta = lam * meta + (1 - lam) * meta[perm]
        if has_mask is not None:
            has_mask = has_mask & has_mask[perm]
        return x, y, meta, mask, has_mask
