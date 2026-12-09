"""Augmentation & tiền xử lý ảnh lúc đọc (albumentations 2.x)."""
import albumentations as A
import cv2
import numpy as np
from albumentations.pytorch import ToTensorV2

from dermnet.constants import IMG_MEAN, IMG_STD


def shades_of_gray(img: np.ndarray, p: int = 6, **kwargs) -> np.ndarray:
    """Cân bằng màu Shades of Gray (Barata et al. 2015): ước lượng màu nguồn sáng bằng
    chuẩn Minkowski bậc p rồi đưa về ánh sáng trung tính. img: uint8 RGB."""
    # ước lượng nguồn sáng trên ảnh lấy mẫu thưa (1/16 số pixel) — kết quả gần như y hệt, nhanh hơn nhiều
    small = img[::4, ::4].reshape(-1, 3).astype(np.float32) / 255.0
    illum = np.power(np.mean(np.power(small, p), axis=0), 1.0 / p)
    illum = illum / (np.linalg.norm(illum) + 1e-6)
    gain = 1.0 / (illum * np.sqrt(3) + 1e-6)
    # áp gain từng kênh bằng bảng tra (LUT) — nhanh hơn nhân số thực trên toàn ảnh
    lut = np.clip(np.arange(256, dtype=np.float32)[:, None] * gain[None, :], 0, 255).astype(np.uint8)
    return cv2.LUT(np.ascontiguousarray(img), lut.reshape(256, 1, 3))


def random_vignette(img: np.ndarray, **kwargs) -> np.ndarray:
    """Giả lập viền tối tròn/elip của ống kính soi da, đặt NGẪU NHIÊN trên mọi ảnh mọi lớp.

    Lý do: trong dữ liệu gốc, viền tối tương quan với nhãn (NV 12% vs AK 50%) và baseline đã học tắt
    theo nó (recall NV có viền tối 0.21–0.31 vs 0.57–0.65). Thêm viền tối ngẫu nhiên phá tương quan này.
    """
    rng = np.random.default_rng()
    h, w = img.shape[:2]
    cy = h / 2 + rng.uniform(-0.08, 0.08) * h
    cx = w / 2 + rng.uniform(-0.08, 0.08) * w
    r = rng.uniform(0.50, 0.72) * min(h, w)        # < nửa đường chéo -> chắc chắn có góc tối
    ry = r * rng.uniform(0.9, 1.1)
    soft = rng.uniform(0.02, 0.10) * r             # độ mềm của mép
    yy, xx = np.ogrid[:h, :w]
    d = np.sqrt(((xx - cx) / r) ** 2 + ((yy - cy) / ry) ** 2) * r
    alpha = np.clip((d - r) / soft + 1.0, 0.0, 1.0)[..., None]   # 0 trong vòng, 1 ngoài vòng
    dark = rng.uniform(0, 25)                                   # màu viền: đen tới xám rất tối
    out = img.astype(np.float32) * (1 - alpha) + dark * alpha
    return out.astype(np.uint8)


def build_transforms(cfg: dict, train: bool) -> A.Compose:
    size = cfg["img_size"]
    pre = [A.Lambda(image=shades_of_gray, p=1.0)] if cfg.get("color_constancy", True) else []
    post = [A.Normalize(mean=IMG_MEAN, std=IMG_STD), ToTensorV2()]

    if not train:
        return A.Compose(pre + [A.Resize(size, size)] + post)

    aug = [
        A.RandomResizedCrop(size=(size, size), scale=(0.3, 1.0), ratio=(0.75, 1.333)),
        # ảnh da không có hướng cố định -> xoay/lật mọi hướng
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=1.0),
        A.Affine(rotate=(-30, 30), scale=(0.9, 1.1), shear=(-8, 8),
                 border_mode=cv2.BORDER_REFLECT_101, p=0.5),
        A.Lambda(image=random_vignette, p=cfg.get("vignette_p", 0.0)),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.03, p=0.8),
        A.OneOf([A.GaussianBlur(blur_limit=(3, 5)),
                 A.GaussNoise(std_range=(0.02, 0.06))], p=0.2),
    ]
    return A.Compose(pre + aug + post)
