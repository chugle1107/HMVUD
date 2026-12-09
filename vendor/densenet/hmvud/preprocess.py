"""Tiền xử lý dùng chung cho tạo cache (prepare_cache.py) và suy luận (demo): resize cạnh ngắn, cắt giữa,
Shades of Gray."""
import numpy as np
from PIL import Image


def shades_of_gray(img: np.ndarray, p: int = 6) -> np.ndarray:
    x = img.astype(np.float32)
    illum = np.power(np.mean(np.power(x, p), axis=(0, 1)), 1.0 / p)
    illum = illum / (np.sqrt(np.sum(illum ** 2)) + 1e-6)
    return np.clip(x / (illum * np.sqrt(3) + 1e-6), 0, 255).astype(np.uint8)


def square_crop(im: Image.Image, size: int, resample=Image.BICUBIC) -> np.ndarray:
    w, h = im.size
    s = size / min(w, h)
    nw, nh = max(size, round(w * s)), max(size, round(h * s))
    im = im.resize((nw, nh), resample)
    left, top = (nw - size) // 2, (nh - size) // 2
    return np.asarray(im.crop((left, top, left + size, top + size)))


def load_square(path, size, resample, mode):
    with Image.open(path) as im:
        return square_crop(im.convert(mode), size, resample)
