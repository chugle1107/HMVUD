"""Tạo bản dữ liệu vuông nhỏ hơn (mặc định 288×288) từ data/processed (cạnh ngắn 384) để train nhanh hơn.

Lý do: pipeline train/val đằng nào cũng đưa ảnh về 256×256 vuông; lưu sẵn 288×288 giảm ~2.4 lần số pixel
phải giải mã mỗi lần đọc → bớt nút cổ chai CPU. Bản 384 giữ nguyên cho fine-tune độ phân giải cao về sau.

  python scripts/make_variant.py --size 288
"""
import argparse
import os
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "processed"


def work(args):
    name, size, out = args
    img = cv2.imread(str(SRC / "images" / f"{name}.jpg"))
    cv2.imwrite(str(out / "images" / f"{name}.jpg"), cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    m = SRC / "masks" / f"{name}.png"
    if m.exists():
        mk = cv2.imread(str(m), cv2.IMREAD_GRAYSCALE)
        cv2.imwrite(str(out / "masks" / f"{name}.png"), cv2.resize(mk, (size, size), interpolation=cv2.INTER_NEAREST))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=288)
    args = ap.parse_args()
    out = ROOT / "data" / f"processed{args.size}"
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    for f in ["metadata.csv", "classes.json", "split_summary.txt"]:
        shutil.copy(SRC / f, out / f)
    names = [p.stem for p in (SRC / "images").glob("*.jpg")]
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        list(tqdm(pool.imap_unordered(work, [(n, args.size, out) for n in names], chunksize=64), total=len(names)))
    n_img = len(list((out / "images").glob("*.jpg")))
    n_mask = len(list((out / "masks").glob("*.png")))
    print(f"Xong: {out} | {n_img} ảnh | {n_mask} mask")


if __name__ == "__main__":
    main()
