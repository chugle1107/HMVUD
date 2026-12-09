#!/usr/bin/env python
"""Tạo cache ảnh vuông SxS (uint8 memmap) từ bộ dermnet_dataset_384_v1, đã áp Shades of Gray.

Mỗi ảnh: resize cạnh ngắn về S, cắt giữa SxS, Shades of Gray (p=6). Mask đi theo đúng phép cắt đó.
Kết quả trong --out: images.u8 [N,S,S,3], masks.u8 [M,S,S], index.csv (metadata + mask_idx), cache_info.json
(kèm mean/std tính trên split train).

    python prepare_cache.py --src data/dermnet_dataset_384_v1 --out data/cache_256 --size 256
    python prepare_cache.py --src ... --out data/cache_small --subset-per-class 20   # tập nhỏ để debug
"""
import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from hmvud.preprocess import load_square, shades_of_gray

_G = {}


def _init(out, n, n_masks, size, sog_p):
    _G["img"] = np.memmap(out / "images.u8", np.uint8, "r+", shape=(n, size, size, 3))
    _G["mask"] = np.memmap(out / "masks.u8", np.uint8, "r+", shape=(max(n_masks, 1), size, size))
    _G["size"], _G["p"] = size, sog_p


def _work(task):
    row, img_path, mask_row, mask_path = task
    a = load_square(img_path, _G["size"], Image.BICUBIC, "RGB")
    if _G["p"] > 0:
        a = shades_of_gray(a, _G["p"])
    _G["img"][row] = a
    if mask_row >= 0:
        _G["mask"][mask_row] = load_square(mask_path, _G["size"], Image.BILINEAR, "L")
    x = a.reshape(-1, 3).astype(np.float64) / 255
    return row, x.mean(0), (x ** 2).mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="thư mục dermnet_dataset_384_v1 (có metadata.csv, images/, masks/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--sog-p", type=int, default=6, help="0 = không dùng Shades of Gray")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--subset-per-class", type=int, default=0, help=">0: chỉ lấy K ảnh / (split, fold, lớp) để debug")
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(src / "metadata.csv", low_memory=False)
    if args.subset_per_class:
        df = df.groupby(["split", "fold", "label"], group_keys=False).head(args.subset_per_class)
    df = df.reset_index(drop=True)

    img_paths = [src / "images" / f"{i}.jpg" for i in df["image_id"]]
    missing = [p for p in img_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} ảnh không tìm thấy, vd {missing[:3]}")
    has_mask = df["has_mask"].astype(str).str.lower().isin(["true", "1"]).to_numpy().copy()
    mask_paths = [src / "masks" / f"{i}.png" for i in df["image_id"]]
    has_mask &= np.array([p.exists() for p in mask_paths])
    df["mask_idx"] = -1
    df.loc[has_mask, "mask_idx"] = np.arange(has_mask.sum())
    n, n_masks, S = len(df), int(has_mask.sum()), args.size

    np.memmap(out / "images.u8", np.uint8, "w+", shape=(n, S, S, 3)).flush()
    np.memmap(out / "masks.u8", np.uint8, "w+", shape=(max(n_masks, 1), S, S)).flush()
    tasks = [(i, str(img_paths[i]), int(df.at[i, "mask_idx"]), str(mask_paths[i])) for i in range(n)]
    is_train = (df["split"] == "train").to_numpy()
    s1, s2, cnt = np.zeros(3), np.zeros(3), 0
    t0 = time.time()
    with Pool(args.workers, initializer=_init, initargs=(out, n, n_masks, S, args.sog_p)) as pool:
        for k, (row, m1, m2) in enumerate(pool.imap_unordered(_work, tasks, chunksize=64)):
            if is_train[row]:
                s1, s2, cnt = s1 + m1, s2 + m2, cnt + 1
            if (k + 1) % 5000 == 0:
                print(f"{k + 1}/{n} ảnh, {time.time() - t0:.0f}s", flush=True)
    mean = s1 / max(cnt, 1)
    std = np.sqrt(np.maximum(s2 / max(cnt, 1) - mean ** 2, 1e-8))
    df.to_csv(out / "index.csv", index=False)
    info = {"size": S, "n": n, "n_masks": n_masks, "sog_p": args.sog_p, "mean": mean.round(4).tolist(),
            "std": std.round(4).tolist(), "src": str(src), "subset_per_class": args.subset_per_class}
    (out / "cache_info.json").write_text(json.dumps(info, indent=2))
    print(f"Xong {n} ảnh, {n_masks} mask trong {time.time() - t0:.0f}s ->", out)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
