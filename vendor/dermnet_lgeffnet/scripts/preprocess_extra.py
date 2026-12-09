"""Tiền xử lý ảnh BỔ SUNG từ ISIC Archive (scripts/fetch_isic_extra.py) và thêm vào metadata.csv với split="extra".

- Dùng ĐÚNG hàm process_one của scripts/preprocess.py (cắt viền đen dermoscopy, resize cạnh ngắn).
- Ảnh extra CHỈ dùng để train: load_split(..., extra=True) thêm chúng vào train của MỌI fold; val/test không đổi.
  Code cũ (extra=False) bỏ qua các dòng này → mọi kết quả E1–E11 không bị ảnh hưởng.
- Bỏ toàn bộ ảnh có attribution "Federal University of Espírito Santo (UFES)": ISIC Archive chứa lại chính PAD-UFES-20
  (922 ảnh, kiểm tra 23/11: dHash khoảng cách 0 với ảnh PAT_* của mình, cùng nhãn).
- Lọc ảnh trùng gần: dHash 64 bit trên ảnh đã xử lý; bỏ ảnh extra có Hamming ≤ 2 với BẤT KỲ ảnh nào của bộ gốc
  (train/val/test). Ngưỡng 2 chọn bằng cách xem cặp ảnh: khoảng cách 0–2 là cùng ảnh; 3–6 là tổn thương khác (báo nhầm).

  PREP_SHORT_SIDE=384 python scripts/preprocess_extra.py     → data/processed (chạy trước: bản 384 dùng để lọc trùng)
  PREP_SHORT_SIDE=512 python scripts/preprocess_extra.py     → data/processed512 (dùng lại danh sách đã lọc)
  ... --set e13   → ảnh MEL/BCC/BKL (data/raw/isic_extra_e13), split="extra_e13"; lọc trùng với MỌI ảnh đã có (kể cả E12)
"""
import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocess as P  # noqa: E402  (SHORT_SIDE/OUT lấy từ PREP_SHORT_SIDE như preprocess.py)

RAW = P.ROOT / "data" / "raw" / "isic_extra"  # đổi theo --set trong main()
SPLIT = "extra"
REF = P.ROOT / "data" / "processed"  # bản 384 — nơi lọc trùng và giữ danh sách đã duyệt
HAMMING_MAX = 2
PAD_ATTRIBUTION = "Federal University of Espírito Santo (UFES)"


def map_site(r) -> str:
    sp, s1, s2 = r["anatom_site_special"], r["anatom_site_1"], r["anatom_site_2"]
    if sp in ("acral palms or soles", "acral NOS"):
        return "palms/soles"
    if sp == "oral or genital" or s1 == "Anogenital region":
        return "oral/genital"
    if s1 == "Trunk":
        return {"Anterior trunk": "anterior torso", "Posterior trunk": "posterior torso",
                "Lateral trunk": "lateral torso", "Buttock": "posterior torso"}.get(s2, "unknown")
    return {"Head and neck": "head/neck", "Upper extremity": "upper extremity",
            "Lower extremity": "lower extremity"}.get(s1, "unknown")


def build_extra() -> pd.DataFrame:
    c = pd.read_csv(RAW / "candidates.csv")
    c = c[c["keep"] & (c["attribution"] != PAD_ATTRIBUTION)].reset_index(drop=True)
    return pd.DataFrame({
        "image_id": c["isic_id"],
        "source": "isic_archive",
        "modality": np.where(c["image_type"] == "dermoscopic", "dermoscopy", "clinical"),
        "label_name": c["label_name"],
        "group_id": np.where(c["lesion_id"].notna(), "isicx_" + c["lesion_id"].astype(str), "isicx_img_" + c["isic_id"]),
        "age": c["age_approx"],
        "sex": c["sex"].fillna("unknown"),
        "site": c.apply(map_site, axis=1),
        "fitzpatrick": np.nan,
        **{s: -1 for s in P.SYMPTOMS},
        "src_path": [str(RAW / "images" / f"{i}.jpg") for i in c["isic_id"]],
        "mask_src": "",
        "license": c["license"], "attribution": c["attribution"],
    })


def dhash(path: Path) -> int:
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def hashes(paths, workers):
    with Pool(workers) as pool:
        return np.array(list(tqdm(pool.imap(dhash, paths, chunksize=64), total=len(paths))), dtype=np.uint64)


def main():
    global RAW, SPLIT
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="e12")
    args = ap.parse_args()
    if args.set != "e12":
        RAW, SPLIT = P.ROOT / "data" / "raw" / f"isic_extra_{args.set}", f"extra_{args.set}"
    workers = max(1, (os.cpu_count() or 2) - 1)
    meta_path = P.OUT / "metadata.csv"
    base = pd.read_csv(meta_path)
    base = base[base["split"] != SPLIT]  # chạy lại được: bỏ các dòng của chính bộ này (bộ gốc + bộ extra khác giữ lại để lọc trùng)
    df = build_extra()
    assert not set(df.image_id) & set(base.image_id), "ảnh extra trùng id với bộ gốc"
    df["label"] = df["label_name"].map(P.CLASS_TO_IDX)
    print(f"[{P.SHORT_SIDE}px] {len(df)} ảnh extra | {df.modality.value_counts().to_dict()}")

    jobs = [(r, False) for r in df[["image_id", "modality", "src_path", "mask_src"]].to_dict("records")]
    with Pool(workers) as pool:
        res = pd.DataFrame(list(tqdm(pool.imap_unordered(P.process_one, jobs, chunksize=16), total=len(jobs))))
    err = res[res["error"] != ""]
    assert len(err) <= 0.01 * len(df), f"quá nhiều ảnh lỗi: {err.head()}"
    df = df.merge(res[res["error"] == ""].drop(columns="error"), on="image_id")

    if P.SHORT_SIDE == 384:  # lọc trùng gần với TOÀN BỘ bộ gốc, ghi danh sách giữ lại
        print("dHash bộ gốc + extra...")
        hb = hashes([str(P.OUT / "images" / f"{i}.jpg") for i in base.image_id], workers)
        he = hashes([str(P.OUT / "images" / f"{i}.jpg") for i in df.image_id], workers)
        hb_bits = np.unpackbits(hb.view(np.uint8).reshape(-1, 8), axis=1).astype(bool)
        dup = np.zeros(len(he), bool)
        for s in range(0, len(he), 64):
            e_bits = np.unpackbits(he[s:s + 64].view(np.uint8).reshape(-1, 8), axis=1).astype(bool)
            dist = (e_bits[:, None, :] != hb_bits[None, :, :]).sum(-1)
            dup[s:s + 64] = dist.min(1) <= HAMMING_MAX
        print(f"Trùng gần với bộ gốc (Hamming ≤ {HAMMING_MAX}): {int(dup.sum())} ảnh → bỏ")
        df.loc[dup, ["image_id", "label_name"]].to_csv(RAW / "near_duplicates.csv", index=False)
        df = df[~dup]
        df[["image_id"]].to_csv(RAW / "kept_ids.csv", index=False)
    else:
        kept = set(pd.read_csv(RAW / "kept_ids.csv").image_id)
        df = df[df.image_id.isin(kept)]

    df["split"], df["fold"], df["has_mask"] = SPLIT, -2, False
    out = pd.concat([base, df[[c for c in base.columns if c in df.columns]]], ignore_index=True)
    out.to_csv(meta_path, index=False)
    df[["image_id", "label_name", "modality", "license", "attribution"]].to_csv(P.OUT / f"{SPLIT}_sources.csv", index=False)
    print(f"Đã thêm {len(df)} ảnh extra vào {meta_path}")
    print(pd.crosstab(df.label_name, df.modality))
    print("site:", df.site.value_counts().to_dict())


if __name__ == "__main__":
    main()
