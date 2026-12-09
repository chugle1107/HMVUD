"""Tiền xử lý dữ liệu: ISIC 2019 (dermoscopy) + PAD-UFES-20 (ảnh điện thoại).

Các bước:
  1. Gộp nhãn hai bộ về 8 lớp chung, chuẩn hóa metadata (tuổi, giới, vị trí, triệu chứng).
  2. Cắt viền đen của ảnh dermoscopy, resize cạnh ngắn về 384px (giữ tỉ lệ).
  3. Ghép mask phân vùng (HAM10000 + ISIC 2018 Task 1), cắt/resize khớp với ảnh.
  4. Chia dữ liệu: tập test cố định ~1/7 + 5 fold cho phần còn lại,
     group theo lesion_id (ISIC) / patient_id (PAD) để không rò rỉ dữ liệu.

Chạy:  python scripts/preprocess.py            (bỏ qua ảnh đã xử lý)
       python scripts/preprocess.py --overwrite
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dermnet.constants import (CLASS_NAMES_VI, CLASS_TO_IDX, CLASSES,  # noqa: E402
                               PAD_REGION_TO_SITE, PAD_TO_CLASS, RISK_GROUP)

RAW = ROOT / "data" / "raw"
# Độ phân giải đọc từ biến môi trường (không phải argparse) để các tiến trình con của Pool trên Windows (spawn)
# cũng thấy: PREP_SHORT_SIDE=512 python scripts/preprocess.py → data/processed512 (mặc định 384 → data/processed).
SHORT_SIDE = int(os.environ.get("PREP_SHORT_SIDE", "384"))
OUT = ROOT / "data" / ("processed" if SHORT_SIDE == 384 else f"processed{SHORT_SIDE}")
SEED = 42
SYMPTOMS = ["itch", "grew", "hurt", "changed", "bleed", "elevation"]
ISIC_LABEL_COLS = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]


# ----------------------------------------------------------------------------- metadata
def build_isic() -> pd.DataFrame:
    gt = pd.read_csv(RAW / "ISIC_2019_Training_GroundTruth.csv")
    md = pd.read_csv(RAW / "ISIC_2019_Training_Metadata.csv")
    assert (gt[ISIC_LABEL_COLS].sum(axis=1) == 1).all(), "ISIC: mỗi ảnh phải có đúng 1 nhãn"
    df = gt[["image"]].merge(md, on="image", how="left")
    df["label_name"] = gt[ISIC_LABEL_COLS].idxmax(axis=1).values

    masks = {}
    for p in (RAW / "masks_isic2018").rglob("*_segmentation.png"):
        masks[p.name.replace("_segmentation.png", "")] = p
    for p in (RAW / "masks_ham10000").rglob("*_segmentation.png"):
        masks[p.name.replace("_segmentation.png", "")] = p

    base = df["image"].str.replace("_downsampled", "", regex=False)
    img_dir = RAW / "ISIC_2019_Training_Input"
    missing = [i for i in df["image"] if not (img_dir / f"{i}.jpg").exists()]
    assert not missing, f"ISIC: thiếu {len(missing)} ảnh trong {img_dir}, ví dụ {missing[:3]}"
    return pd.DataFrame({
        "image_id": df["image"],
        "source": "isic2019",
        "modality": "dermoscopy",
        "label_name": df["label_name"],
        "group_id": np.where(df["lesion_id"].notna(), "isic_" + df["lesion_id"].astype(str),
                             "isic_img_" + base),
        "age": df["age_approx"],
        "sex": df["sex"].fillna("unknown"),
        "site": df["anatom_site_general"].fillna("unknown"),
        "fitzpatrick": np.nan,
        **{s: -1 for s in SYMPTOMS},
        "src_path": [str(img_dir / f"{i}.jpg") for i in df["image"]],
        "mask_src": [str(masks[b]) if b in masks else "" for b in base],
    })


def build_pad() -> pd.DataFrame:
    pad_dir = RAW / "pad_ufes20"
    md = pd.read_csv(pad_dir / "metadata.csv")
    paths = {p.name: p for p in (pad_dir / "images").rglob("*.png")}
    missing = set(md["img_id"]) - set(paths)
    assert not missing, f"PAD: thiếu {len(missing)} ảnh, ví dụ {list(missing)[:3]}"

    def sym(col):  # True->1, False->0, thiếu/UNK -> -1
        return md[col].map({True: 1, False: 0, "True": 1, "False": 0}).fillna(-1).astype(int)

    return pd.DataFrame({
        "image_id": md["img_id"].str.replace(".png", "", regex=False),
        "source": "pad_ufes20",
        "modality": "clinical",
        "label_name": md["diagnostic"].map(PAD_TO_CLASS),
        "group_id": "pad_" + md["patient_id"].astype(str),
        "age": md["age"],
        "sex": md["gender"].str.lower().fillna("unknown"),
        "site": md["region"].map(PAD_REGION_TO_SITE).fillna("unknown"),
        "fitzpatrick": md["fitspatrick"],
        **{s: sym(s) for s in SYMPTOMS},
        "src_path": [str(paths[i]) for i in md["img_id"]],
        "mask_src": "",
    })


# ----------------------------------------------------------------------------- ảnh
def dark_border_box(arr: np.ndarray, thr: float = 20, row_frac: float = 0.05):
    """Hộp bao vùng sáng (bỏ viền đen/vignette tròn của kính soi da). Trả về (x0,y0,x1,y1)."""
    h, w = arr.shape[:2]
    bright = arr.mean(axis=2) > thr
    rows = np.where(bright.mean(axis=1) > row_frac)[0]
    cols = np.where(bright.mean(axis=0) > row_frac)[0]
    if len(rows) == 0 or len(cols) == 0:
        return 0, 0, w, h
    x0, y0, x1, y1 = cols[0], rows[0], cols[-1] + 1, rows[-1] + 1
    if (x1 - x0) * (y1 - y0) < 0.3 * w * h:  # cắt quá nhiều -> ảnh tối bất thường, giữ nguyên
        return 0, 0, w, h
    return x0, y0, x1, y1


def process_one(job):
    row, overwrite = job
    img_out = OUT / "images" / f"{row['image_id']}.jpg"
    mask_out = OUT / "masks" / f"{row['image_id']}.png"
    res = {"image_id": row["image_id"], "error": ""}
    try:
        if img_out.exists() and not overwrite and (not row["mask_src"] or mask_out.exists()):
            with Image.open(img_out) as im:
                res.update(out_w=im.width, out_h=im.height, orig_w=-1, orig_h=-1, cropped=-1)
            return res

        im = Image.open(row["src_path"])
        orig_w, orig_h = im.size
        if im.format == "JPEG":  # giải mã thu nhỏ trực tiếp -> nhanh hơn nhiều với ảnh lớn
            s = 2 * SHORT_SIDE / min(orig_w, orig_h)
            if s < 1:
                im.draft("RGB", (int(orig_w * s), int(orig_h * s)))
        else:
            im = ImageOps.exif_transpose(im)
        im = im.convert("RGB")
        arr = np.asarray(im)

        if row["modality"] == "dermoscopy":
            x0, y0, x1, y1 = dark_border_box(arr)
        else:
            x0, y0, x1, y1 = 0, 0, im.width, im.height
        cropped = (x0, y0, x1, y1) != (0, 0, im.width, im.height)
        im = im.crop((x0, y0, x1, y1))

        scale = SHORT_SIDE / min(im.size)
        out_size = im.size if scale >= 1 else (round(im.width * scale), round(im.height * scale))
        im = im.resize(out_size, Image.LANCZOS)
        im.save(img_out, quality=95)

        if row["mask_src"]:
            # hộp cắt tính theo tỉ lệ để áp được cho mask có độ phân giải khác ảnh
            W, H = arr.shape[1], arr.shape[0]
            m = Image.open(row["mask_src"]).convert("L")
            mw, mh = m.size
            m = m.crop((round(x0 / W * mw), round(y0 / H * mh), round(x1 / W * mw), round(y1 / H * mh)))
            m = m.resize(out_size, Image.NEAREST)
            m = Image.fromarray(((np.asarray(m) > 127) * 255).astype(np.uint8))
            m.save(mask_out)

        res.update(out_w=out_size[0], out_h=out_size[1], orig_w=orig_w, orig_h=orig_h,
                   cropped=int(cropped))
    except Exception as e:  # ghi lỗi, không dừng cả tiến trình
        res["error"] = f"{type(e).__name__}: {e}"
    return res


# ----------------------------------------------------------------------------- chia dữ liệu
def make_splits(df: pd.DataFrame) -> pd.DataFrame:
    strat = df["modality"] + "_" + df["label_name"]
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    train_idx, test_idx = next(sgkf.split(df, strat, df["group_id"]))
    df["split"] = "train"
    df.loc[df.index[test_idx], "split"] = "test"
    df["fold"] = -1

    tr = df[df["split"] == "train"]
    sgkf5 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for k, (_, va) in enumerate(sgkf5.split(tr, strat[tr.index], tr["group_id"])):
        df.loc[tr.index[va], "fold"] = k

    # kiểm tra không có tổn thương/bệnh nhân nào nằm ở hai phía
    test_g = set(df.loc[df["split"] == "test", "group_id"])
    assert not test_g & set(df.loc[df["split"] == "train", "group_id"]), "Rò rỉ group train/test!"
    fold_sets = [set(df.loc[df["fold"] == k, "group_id"]) for k in range(5)]
    for a in range(5):
        for b in range(a + 1, 5):
            assert not fold_sets[a] & fold_sets[b], f"Rò rỉ group giữa fold {a} và {b}!"
    return df


def save_samples(df: pd.DataFrame, path: Path, n_per_class: int = 3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(len(CLASSES), n_per_class * 2, figsize=(n_per_class * 5, len(CLASSES) * 2.3))
    for r, c in enumerate(CLASSES):
        for j, modality in enumerate(["dermoscopy", "clinical"]):
            sub = df[(df["label_name"] == c) & (df["modality"] == modality)]
            pick = sub.iloc[rng.permutation(len(sub))[:n_per_class]] if len(sub) else sub
            for k in range(n_per_class):
                ax = axes[r, j * n_per_class + k]
                ax.axis("off")
                if k >= len(pick):
                    continue
                row = pick.iloc[k]
                img = np.asarray(Image.open(OUT / "images" / f"{row.image_id}.jpg"))
                ax.imshow(img)
                if row.has_mask:
                    m = np.asarray(Image.open(OUT / "masks" / f"{row.image_id}.png")) > 0
                    ax.contour(m, colors="lime", linewidths=0.8)
                ax.set_title(f"{c} · {'derm' if modality == 'dermoscopy' else 'phone'}", fontsize=8)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=90)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định cp1258 -> lỗi tiếng Việt
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "masks").mkdir(parents=True, exist_ok=True)

    df = pd.concat([build_isic(), build_pad()], ignore_index=True)
    assert df["label_name"].isin(CLASSES).all(), "Có nhãn ngoài 8 lớp"
    assert df["image_id"].is_unique
    df["label"] = df["label_name"].map(CLASS_TO_IDX)
    print(f"Tổng {len(df)} ảnh | dermoscopy {sum(df.modality == 'dermoscopy')} | "
          f"clinical {sum(df.modality == 'clinical')} | có mask {sum(df.mask_src != '')}")

    jobs = [(r, args.overwrite) for r in df[["image_id", "modality", "src_path", "mask_src"]].to_dict("records")]
    with Pool(args.workers) as pool:
        results = list(tqdm(pool.imap_unordered(process_one, jobs, chunksize=16), total=len(jobs)))
    res = pd.DataFrame(results)
    errors = res[res["error"] != ""]
    if len(errors):
        errors.to_csv(OUT / "errors.csv", index=False)
        print(f"⚠ {len(errors)} ảnh lỗi -> {OUT / 'errors.csv'}")
        if len(errors) > 0.01 * len(df):
            sys.exit("Quá 1% ảnh lỗi — dừng lại, xem errors.csv")
    elif (OUT / "errors.csv").exists():
        (OUT / "errors.csv").unlink()

    df = df.merge(res, on="image_id", how="left")
    df = df[df["error"] == ""].drop(columns=["error"]).reset_index(drop=True)
    df["has_mask"] = [(OUT / "masks" / f"{i}.png").exists() and m != "" for i, m in zip(df.image_id, df.mask_src)]
    if SHORT_SIDE == 384:
        df = make_splits(df)
    else:
        # bản độ phân giải khác LẤY NGUYÊN cách chia của bản 384 (mọi kết quả E1–E9 dựa trên nó) và phải có
        # đúng cùng tập ảnh — chỉ 1 ảnh lỗi cũng làm make_splits chia lại khác hẳn (đã gặp 23/11).
        ref = pd.read_csv(ROOT / "data" / "processed" / "metadata.csv", usecols=["image_id", "split", "fold"])
        assert set(df.image_id) == set(ref.image_id), (
            f"Tập ảnh khác bản 384: thiếu {len(set(ref.image_id) - set(df.image_id))}, "
            f"thừa {len(set(df.image_id) - set(ref.image_id))} — chạy lại để xử lý ảnh lỗi")
        df = df.merge(ref, on="image_id", how="left")
        print("Dùng nguyên cách chia của bản 384")

    cols =["image_id", "label", "label_name", "source", "modality", "group_id", "split", "fold",
            "has_mask", "age", "sex", "site", "fitzpatrick", *SYMPTOMS,
            "orig_w", "orig_h", "out_w", "out_h", "cropped"]
    df[cols].to_csv(OUT / "metadata.csv", index=False)
    json.dump({"classes": CLASSES, "names_vi": CLASS_NAMES_VI, "risk_group": RISK_GROUP},
              open(OUT / "classes.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # báo cáo
    lines = [f"Tổng ảnh: {len(df)}", f"Ảnh có mask: {int(df.has_mask.sum())}",
             f"Dermoscopy đã cắt viền đen: {int((df.cropped == 1).sum())}",
             f"Ảnh nhỏ hơn {SHORT_SIDE}px cạnh ngắn: {int((df[['out_w', 'out_h']].min(axis=1) < SHORT_SIDE).sum())}",
             "", "Số ảnh theo split/fold × lớp:",
             pd.crosstab([df.split, df.fold], df.label_name).reindex(columns=CLASSES, fill_value=0).to_string(),
             "", "Số ảnh theo split × modality:", pd.crosstab(df.split, df.modality).to_string()]
    report = "\n".join(lines)
    (OUT / "split_summary.txt").write_text(report, encoding="utf-8")
    print(report)

    if SHORT_SIDE != 384:
        return  # không ghi đè hình mẫu của bản 384 trong báo cáo
    save_samples(df, ROOT / "reports" / "figures" / "preprocess_samples.png")
    print(f"Ảnh mẫu: {ROOT / 'reports' / 'figures' / 'preprocess_samples.png'}")


if __name__ == "__main__":
    main()
