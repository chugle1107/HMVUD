"""Tải ảnh BỔ SUNG từ ISIC Archive cho các lớp yếu (SCC, AK, DF, VASC) — chỉ dùng để TRAIN.

- Lấy ảnh dermoscopy + ảnh lâm sàng cận cảnh ("clinical: close-up"); bỏ ảnh TBP (ảnh cắt từ máy chụp toàn thân,
  độ phân giải thấp, khác hẳn loại ảnh của đồ án).
- Bỏ mọi ảnh đã có trong ISIC 2019 (theo isic_id) và mọi ảnh CÙNG TỔN THƯƠNG (lesion_id) với một ảnh ISIC 2019
  → không rò rỉ sang val/test. Lọc trùng gần (hash ảnh) làm ở bước tiền xử lý.
- Ghi giấy phép + attribution từng ảnh (CC-0 / CC-BY / CC-BY-NC — dùng cho học thuật).

  python scripts/fetch_isic_extra.py                              # E12: SCC/AK/DF/VASC → data/raw/isic_extra/
  python scripts/fetch_isic_extra.py --set e13                    # E13: MEL/BCC/BKL   → data/raw/isic_extra_e13/
"""
import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
API = "https://api.isic-archive.com/api/v2/images/search/"
TYPES = '(image_type:dermoscopic OR image_type:"clinical: close-up")'
SETS = {}
SETS["e12"] = {  # lớp của đồ án → truy vấn chẩn đoán trong ISIC Archive (khớp định nghĩa lớp ISIC 2019)
    "SCC": 'diagnosis_3:"Squamous cell carcinoma, NOS" OR diagnosis_3:"Squamous cell carcinoma, Invasive" '
           'OR diagnosis_3:"Squamous cell carcinoma in situ"',
    "AK": 'diagnosis_3:"Solar or actinic keratosis"',
    "DF": 'diagnosis_3:"Dermatofibroma"',
    "VASC": 'diagnosis_2:"Benign soft tissue proliferations - Vascular"',
}
SETS["e13"] = {  # lớp phổ biến nhưng hay nhầm (MEL↔NV, BKL↔MEL); bỏ "Melanoma metastasis" (không phải tổn thương da nguyên phát)
    "MEL": 'diagnosis_3:"Melanoma, NOS" OR diagnosis_3:"Melanoma in situ" OR diagnosis_3:"Melanoma Invasive"',
    "BCC": 'diagnosis_3:"Basal cell carcinoma"',
    "BKL": 'diagnosis_3:"Seborrheic keratosis" OR diagnosis_3:"Pigmented benign keratosis" '
           'OR diagnosis_3:"Solar lentigo" OR diagnosis_3:"Lichen planus like keratosis"',
}


def search(query):
    url, params, rows = API, {"query": query, "limit": 100}, []
    while url:
        for attempt in range(5):
            try:
                r = requests.get(url, params=params, timeout=60)
                r.raise_for_status()
                break
            except requests.RequestException as e:
                print(f"  thử lại ({e})", flush=True)
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"không gọi được {url}")
        d = r.json()
        rows += d["results"]
        url, params = d.get("next"), None  # 'next' đã chứa sẵn tham số
        print(f"  {len(rows)}/{d['count']}", end="\r", flush=True)
    print()
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="e12", choices=list(SETS))
    args = ap.parse_args()
    CLASSES = SETS[args.set]
    OUT = ROOT / "data" / "raw" / ("isic_extra" if args.set == "e12" else f"isic_extra_{args.set}")
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    isic2019 = pd.read_csv(ROOT / "data" / "raw" / "ISIC_2019_Training_GroundTruth.csv", usecols=["image"])
    ids2019 = set(isic2019["image"].str.replace("_downsampled", "", regex=False))

    rows = []
    for cls, q in CLASSES.items():
        print(f"[{cls}] {q}")
        for it in search(f"({q}) AND {TYPES}"):
            c, a = it["metadata"].get("clinical", {}), it["metadata"].get("acquisition", {})
            rows.append({"isic_id": it["isic_id"], "label_name": cls, "image_type": a.get("image_type"),
                         "diagnosis_3": c.get("diagnosis_3"), "confirm": c.get("diagnosis_confirm_type"),
                         "age_approx": c.get("age_approx"), "sex": c.get("sex"),
                         # ISIC Archive hiện dùng anatom_site_1/2 + _special (không còn anatom_site_general)
                         "anatom_site_1": c.get("anatom_site_1"), "anatom_site_2": c.get("anatom_site_2"),
                         "anatom_site_special": c.get("anatom_site_special"),
                         "lesion_id": c.get("lesion_id"), "patient_id": c.get("patient_id"),
                         "license": it.get("copyright_license"), "attribution": it.get("attribution"),
                         "url": it["files"]["full"]["url"], "size": it["files"]["full"]["size"]})
    df = pd.DataFrame(rows).drop_duplicates("isic_id")
    n0 = len(df)
    in2019 = df["isic_id"].isin(ids2019)
    lesions2019 = set(df.loc[in2019, "lesion_id"].dropna())  # tổn thương đã có mặt trong ISIC 2019
    same_lesion = df["lesion_id"].isin(lesions2019) & ~in2019
    df["keep"] = ~in2019 & ~same_lesion
    print(f"Ứng viên {n0} | đã có trong ISIC 2019: {int(in2019.sum())} | cùng tổn thương với ISIC 2019: "
          f"{int(same_lesion.sum())} | giữ: {int(df.keep.sum())}")
    print(pd.crosstab(df[df.keep].label_name, df[df.keep].image_type))
    print("Giấy phép:", df[df.keep].license.value_counts().to_dict())
    df.to_csv(OUT / "candidates.csv", index=False, quoting=csv.QUOTE_NONNUMERIC)

    todo = df[df.keep & ~df.isic_id.map(lambda i: (OUT / "images" / f"{i}.jpg").exists())]
    print(f"Tải {len(todo)} ảnh (~{todo['size'].sum() / 1e9:.1f} GB)...")

    def get(row):
        for attempt in range(5):
            try:
                r = requests.get(row.url, timeout=120)
                r.raise_for_status()
                (OUT / "images" / f"{row.isic_id}.jpg").write_bytes(r.content)
                return None
            except requests.RequestException as e:
                err = str(e)
                time.sleep(3 * (attempt + 1))
        return (row.isic_id, err)

    with ThreadPoolExecutor(16) as ex:
        fails = [f for f in ex.map(get, todo.itertuples()) if f]
    print(f"Xong. Lỗi: {len(fails)}" + (f" ví dụ {fails[:3]}" if fails else ""))
    json.dump(fails, open(OUT / "download_errors.json", "w"))


if __name__ == "__main__":
    main()
