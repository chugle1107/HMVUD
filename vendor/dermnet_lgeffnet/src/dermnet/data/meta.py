"""Mã hóa metadata lâm sàng thành vector số cố định (30 chiều).

Mỗi trường có thể thiếu → dùng cờ "missing" riêng thay vì đoán giá trị, để mô hình
phân biệt được "không có thông tin" với "giá trị = 0".
"""
import numpy as np
import pandas as pd

from dermnet.constants import MODALITIES, SEXES, SITES, SYMPTOMS

META_FIELDS = (
    ["age", "age_missing"]
    + [f"sex_{s}" for s in SEXES]
    + [f"site_{s}" for s in SITES]
    + [f"modality_{m}" for m in MODALITIES]
    + [x for s in SYMPTOMS for x in (s, f"{s}_missing")]
    + ["fitzpatrick", "fitzpatrick_missing"]
)
META_DIM = len(META_FIELDS)


_IDX = {name: i for i, name in enumerate(META_FIELDS)}
_MOD_IDX = [_IDX[f"modality_{m}"] for m in MODALITIES]


def drop_metadata(vec: np.ndarray) -> np.ndarray:
    """Xóa toàn bộ metadata lâm sàng (giữ loại ảnh) → như người dùng không nhập gì.
    Dùng ngẫu nhiên khi train để mô hình vẫn chạy tốt lúc demo thiếu thông tin."""
    out = np.zeros_like(vec)
    out[_MOD_IDX] = vec[_MOD_IDX]
    for name in ["age_missing", "sex_unknown", "site_unknown", "fitzpatrick_missing",
                 *[f"{s}_missing" for s in SYMPTOMS]]:
        out[_IDX[name]] = 1.0
    return out


def encode_metadata(df: pd.DataFrame) -> np.ndarray:
    n = len(df)
    out = np.zeros((n, META_DIM), dtype=np.float32)
    col = {name: i for i, name in enumerate(META_FIELDS)}

    age = pd.to_numeric(df["age"], errors="coerce")
    out[:, col["age"]] = np.nan_to_num(age.values / 100.0)
    out[:, col["age_missing"]] = age.isna().values

    for s in SEXES:
        out[:, col[f"sex_{s}"]] = (df["sex"].fillna("unknown").values == s)
    for s in SITES:
        out[:, col[f"site_{s}"]] = (df["site"].fillna("unknown").values == s)
    for m in MODALITIES:
        out[:, col[f"modality_{m}"]] = (df["modality"].values == m)

    for s in SYMPTOMS:
        v = df[s].fillna(-1).astype(int).values
        out[:, col[s]] = (v == 1)
        out[:, col[f"{s}_missing"]] = (v == -1)

    fz = pd.to_numeric(df["fitzpatrick"], errors="coerce")
    out[:, col["fitzpatrick"]] = np.nan_to_num(fz.values / 6.0)
    out[:, col["fitzpatrick_missing"]] = fz.isna().values
    return out
