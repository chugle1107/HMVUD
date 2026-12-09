"""Đọc cache ảnh (memmap uint8, tạo bởi prepare_cache.py), mã hóa metadata, DataLoader theo batch."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import (BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler,
                              WeightedRandomSampler)

CLASSES = ["MEL", "BCC", "SCC", "AK", "NV", "BKL", "DF", "VASC"]
NUM_CLASSES = len(CLASSES)
NAMES_VI = {
    "MEL": "U hắc tố ác tính (melanoma)", "BCC": "Ung thư biểu mô tế bào đáy",
    "SCC": "Ung thư biểu mô tế bào vảy", "AK": "Dày sừng quang hóa", "NV": "Nốt ruồi lành tính",
    "BKL": "Dày sừng lành tính", "DF": "U xơ da", "VASC": "Tổn thương mạch máu",
}
RISK = {"MEL": "ác tính", "BCC": "ác tính", "SCC": "ác tính", "AK": "tiền ung thư",
        "NV": "lành tính", "BKL": "lành tính", "DF": "lành tính", "VASC": "lành tính"}
SEXES = ["male", "female"]
SITES = ["anterior torso", "posterior torso", "lateral torso", "head/neck", "upper extremity",
         "lower extremity", "palms/soles", "oral/genital"]
MODALITIES = ["dermoscopy", "clinical"]
SYMPTOMS = ["itch", "grew", "hurt", "changed", "bleed", "elevation"]
AGE_MEAN, AGE_STD = 58.0, 17.0


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    return df[name] if name in df else pd.Series(np.nan, index=df.index)


def encode_metadata(df: pd.DataFrame) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Mã hóa metadata thành vector số.

    Mọi trường "không biết" đều mã hóa thành 0, nên vector toàn 0 nghĩa là "không có metadata"
    (dùng cho metadata dropout và cho demo khi người dùng không nhập gì).
    Trả về (X [N, D] float32, tên cột, nhóm của từng cột [D] để dropout theo trường).
    """
    cols, names, groups = [], [], []

    def add(values, name, group):
        cols.append(np.asarray(values, dtype=np.float32))
        names.append(name)
        groups.append(group)

    age = pd.to_numeric(_col(df, "age"), errors="coerce")
    add(((age - AGE_MEAN) / AGE_STD).fillna(0.0), "age", 0)
    add(age.notna(), "age_known", 0)
    sex = _col(df, "sex").fillna("unknown").astype(str).str.lower()
    for s in SEXES:
        add(sex == s, f"sex_{s}", 1)
    site = _col(df, "site").fillna("unknown").astype(str).str.lower()
    for s in SITES:
        add(site == s, f"site_{s}", 2)
    mod = _col(df, "modality").fillna("unknown").astype(str).str.lower()
    for m in MODALITIES:
        add(mod == m, f"modality_{m}", 3)
    fitz = pd.to_numeric(_col(df, "fitzpatrick"), errors="coerce")
    for k in range(1, 7):
        add(fitz == k, f"fitzpatrick_{k}", 4)
    for s in SYMPTOMS:
        v = pd.to_numeric(_col(df, s), errors="coerce").fillna(-1)
        add(v == 1, f"{s}_yes", 5)
        add(v == 0, f"{s}_no", 5)
    return np.stack(cols, 1), names, np.asarray(groups, dtype=np.int64)


class CacheData:
    """Cache tạo bởi prepare_cache.py: images.u8 [N,S,S,3], masks.u8 [M,S,S], index.csv, cache_info.json."""

    def __init__(self, cache_dir):
        self.dir = Path(cache_dir)
        self.info = json.loads((self.dir / "cache_info.json").read_text())
        self.size = int(self.info["size"])
        self.df = pd.read_csv(self.dir / "index.csv", low_memory=False)
        self.n, self.n_masks = len(self.df), int(self.info["n_masks"])
        self.labels = self.df["label"].to_numpy(np.int64)
        self.modality = (self.df["modality"] == "clinical").to_numpy(np.int64)
        self.mask_idx = self.df["mask_idx"].to_numpy(np.int64)
        self.meta, self.meta_names, self.meta_groups = encode_metadata(self.df)
        self.mean = np.asarray(self.info["mean"], np.float32)
        self.std = np.asarray(self.info["std"], np.float32)
        self._images = self._masks = None

    def __getstate__(self):  # không pickle memmap (mỗi worker tự mở lại)
        d = self.__dict__.copy()
        d["_images"] = d["_masks"] = None
        return d

    @property
    def images(self) -> np.ndarray:
        if self._images is None:
            self._images = np.memmap(self.dir / "images.u8", np.uint8, "r", shape=(self.n, self.size, self.size, 3))
        return self._images

    @property
    def masks(self) -> np.ndarray:
        if self._masks is None:
            m = max(self.n_masks, 1)
            self._masks = np.memmap(self.dir / "masks.u8", np.uint8, "r", shape=(m, self.size, self.size))
        return self._masks

    def rows(self, split: str, fold: int | None = None, use_extra: bool = False) -> np.ndarray:
        """split='train' -> 4 fold còn lại (+ extra nếu use_extra); 'val' -> đúng fold; 'test' -> tập test."""
        df = self.df
        if split == "train":
            sel = (df["split"] == "train") & (df["fold"] != fold)
            if use_extra:
                sel |= df["split"].isin(["extra", "extra_e13"])
        elif split == "val":
            sel = (df["split"] == "train") & (df["fold"] == fold)
        elif split == "test":
            sel = df["split"] == "test"
        else:
            raise ValueError(split)
        return np.flatnonzero(sel.to_numpy())


class BatchDataset(Dataset):
    """Mỗi lần __getitem__ nhận cả list chỉ số của 1 batch, đọc memmap theo thứ tự tăng dần."""

    def __init__(self, data: CacheData, rows: np.ndarray, with_masks: bool = False):
        self.data, self.rows, self.with_masks = data, np.asarray(rows, np.int64), with_masks

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idxs):
        d = self.data
        rows = np.sort(self.rows[np.asarray(idxs, dtype=np.int64)])
        out = {
            "image": torch.from_numpy(np.ascontiguousarray(d.images[rows])),
            "label": torch.from_numpy(d.labels[rows]),
            "meta": torch.from_numpy(d.meta[rows]),
            "modality": torch.from_numpy(d.modality[rows]),
            "row": torch.from_numpy(rows),
        }
        if self.with_masks:
            mi = d.mask_idx[rows]
            has = mi >= 0
            m = np.zeros((len(rows), d.size, d.size), np.uint8)
            if has.any():
                m[has] = d.masks[mi[has]]
            out["mask"] = torch.from_numpy(m)
            out["has_mask"] = torch.from_numpy(has)
        return out


def make_loader(ds: BatchDataset, batch_size: int, shuffle: bool, weights=None, drop_last=False,
                num_workers=4, seed=0) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    if weights is not None:
        sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(ds), True, generator=g)
    elif shuffle:
        sampler = RandomSampler(ds, generator=g)
    else:
        sampler = SequentialSampler(ds)
    return DataLoader(ds, sampler=BatchSampler(sampler, batch_size, drop_last), batch_size=None,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                      persistent_workers=num_workers > 0, prefetch_factor=4 if num_workers > 0 else None)
