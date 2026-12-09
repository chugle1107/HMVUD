"""Dataset đọc dữ liệu đã tiền xử lý (data/processed)."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from dermnet.constants import MODALITIES
from dermnet.data.meta import drop_metadata, encode_metadata

cv2.setNumThreads(0)  # tránh tranh chấp luồng với DataLoader workers


def find_data_root(hint: str | None = None, variant: str = "384") -> Path:
    """Tìm thư mục chứa metadata.csv: theo cấu hình, local data/processed[288], hoặc /kaggle/input.
    variant: "384" (cạnh ngắn 384, bản gốc) hoặc "288" (vuông 288×288, train nhanh)."""
    variant = str(variant)
    cands = []
    if hint and hint != "auto":
        cands.append(Path(hint))
    local = Path(__file__).resolve().parents[3] / "data"
    cands.append(local / ("processed" if variant == "384" else f"processed{variant}"))
    kaggle = Path("/kaggle/input")
    if kaggle.exists():
        found = [p.parent for p in kaggle.glob("**/metadata.csv") if (p.parent / "images").exists()]
        cands += sorted(found, key=lambda p: variant not in str(p))  # ưu tiên đúng variant
    for c in cands:
        if (c / "metadata.csv").exists():
            return c
    raise FileNotFoundError(f"Không tìm thấy metadata.csv trong: {cands}")


def load_split(root: Path, fold: int, extra=False):
    """Trả về (train_df, val_df, test_df) cho fold cho trước.
    extra=True: thêm ảnh bổ sung từ ISIC Archive (split="extra", scripts/preprocess_extra.py) vào TRAIN của mọi fold;
    val/test không đổi. Mặc định False → hành vi cũ."""
    df = pd.read_csv(root / "metadata.csv")
    in_train = (df.split == "train") & (df.fold != fold)
    if extra:  # True → ["extra"] (E12); hoặc danh sách tên split, vd ["extra", "extra_e13"]
        in_train |= df.split.isin(["extra"] if extra is True else list(extra))
    tr = df[in_train].reset_index(drop=True)
    va = df[(df.split == "train") & (df.fold == fold)].reset_index(drop=True)
    te = df[df.split == "test"].reset_index(drop=True)
    return tr, va, te


class SkinDataset(Dataset):
    def __init__(self, df: pd.DataFrame, root: Path, transform, meta_dropout: float = 0.0, soft=None,
                 pseudo_masks: str | None = None, pseudo_modality: str | None = None):
        """soft: mảng (N, số lớp) xác suất của mô hình thầy cho từng ảnh (distillation), hoặc None.
        pseudo_masks: tên thư mục trong root (vd "masks_pseudo", E20) — ảnh KHÔNG có mask thật mà có file ở đó
        thì dùng pseudo-mask cho loss phân vùng. Chỉ truyền cho tập TRAIN.
        pseudo_modality: chỉ dùng pseudo-mask cho ảnh thuộc modality này (vd "dermoscopy", E20 H) — mask thật chỉ có
        ở ảnh soi da nên pseudo-mask ảnh lâm sàng kém tin cậy."""
        self.df = df.reset_index(drop=True)
        self.soft = None if soft is None else np.asarray(soft, dtype=np.float32)
        self.root = Path(root)
        self.transform = transform
        self.meta_dropout = meta_dropout
        self.meta = encode_metadata(self.df)
        self.labels = self.df["label"].values.astype(np.int64)
        self.modality = self.df["modality"].map({m: i for i, m in enumerate(MODALITIES)}).values
        self.has_mask = self.df["has_mask"].values.astype(bool)
        self.ids = self.df["image_id"].values
        self.mask_dir = np.array(["masks"] * len(self.df), dtype=object)
        if pseudo_masks:
            have = {p.stem for p in (self.root / pseudo_masks).glob("*.png")}
            ps = ~self.has_mask & np.isin(self.ids, list(have))
            if pseudo_modality:
                ps &= self.df["modality"].values == pseudo_modality
            self.mask_dir[ps] = pseudo_masks
            self.has_mask = self.has_mask | ps
            print(f"[data] pseudo-mask: +{int(ps.sum())} ảnh ({pseudo_masks}) → có mask {int(self.has_mask.sum())}/{len(self.df)}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img = cv2.imread(str(self.root / "images" / f"{self.ids[i]}.jpg"), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(self.ids[i])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.has_mask[i]:
            mask = cv2.imread(str(self.root / self.mask_dir[i] / f"{self.ids[i]}.png"), cv2.IMREAD_GRAYSCALE)
        else:
            mask = np.zeros(img.shape[:2], dtype=np.uint8)
        out = self.transform(image=img, mask=mask)
        meta = self.meta[i]
        if self.meta_dropout > 0 and np.random.rand() < self.meta_dropout:
            meta = drop_metadata(meta)
        item = {
            "image": out["image"],
            "mask": (out["mask"] > 127).float().unsqueeze(0),
            "has_mask": torch.tensor(self.has_mask[i]),
            "label": torch.tensor(self.labels[i]),
            "meta": torch.from_numpy(meta),
            "modality": torch.tensor(self.modality[i]),
            "index": torch.tensor(i),
        }
        if self.soft is not None:
            item["soft"] = torch.from_numpy(self.soft[i])
        return item
