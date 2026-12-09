"""High-throughput Dataset & GPU Batch Augmentation Pipeline for DermNet (MobileViT-S / Clin-MobileViT-S).

Aligned 100% with the team's experimental protocol in README.md & README_dermnet_dataset.md:
- Training data: split 'train' (4 folds) + 'extra' (3,982) + 'extra_e13' (15,178)
- Validation / Test: strictly original ISIC 2019 + PAD-UFES-20 splits
- Progressive image resolution: 160x160 (first 50% epochs) -> 192x192 (second 50% epochs)
- Augmentations: random crop, 0-360 deg continuous rotation, H/V flips, brightness/contrast/saturation jitter,
  Shades of Gray (p=6), random dark microscope vignette, MixUp / CutMix, and random metadata masking.
"""
from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

if Path("/tmp").exists():
    os.environ.setdefault("TMPDIR", "/tmp")
    tempfile.tempdir = "/tmp"

CLASSES = ["MEL", "BCC", "SCC", "AK", "NV", "BKL", "DF", "VASC"]
NORM_MEAN = (0.6961, 0.5488, 0.5400)
NORM_STD = (0.1884, 0.1789, 0.1932)

SEX_CATEGORIES = ["male", "female", "unknown"]
SITE_CATEGORIES = [
    "anterior torso",
    "posterior torso",
    "lateral torso",
    "head/neck",
    "upper extremity",
    "lower extremity",
    "palms/soles",
    "oral/genital",
    "unknown",
]
SYMPTOM_COLS = ["itch", "grew", "hurt", "changed", "bleed", "elevation"]

# 2 (modality) + 2 (age, age_missing) + 3 (sex) + 9 (site) + 7 (fitzpatrick) + 18 (6 symptoms * 3 states) = 41 dims
TABULAR_DIM = 2 + 2 + len(SEX_CATEGORIES) + len(SITE_CATEGORIES) + 7 + len(SYMPTOM_COLS) * 3


def encode_metadata_row(row: pd.Series) -> np.ndarray:
    """Encode a metadata.csv row into a 41-dim float32 clinical vector."""
    feats: List[float] = []

    mod = str(row.get("modality", "dermoscopy")).strip().lower()
    feats.append(1.0 if mod == "dermoscopy" else 0.0)
    feats.append(1.0 if mod == "clinical" else 0.0)

    age_val = row.get("age", np.nan)
    if pd.isna(age_val) or str(age_val).strip() == "" or float(age_val) < 0:
        feats.extend([0.5, 1.0])
    else:
        feats.extend([min(max(float(age_val) / 90.0, 0.0), 1.0), 0.0])

    sex_val = str(row.get("sex", "unknown")).strip().lower()
    if sex_val not in SEX_CATEGORIES:
        sex_val = "unknown"
    for c in SEX_CATEGORIES:
        feats.append(1.0 if sex_val == c else 0.0)

    site_val = str(row.get("site", "unknown")).strip().lower()
    if site_val not in SITE_CATEGORIES:
        site_val = "unknown"
    for c in SITE_CATEGORIES:
        feats.append(1.0 if site_val == c else 0.0)

    fitz_val = row.get("fitzpatrick", np.nan)
    fitz_idx = 6
    if not pd.isna(fitz_val) and str(fitz_val).strip() != "":
        try:
            v = int(float(fitz_val))
            if 1 <= v <= 6:
                fitz_idx = v - 1
        except ValueError:
            pass
    for i in range(7):
        feats.append(1.0 if i == fitz_idx else 0.0)

    for col in SYMPTOM_COLS:
        val = row.get(col, -1)
        state = -1
        if not pd.isna(val) and str(val).strip() != "":
            try:
                v = int(float(val))
                if v in (-1, 0, 1):
                    state = v
            except ValueError:
                pass
        feats.append(1.0 if state == -1 else 0.0)
        feats.append(1.0 if state == 0 else 0.0)
        feats.append(1.0 if state == 1 else 0.0)

    return np.asarray(feats, dtype=np.float32)


def get_fold_dataframes(
    metadata_csv: str | Path,
    val_fold: int = 0,
    use_extra: bool = True,
    use_extra_e13: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load metadata.csv and return (train_df, val_df, test_df) following team conventions."""
    df = pd.read_csv(metadata_csv)
    val_df = df[(df["split"] == "train") & (df["fold"] == val_fold)].reset_index(drop=True)

    extra_splits: List[str] = []
    if use_extra:
        extra_splits.append("extra")
    if use_extra_e13:
        extra_splits.append("extra_e13")

    train_mask = ((df["split"] == "train") & (df["fold"] != val_fold)) | (df["split"].isin(extra_splits))
    train_df = df[train_mask].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    return train_df, val_df, test_df


def shades_of_gray_gpu(imgs_01: torch.Tensor, p: int = 6, eps: float = 1e-6) -> torch.Tensor:
    """Fast GPU Shades of Gray (Minkowski norm p=6) on batch [B, 3, H, W] in [0, 1]."""
    if p == 6:
        x2 = imgs_01 * imgs_01
        norm_p = x2 * x2 * x2
    else:
        norm_p = torch.pow(imgs_01.clamp(min=eps), float(p))
    illum = torch.pow(norm_p.mean(dim=(2, 3), keepdim=True).clamp(min=eps), 1.0 / float(p))
    illum = illum / (torch.linalg.vector_norm(illum, dim=1, keepdim=True) + eps) * math.sqrt(3.0)
    return (imgs_01 / (illum + eps)).clamp(0.0, 1.0)


def gpu_train_augment_and_normalize(
    imgs_u8: torch.Tensor,
    use_shades_of_gray: bool = True,
    vignette_prob: float = 0.25,
) -> torch.Tensor:
    """Run Shades of Gray, color/contrast/saturation jitter, random dark vignette, and RGB norm on GPU."""
    imgs = imgs_u8.to(torch.float32).div_(255.0)
    b, _, h, w = imgs.shape
    device = imgs.device

    if use_shades_of_gray:
        imgs = shades_of_gray_gpu(imgs, p=6)

    # Vectorized brightness, contrast, and saturation jitter (applied to ~70% of samples)
    apply_color = (torch.rand((b, 1, 1, 1), device=device) < 0.7).float()
    gain = 1.0 + (torch.rand((b, 3, 1, 1), device=device) * 0.28 - 0.14) * apply_color
    bias = (torch.rand((b, 1, 1, 1), device=device) * 0.12 - 0.06) * apply_color
    imgs = (imgs * gain + bias).clamp_(0.0, 1.0)

    # Saturation jitter
    gray = imgs.mean(dim=1, keepdim=True)
    sat = 1.0 + (torch.rand((b, 1, 1, 1), device=device) * 0.30 - 0.15) * apply_color
    imgs = (gray + (imgs - gray) * sat).clamp_(0.0, 1.0)

    # Vectorized random dark circular microscope vignette (prevents black-border shortcut learning)
    if vignette_prob > 0:
        do_vig = torch.rand(b, device=device) < vignette_prob
        if do_vig.any():
            n_v = int(do_vig.sum().item())
            yy = torch.linspace(-1.0, 1.0, h, device=device).view(1, 1, h, 1)
            xx = torch.linspace(-1.0, 1.0, w, device=device).view(1, 1, 1, w)
            cy = (torch.rand((n_v, 1, 1, 1), device=device) - 0.5) * 0.16
            cx = (torch.rand((n_v, 1, 1, 1), device=device) - 0.5) * 0.16
            ry = torch.empty((n_v, 1, 1, 1), device=device).uniform_(0.82, 1.08)
            rx = torch.empty((n_v, 1, 1, 1), device=device).uniform_(0.82, 1.08)
            feather = torch.empty((n_v, 1, 1, 1), device=device).uniform_(0.06, 0.20)
            dist = torch.sqrt(((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2)
            vig_mask = ((1.05 - dist) / feather).clamp_(0.0, 1.0)
            imgs[do_vig] = imgs[do_vig] * vig_mask

    mean = torch.tensor(NORM_MEAN, dtype=imgs.dtype, device=device).view(1, 3, 1, 1)
    std = torch.tensor(NORM_STD, dtype=imgs.dtype, device=device).view(1, 3, 1, 1)
    return (imgs - mean) / std


def gpu_eval_normalize(imgs_u8: torch.Tensor, use_shades_of_gray: bool = True) -> torch.Tensor:
    """Apply Shades of Gray (p=6) and standard RGB normalization on GPU during validation/test."""
    imgs = imgs_u8.to(torch.float32).div_(255.0)
    if use_shades_of_gray:
        imgs = shades_of_gray_gpu(imgs, p=6)
    mean = torch.tensor(NORM_MEAN, dtype=imgs.dtype, device=imgs.device).view(1, 3, 1, 1)
    std = torch.tensor(NORM_STD, dtype=imgs.dtype, device=imgs.device).view(1, 3, 1, 1)
    return (imgs - mean) / std


def apply_mixup_cutmix(
    images: torch.Tensor,
    tabular: torch.Tensor,
    targets_onehot: torch.Tensor,
    masks: torch.Tensor,
    has_mask: torch.Tensor,
    prob: float = 0.5,
    mixup_alpha: float = 0.4,
    cutmix_alpha: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply batch-level MixUp or CutMix with probability `prob`."""
    if prob <= 0.0 or torch.rand(1).item() > prob:
        return images, tabular, targets_onehot, masks, has_mask

    b, _, h, w = images.shape
    perm = torch.randperm(b, device=images.device)
    use_cutmix = torch.rand(1).item() < 0.5

    if use_cutmix:
        lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
        cut_rat = math.sqrt(1.0 - lam)
        cut_w = int(w * cut_rat)
        cut_h = int(h * cut_rat)
        cx = int(np.random.randint(w))
        cy = int(np.random.randint(h))
        x1 = max(0, cx - cut_w // 2)
        x2 = min(w, cx + cut_w // 2)
        y1 = max(0, cy - cut_h // 2)
        y2 = min(h, cy + cut_h // 2)

        images = images.clone()
        images[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]
        lam = 1.0 - float((x2 - x1) * (y2 - y1)) / float(h * w)

        # Interpolate auxiliary masks correspondingly if both samples have masks
        both_masks = has_mask & has_mask[perm]
        if both_masks.any():
            mh, mw = masks.shape[-2], masks.shape[-1]
            mx1, mx2 = int(round(x1 * mw / w)), int(round(x2 * mw / w))
            my1, my2 = int(round(y1 * mh / h)), int(round(y2 * mh / h))
            masks = masks.clone()
            masks[both_masks, :, my1:my2, mx1:mx2] = masks[perm][both_masks, :, my1:my2, mx1:mx2]
        has_mask = both_masks
    else:
        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
        images = lam * images + (1.0 - lam) * images[perm]
        both_masks = has_mask & has_mask[perm]
        if both_masks.any():
            masks = lam * masks + (1.0 - lam) * masks[perm]
        has_mask = both_masks

    tabular = lam * tabular + (1.0 - lam) * tabular[perm]
    targets_onehot = lam * targets_onehot + (1.0 - lam) * targets_onehot[perm]
    return images, tabular, targets_onehot, masks, has_mask


class DermNetDataset(Dataset):
    """Fast uint8 Dataset supporting dynamic resolution switching (160px -> 192px) and 0-360 deg rotation."""

    def __init__(
        self,
        df: pd.DataFrame,
        root_dir: str | Path,
        img_size: int = 160,
        is_train: bool = True,
        meta_drop_prob: float = 0.15,
    ):
        self.df = df.reset_index(drop=True)
        self.root_dir = Path(root_dir)
        self.img_dir = self.root_dir / "images"
        self.mask_dir = self.root_dir / "masks"
        self.img_size = img_size
        self.is_train = is_train
        self.meta_drop_prob = meta_drop_prob

        self.tabular_features = np.stack([encode_metadata_row(row) for _, row in self.df.iterrows()], axis=0)
        self.labels = self.df["label"].astype(np.int64).to_numpy()
        self.image_ids = self.df["image_id"].astype(str).to_numpy()
        self.modalities = (self.df["modality"].astype(str).str.lower() == "clinical").astype(np.int64).to_numpy()
        if "has_mask" in self.df.columns:
            self.has_masks = self.df["has_mask"].fillna(False).astype(bool).to_numpy()
        else:
            self.has_masks = np.zeros(len(self.df), dtype=bool)

    def set_img_size(self, new_size: int) -> None:
        self.img_size = new_size

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rng = np.random.default_rng() if self.is_train else np.random.default_rng(idx)
        img_id = self.image_ids[idx]
        img_path = self.img_dir / f"{img_id}.jpg"
        if not img_path.exists():
            img_path = self.img_dir / f"{img_id}.png"

        img = Image.open(img_path).convert("RGB")
        mask: Optional[Image.Image] = None
        has_mask = bool(self.has_masks[idx])
        if has_mask:
            mask_path = self.mask_dir / f"{img_id}.png"
            if mask_path.exists():
                mask = Image.open(mask_path).convert("L")
            else:
                has_mask = False

        target = self.img_size
        mask_size = max(8, target // 8)
        w, h = img.size

        # Resize shorter side first so rotation & random crop stay fast and sharp
        scale = rng.uniform(1.02, 1.22) if self.is_train else 1.05
        short_target = int(round(target * scale))
        short_side = min(w, h)
        if short_side != short_target:
            new_w = max(target, int(round(w * short_target / short_side)))
            new_h = max(target, int(round(h * short_target / short_side)))
            img = img.resize((new_w, new_h), Image.BILINEAR)
            if mask is not None:
                mask = mask.resize((new_w, new_h), Image.NEAREST)
            w, h = img.size

        if self.is_train:
            if rng.random() < 0.5:
                img = TF.hflip(img)
                if mask is not None:
                    mask = TF.hflip(mask)
            if rng.random() < 0.5:
                img = TF.vflip(img)
                if mask is not None:
                    mask = TF.vflip(mask)
            # Continuous 0-360 degree rotation
            angle = float(rng.uniform(0.0, 360.0))
            img = TF.rotate(img, angle, interpolation=TF.InterpolationMode.BILINEAR)
            if mask is not None:
                mask = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST)

            top = int(rng.integers(0, max(1, h - target + 1)))
            left = int(rng.integers(0, max(1, w - target + 1)))
        else:
            top = (h - target) // 2
            left = (w - target) // 2

        img = TF.crop(img, top, left, target, target)
        img_u8 = torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1)

        if has_mask and mask is not None:
            mask = TF.crop(mask, top, left, target, target).resize((mask_size, mask_size), Image.NEAREST)
            mask_np = (np.asarray(mask, dtype=np.float32) > 127.0).astype(np.float32)
            mask_tensor = torch.from_numpy(mask_np).unsqueeze(0)
        else:
            mask_tensor = torch.zeros((1, mask_size, mask_size), dtype=torch.float32)

        tab = self.tabular_features[idx].copy()
        if self.is_train and rng.random() < self.meta_drop_prob:
            tab[2:] = 0.0

        return {
            "image": img_u8,  # uint8 [3, H, W] -> 4x faster DataLoader IPC!
            "tabular": torch.from_numpy(tab),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
            "modality": torch.tensor(self.modalities[idx], dtype=torch.long),
            "mask": mask_tensor,
            "has_mask": torch.tensor(has_mask, dtype=torch.bool),
        }
