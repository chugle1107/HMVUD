"""Unified Adapter Registry for all 4 team models (8-class skin lesion classification).

Each adapter encapsulates its own architecture code, checkpoint format, input resolution,
preprocessing (Shades of Gray + normalization), metadata encoder, and auxiliary lesion
segmentation mask extraction, while returning a standardized prediction payload.

Models included:
1. clin_mobilevit : Clin-MobileViT-S (MobileViT-S + QK-Norm + [CLIN] Prompt Token, 192px)
2. dermnet        : DermNet (ResNet-18 + Multi-scale + AttnPool + SegHead, 448px)
3. lgeffnet       : LG-EffNet E (EfficientNet-B2 + Mid SegHead, 448px)
4. hmv_densenet   : HMV-DenseNet-121 (DenseNet-121 + ColorStem + StatGate + LesionPool, 192px)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

DEMO_DIR = Path(__file__).resolve().parent
VENDOR_CLIN_MOBILEVIT = DEMO_DIR / "vendor" / "clin_mobilevit"
VENDOR_DERMNET_SRC = DEMO_DIR / "vendor" / "dermnet_lgeffnet" / "src"
VENDOR_DENSENET = DEMO_DIR / "vendor" / "densenet"

for p in (str(VENDOR_CLIN_MOBILEVIT), str(VENDOR_DERMNET_SRC), str(VENDOR_DENSENET)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dataset import (
    CLASSES,
    encode_metadata_row,
    gpu_eval_normalize,
    shades_of_gray_gpu,
)
from model import build_model as build_clin_mobilevit

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "clin_mobilevit": {
        "id": "clin_mobilevit",
        "name": "Clin-MobileViT-S",
        "short_name": "Clin-MobileViT-S",
        "backbone": "Hybrid CNN–ViT (MobileViT-S + [CLIN] Token)",
        "img_size": 192,
        "ckpt_path": DEMO_DIR / "checkpoints" / "clin_mobilevit_s_ablation2_s42_fold0.pth",
        "val_bacc_ref": "67.57%",
        "test_bacc_ref": "Chưa mở",
        "color": "#0284c7",
    },
    "dermnet": {
        "id": "dermnet",
        "name": "DermNet (ResNet-18)",
        "short_name": "DermNet",
        "backbone": "Residual CNN (ResNet-18 + Multi-scale + AttnPool)",
        "img_size": 448,
        "ckpt_path": DEMO_DIR / "checkpoints" / "dermnet_e16_s42_448.pt",
        "val_bacc_ref": "71.20%",
        "test_bacc_ref": "70.10%",
        "color": "#7c3aed",
    },
    "lgeffnet": {
        "id": "lgeffnet",
        "name": "LG-EffNet E (EfficientNet-B2)",
        "short_name": "LG-EffNet E",
        "backbone": "EfficientNet-B2 + Mid SegHead",
        "img_size": 448,
        "ckpt_path": DEMO_DIR / "checkpoints" / "lgeffnet_e_s42_448.pt",
        "val_bacc_ref": "70.00%",
        "test_bacc_ref": "71.00%",
        "color": "#059669",
    },
    "hmv_densenet": {
        "id": "hmv_densenet",
        "name": "HMV-DenseNet-121",
        "short_name": "HMV-DenseNet-121",
        "backbone": "DenseNet-121 + ColorStem + StatGate + LesionPool",
        "img_size": 192,
        "ckpt_path": DEMO_DIR / "checkpoints" / "hmv_densenet_cv2f4_s42_192.pt",
        "val_bacc_ref": "Val CV2-F4",
        "test_bacc_ref": "Xem báo cáo",
        "color": "#d97706",
    },
}

MODEL_ORDER: List[str] = ["clin_mobilevit", "dermnet", "lgeffnet", "hmv_densenet"]


def _normalize_meta_for_df(meta_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Convert raw form strings into clean values compatible with all 3 metadata encoders."""
    age_raw = str(meta_dict.get("age", "")).strip()
    fitz_raw = str(meta_dict.get("fitzpatrick", "")).strip()
    clean: Dict[str, Any] = {
        "modality": str(meta_dict.get("modality", "dermoscopy")).strip().lower() or "dermoscopy",
        "age": float(age_raw) if age_raw != "" else np.nan,
        "sex": str(meta_dict.get("sex", "unknown")).strip().lower() or "unknown",
        "site": str(meta_dict.get("site", "unknown")).strip().lower() or "unknown",
        "fitzpatrick": float(fitz_raw) if fitz_raw != "" else np.nan,
    }
    for s in ("itch", "grew", "hurt", "changed", "bleed", "elevation"):
        v = str(meta_dict.get(s, "-1")).strip()
        try:
            clean[s] = int(float(v))
        except ValueError:
            clean[s] = -1
    return clean


def _dihedral_views(x: torch.Tensor) -> List[torch.Tensor]:
    views = []
    for k in range(4):
        xr = torch.rot90(x, k=k, dims=(2, 3))
        views.append(xr)
        views.append(torch.flip(xr, dims=(3,)))
    return views


class BaseAdapter:
    model_id: str

    def __init__(self, model_id: str):
        self.model_id = model_id
        self.spec = MODEL_SPECS[model_id]
        self.params_m: float = 0.0
        self.epoch: int = -1
        self.extra_note: str = ""

    def predict(
        self,
        pil_img: Image.Image,
        meta_dict: Dict[str, Any],
        use_tta: bool = False,
        mask_size: int = 192,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], float]:
        """Return (probs_8 [float32], mask_prob [H, W] or None, elapsed_ms)."""
        raise NotImplementedError


class ClinMobileViTAdapter(BaseAdapter):
    def __init__(self):
        super().__init__("clin_mobilevit")
        ckpt = torch.load(self.spec["ckpt_path"], map_location=DEVICE, weights_only=False)
        self.model = build_clin_mobilevit(variant="ablation_2", num_classes=len(CLASSES))
        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.model.to(DEVICE).eval()
        self.params_m = round(sum(p.numel() for p in self.model.parameters()) / 1e6, 2)
        self.epoch = int(ckpt.get("epoch", 48))

    @torch.no_grad()
    def predict(self, pil_img, meta_dict, use_tta=False, mask_size=192):
        sz = self.spec["img_size"]
        img_rgb = pil_img.convert("RGB").resize((sz, sz), Image.BILINEAR)
        arr_u8 = np.array(img_rgb, dtype=np.uint8, copy=True)
        x_u8 = torch.from_numpy(arr_u8).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

        tab_np = encode_metadata_row(pd.Series(meta_dict))
        tab = torch.from_numpy(tab_np).unsqueeze(0).to(DEVICE)

        t0 = time.perf_counter()
        x_norm = gpu_eval_normalize(x_u8, use_shades_of_gray=True)
        if not use_tta:
            out = self.model(x_norm, tab, return_aux_mask=True, mask_out_size=(mask_size, mask_size))
            probs = F.softmax(out["logits"], dim=1)[0]
            mask = torch.sigmoid(out["mask_logits"])[0, 0]
        else:
            probs_sum = torch.zeros(len(CLASSES), device=DEVICE)
            mask = None
            for i, xv in enumerate(_dihedral_views(x_norm)):
                out = self.model(xv, tab, return_aux_mask=(i == 0), mask_out_size=(mask_size, mask_size))
                probs_sum += F.softmax(out["logits"], dim=1)[0]
                if i == 0:
                    mask = torch.sigmoid(out["mask_logits"])[0, 0]
            probs = probs_sum / 8.0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return probs.cpu().numpy(), mask.cpu().numpy(), elapsed_ms


class DermNetFamilyAdapter(BaseAdapter):
    """Shared adapter for DermNet (ResNet-18) and LG-EffNet E (EfficientNet-B2)."""

    def __init__(self, model_id: str):
        super().__init__(model_id)
        from dermnet.constants import IMG_MEAN, IMG_STD
        from dermnet.data.meta import encode_metadata as dn_encode_meta
        from dermnet.models import build_model as dn_build_model

        self._encode_meta = dn_encode_meta
        self._mean = torch.tensor(IMG_MEAN, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
        self._std = torch.tensor(IMG_STD, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)

        ckpt = torch.load(self.spec["ckpt_path"], map_location=DEVICE, weights_only=False)
        self.model = dn_build_model(ckpt["cfg"]["model"], num_classes=len(CLASSES))
        self.model.load_state_dict(ckpt["model"], strict=True)
        self.model.to(DEVICE).eval()
        self.params_m = round(sum(p.numel() for p in self.model.parameters()) / 1e6, 2)
        self.epoch = int(ckpt.get("epoch", -1))

    @torch.no_grad()
    def predict(self, pil_img, meta_dict, use_tta=False, mask_size=192):
        sz = self.spec["img_size"]
        img_rgb = pil_img.convert("RGB").resize((sz, sz), Image.BILINEAR)
        arr_u8 = np.array(img_rgb, dtype=np.uint8, copy=True)
        x_01 = torch.from_numpy(arr_u8).permute(2, 0, 1).unsqueeze(0).to(DEVICE, dtype=torch.float32).div_(255.0)

        clean_meta = _normalize_meta_for_df(meta_dict)
        meta_np = self._encode_meta(pd.DataFrame([clean_meta]))
        meta_t = torch.from_numpy(meta_np).to(DEVICE)

        t0 = time.perf_counter()
        x_sog = shades_of_gray_gpu(x_01, p=6)
        x_norm = (x_sog - self._mean) / self._std

        if not use_tta:
            out = self.model(x_norm, meta_t)
            probs = F.softmax(out["logits"].float(), dim=1)[0]
            seg = out.get("seg_logits")
        else:
            probs_sum = torch.zeros(len(CLASSES), device=DEVICE)
            seg = None
            for i, xv in enumerate(_dihedral_views(x_norm)):
                out = self.model(xv, meta_t)
                probs_sum += F.softmax(out["logits"].float(), dim=1)[0]
                if i == 0:
                    seg = out.get("seg_logits")
            probs = probs_sum / 8.0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        mask_np: Optional[np.ndarray] = None
        if seg is not None:
            m = F.interpolate(torch.sigmoid(seg.float()), size=(mask_size, mask_size), mode="bilinear", align_corners=False)
            mask_np = m[0, 0].cpu().numpy()
        return probs.cpu().numpy(), mask_np, elapsed_ms


class HMVDenseNetAdapter(BaseAdapter):
    """Adapter for HMV-DenseNet-121 using the teammate's exact hmvud package."""

    def __init__(self):
        super().__init__("hmv_densenet")
        from hmvud.augment import dihedral, normalize, resize
        from hmvud.data import encode_metadata as hmv_encode_meta
        from hmvud.models import load_checkpoint_model
        from hmvud.preprocess import shades_of_gray as hmv_sog, square_crop

        self._dihedral = dihedral
        self._normalize = normalize
        self._resize = resize
        self._encode_meta = hmv_encode_meta
        self._sog = hmv_sog
        self._square_crop = square_crop

        ckpt = torch.load(self.spec["ckpt_path"], map_location=DEVICE, weights_only=False)
        self.meta_names = ckpt["meta_names"]
        self.eval_size = int(ckpt.get("eval_size", 192))
        self.mean = torch.tensor(ckpt["mean"], device=DEVICE)
        self.std = torch.tensor(ckpt["std"], device=DEVICE)
        self.model = load_checkpoint_model(ckpt, len(self.meta_names)).to(DEVICE).eval()
        self.params_m = round(sum(p.numel() for p in self.model.parameters()) / 1e6, 2)
        self.epoch = int(ckpt.get("epoch", -1))

        val_bacc = ckpt.get("metrics", {}).get("bacc")
        if isinstance(val_bacc, (int, float)):
            self.spec["val_bacc_ref"] = f"{val_bacc * 100:.2f}%"

    @torch.no_grad()
    def predict(self, pil_img, meta_dict, use_tta=False, mask_size=192):
        clean_meta = _normalize_meta_for_df(meta_dict)
        X_meta, names, _ = self._encode_meta(pd.DataFrame([clean_meta]))
        if names != self.meta_names:
            # Align by column name just in case
            aligned = np.zeros((1, len(self.meta_names)), dtype=np.float32)
            idx_map = {n: i for i, n in enumerate(names)}
            for j, n in enumerate(self.meta_names):
                if n in idx_map:
                    aligned[0, j] = X_meta[0, idx_map[n]]
            X_meta = aligned
        mv = torch.from_numpy(X_meta).to(DEVICE)

        t0 = time.perf_counter()
        arr = self._sog(self._square_crop(pil_img.convert("RGB"), 256), 6)
        x0 = torch.from_numpy(np.array(arr, dtype=np.uint8, copy=True)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(DEVICE)
        x = self._normalize(self._resize(x0, self.eval_size), self.mean, self.std)

        if not use_tta:
            out = self.model(x, mv, return_seg=True)
            probs = F.softmax(out["logits"].float(), dim=1)[0]
            seg = out.get("seg")
            if seg is None:
                seg = out.get("seg_logits")
        else:
            probs_sum = torch.zeros(len(CLASSES), device=DEVICE)
            seg = None
            for k in range(8):
                xv = self._dihedral(x, k)
                out = self.model(xv, mv, return_seg=(k == 0))
                probs_sum += F.softmax(out["logits"].float(), dim=1)[0]
                if k == 0:
                    seg = out.get("seg")
                    if seg is None:
                        seg = out.get("seg_logits")
            probs = probs_sum / 8.0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        mask_np: Optional[np.ndarray] = None
        if seg is not None:
            m = F.interpolate(torch.sigmoid(seg.float()), size=(mask_size, mask_size), mode="bilinear", align_corners=False)
            mask_np = m[0, 0].cpu().numpy()
        return probs.cpu().numpy(), mask_np, elapsed_ms


_ADAPTER_CACHE: Dict[str, BaseAdapter] = {}


def get_adapter(model_id: str) -> BaseAdapter:
    if model_id not in MODEL_SPECS:
        raise ValueError(f"Unknown model_id: {model_id}")
    if model_id in _ADAPTER_CACHE:
        return _ADAPTER_CACHE[model_id]

    if model_id == "clin_mobilevit":
        adapter: BaseAdapter = ClinMobileViTAdapter()
    elif model_id in ("dermnet", "lgeffnet"):
        adapter = DermNetFamilyAdapter(model_id)
    elif model_id == "hmv_densenet":
        adapter = HMVDenseNetAdapter()
    else:
        raise ValueError(f"Unsupported model_id: {model_id}")

    _ADAPTER_CACHE[model_id] = adapter
    return adapter
