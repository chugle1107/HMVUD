"""Bộ adapter thống nhất cho 4 mô hình của nhóm (phân loại tổn thương da 8 lớp).

Mỗi adapter lo phần riêng của mô hình mình: kiến trúc, định dạng checkpoint, kích thước ảnh,
tiền xử lý (Shades of Gray + chuẩn hóa), mã hóa metadata, cách lấy mask phân vùng.
Phần chung (TTA, Grad-CAM, đo thời gian) nằm ở BaseAdapter.run().

Mô hình:
1. clin_mobilevit : Clin-MobileViT-S (MobileViT-S + QK-Norm + [CLIN] Prompt Token, 192px)
2. dermnet        : DermNet (ResNet-18 + Multi-scale + AttnPool + SegHead, 448px)
3. lgeffnet       : LG-EffNet E (EfficientNet-B2 + Mid SegHead, 448px)
4. hmv_densenet   : HMV-DenseNet-121 (DenseNet-121 + ColorStem + StatGate + LesionPool, 192px)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

try:  # albumentations.Resize (lúc test của DermNet/LG-EffNet) dùng cv2 INTER_LINEAR
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

DEMO_DIR = Path(__file__).resolve().parent
VENDOR_CLIN_MOBILEVIT = DEMO_DIR / "vendor" / "clin_mobilevit"
VENDOR_DERMNET_SRC = DEMO_DIR / "vendor" / "dermnet_lgeffnet" / "src"
VENDOR_DENSENET = DEMO_DIR / "vendor" / "densenet"

for p in (str(VENDOR_CLIN_MOBILEVIT), str(VENDOR_DERMNET_SRC), str(VENDOR_DENSENET)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dataset import CLASSES, encode_metadata_row, gpu_eval_normalize  # noqa: E402
from model import build_model as build_clin_mobilevit  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "clin_mobilevit": {
        "id": "clin_mobilevit",
        "name": "Clin-MobileViT-S",
        "short_name": "Clin-MobileViT-S",
        "backbone": "Hybrid CNN–ViT (MobileViT-S + [CLIN] Token)",
        "img_size": 192,
        "ckpt_path": DEMO_DIR / "checkpoints" / "clin_mobilevit_s_ablation2_s42_fold0.pth",
        "cam_layer": "conv_head",
        "val_bacc_ref": "67.57%",
        "test_bacc_ref": "66.10%",
        "color": "#0ea5e9",
    },
    "dermnet": {
        "id": "dermnet",
        "name": "DermNet (ResNet-18)",
        "short_name": "DermNet",
        "backbone": "ResNet-18 + Multi-scale + AttnPool + SegHead",
        "img_size": 448,
        "ckpt_path": DEMO_DIR / "checkpoints" / "dermnet_e16_s42_448.pt",
        "cam_layer": "final_norm",
        "val_bacc_ref": "71.20%",
        "test_bacc_ref": "70.10%",
        "color": "#a855f7",
    },
    "lgeffnet": {
        "id": "lgeffnet",
        "name": "LG-EffNet E (EfficientNet-B2)",
        "short_name": "LG-EffNet E",
        "backbone": "EfficientNet-B2 + Mid SegHead",
        "img_size": 448,
        "ckpt_path": DEMO_DIR / "checkpoints" / "lgeffnet_e_s42_448.pt",
        "cam_layer": "features.8",
        "val_bacc_ref": "70.00%",
        "test_bacc_ref": "70.96%",
        "color": "#10b981",
    },
    "hmv_densenet": {
        "id": "hmv_densenet",
        "name": "HMV-DenseNet-121",
        "short_name": "HMV-DenseNet",
        "backbone": "DenseNet-121 + ColorStem + StatGate + LesionPool",
        "img_size": 192,
        "ckpt_path": DEMO_DIR / "checkpoints" / "hmv_densenet_cv2f4_s42_192.pt",
        "cam_layer": "backbone",  # trả về list 4 mức, lấy mức cuối (stride 32)
        "val_bacc_ref": "—",
        "test_bacc_ref": "72.68%",
        "color": "#f59e0b",
    },
}

MODEL_ORDER: List[str] = ["clin_mobilevit", "dermnet", "lgeffnet", "hmv_densenet"]


def normalize_meta(meta_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Chuỗi từ form → giá trị sạch dùng chung cho cả 3 bộ mã hóa metadata."""
    def num(key):
        raw = str(meta_dict.get(key, "")).strip()
        try:
            return float(raw) if raw != "" else np.nan
        except ValueError:
            return np.nan

    clean: Dict[str, Any] = {
        "modality": str(meta_dict.get("modality", "dermoscopy")).strip().lower() or "dermoscopy",
        "age": num("age"),
        "sex": str(meta_dict.get("sex", "unknown")).strip().lower() or "unknown",
        "site": str(meta_dict.get("site", "unknown")).strip().lower() or "unknown",
        "fitzpatrick": num("fitzpatrick"),
    }
    for s in ("itch", "grew", "hurt", "changed", "bleed", "elevation"):
        try:
            clean[s] = int(float(str(meta_dict.get(s, "-1")).strip()))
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
    """Lớp con cài đặt prepare() và forward(); run() lo TTA, mask, Grad-CAM, thời gian."""

    def __init__(self, model_id: str):
        self.model_id = model_id
        self.spec = MODEL_SPECS[model_id]
        self.model: torch.nn.Module
        self.params_m: float = 0.0
        self.epoch: int = -1

    # --- phần riêng từng mô hình ---
    def prepare(self, pil_img: Image.Image, meta: Dict[str, Any]) -> Tuple[torch.Tensor, Any]:
        """→ (ảnh đã chuẩn hóa [1,3,S,S] trên DEVICE, metadata đã mã hóa)."""
        raise NotImplementedError

    def forward(self, x: torch.Tensor, meta_t: Any, want_mask: bool) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """→ (logits [1,8], mask_logits [1,1,h,w] hoặc None)."""
        raise NotImplementedError

    def _finish_init(self):
        self.model.to(DEVICE).eval()
        self.params_m = round(sum(p.numel() for p in self.model.parameters()) / 1e6, 2)

    # --- phần chung ---
    def run(self, pil_img: Image.Image, meta_dict: Dict[str, Any], use_tta: bool = False,
            want_cam: bool = True, out_size: int = 256) -> Dict[str, Any]:
        meta = normalize_meta(meta_dict)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        x, meta_t = self.prepare(pil_img, meta)
        with torch.no_grad():
            if not use_tta:
                logits, seg = self.forward(x, meta_t, want_mask=True)
                probs = F.softmax(logits.float(), dim=1)[0]
            else:
                probs = torch.zeros(len(CLASSES), device=DEVICE)
                seg = None
                for i, xv in enumerate(_dihedral_views(x)):
                    logits, s = self.forward(xv, meta_t, want_mask=(i == 0))
                    probs += F.softmax(logits.float(), dim=1)[0]
                    if i == 0:
                        seg = s
                probs = probs / 8.0
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        mask_np = None
        if seg is not None:
            m = F.interpolate(torch.sigmoid(seg.float()), size=(out_size, out_size), mode="bilinear", align_corners=False)
            mask_np = m[0, 0].cpu().numpy()

        probs_np = probs.cpu().numpy()
        cam_np = None
        if want_cam:
            try:
                cam_np = self.gradcam(x, meta_t, int(probs_np.argmax()), out_size)
            except Exception as exc:  # Grad-CAM chỉ để minh họa, lỗi thì bỏ qua
                print(f"[Grad-CAM] {self.model_id}: {exc}")
        return {"probs": probs_np, "mask": mask_np, "cam": cam_np, "ms": elapsed_ms}

    def gradcam(self, x: torch.Tensor, meta_t: Any, cls: int, out_size: int) -> np.ndarray:
        """Grad-CAM trên lớp `cam_layer`, cho lớp dự đoán top-1 (ảnh không TTA)."""
        layer = self.model.get_submodule(self.spec["cam_layer"])
        store: Dict[str, torch.Tensor] = {}

        def hook(_m, _i, out):
            a = out[-1] if isinstance(out, (list, tuple)) else out
            a.retain_grad()
            store["a"] = a

        h = layer.register_forward_hook(hook)
        try:
            with torch.enable_grad():
                xg = x.detach().clone().requires_grad_(True)  # buộc đồ thị có gradient
                logits, _ = self.forward(xg, meta_t, want_mask=False)
                self.model.zero_grad(set_to_none=True)
                logits[0, cls].backward()
        finally:
            h.remove()
        a, g = store["a"].detach(), store["a"].grad.detach()
        cam = F.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(out_size, out_size), mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        self.model.zero_grad(set_to_none=True)
        return cam.cpu().numpy()


class ClinMobileViTAdapter(BaseAdapter):
    def __init__(self):
        super().__init__("clin_mobilevit")
        ckpt = torch.load(self.spec["ckpt_path"], map_location=DEVICE, weights_only=False)
        self.model = build_clin_mobilevit(variant="ablation_2", num_classes=len(CLASSES))
        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.epoch = int(ckpt.get("epoch", 48))
        self._finish_init()

    def prepare(self, pil_img, meta):
        sz = self.spec["img_size"]
        arr = np.array(pil_img.convert("RGB").resize((sz, sz), Image.BILINEAR), dtype=np.uint8, copy=True)
        x_u8 = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
        tab = torch.from_numpy(encode_metadata_row(pd.Series(meta))).unsqueeze(0).to(DEVICE)
        return gpu_eval_normalize(x_u8, use_shades_of_gray=True), tab

    def forward(self, x, tab, want_mask):
        sz = self.spec["img_size"]
        out = self.model(x, tab, return_aux_mask=want_mask, mask_out_size=(sz, sz))
        return out["logits"], (out.get("mask_logits") if want_mask else None)


def _shades_of_gray_np(img: np.ndarray, p: int = 6) -> np.ndarray:
    """Bản sao y hệt dermnet.data.transforms.shades_of_gray (không cần albumentations)."""
    small = img[::4, ::4].reshape(-1, 3).astype(np.float32) / 255.0
    illum = np.power(np.mean(np.power(small, p), axis=0), 1.0 / p)
    illum = illum / (np.linalg.norm(illum) + 1e-6)
    gain = 1.0 / (illum * np.sqrt(3) + 1e-6)
    lut = np.clip(np.arange(256, dtype=np.float32)[:, None] * gain[None, :], 0, 255).astype(np.uint8)
    return np.stack([lut[img[..., c], c] for c in range(3)], axis=-1)


class DermNetFamilyAdapter(BaseAdapter):
    """DermNet (ResNet-18) và LG-EffNet E (EfficientNet-B2) — cùng pipeline với scripts/test_final.py:
    ảnh (cạnh ngắn ≤512 như data/processed512) → Shades of Gray trên ảnh đầy đủ → resize 448 → chuẩn hóa."""

    def __init__(self, model_id: str):
        super().__init__(model_id)
        from dermnet.constants import IMG_MEAN, IMG_STD
        from dermnet.data.meta import encode_metadata as dn_encode_meta
        from dermnet.models import build_model as dn_build_model

        self._encode_meta = dn_encode_meta
        self._mean = np.array(IMG_MEAN, dtype=np.float32) * 255.0
        self._std = np.array(IMG_STD, dtype=np.float32) * 255.0
        ckpt = torch.load(self.spec["ckpt_path"], map_location=DEVICE, weights_only=False)
        self.model = dn_build_model(ckpt["cfg"]["model"], num_classes=len(CLASSES))
        self.model.load_state_dict(ckpt["model"], strict=True)
        self.epoch = int(ckpt.get("epoch", -1))
        self._finish_init()

    def prepare(self, pil_img, meta):
        img = pil_img.convert("RGB")
        short = min(img.size)
        if short > 512:  # giống scripts/preprocess.py (PREP_SHORT_SIDE=512, LANCZOS)
            r = 512 / short
            img = img.resize((round(img.width * r), round(img.height * r)), Image.LANCZOS)
        arr = _shades_of_gray_np(np.asarray(img, dtype=np.uint8))
        sz = self.spec["img_size"]
        if cv2 is not None:
            arr = cv2.resize(arr, (sz, sz), interpolation=cv2.INTER_LINEAR)
        else:
            arr = np.asarray(Image.fromarray(arr).resize((sz, sz), Image.BILINEAR))
        arr = (arr.astype(np.float32) - self._mean) / self._std
        x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous().to(DEVICE)
        meta_t = torch.from_numpy(self._encode_meta(pd.DataFrame([meta]))).to(DEVICE)
        return x, meta_t

    def forward(self, x, meta_t, want_mask):
        out = self.model(x, meta_t)
        return out["logits"], (out.get("seg_logits") if want_mask else None)


class HMVDenseNetAdapter(BaseAdapter):
    """HMV-DenseNet-121, dùng nguyên package hmvud của bạn trong nhóm."""

    def __init__(self):
        super().__init__("hmv_densenet")
        from hmvud.augment import normalize, resize
        from hmvud.data import encode_metadata as hmv_encode_meta
        from hmvud.models import load_checkpoint_model
        from hmvud.preprocess import shades_of_gray as hmv_sog, square_crop

        self._normalize, self._resize = normalize, resize
        self._encode_meta, self._sog, self._square_crop = hmv_encode_meta, hmv_sog, square_crop

        ckpt = torch.load(self.spec["ckpt_path"], map_location=DEVICE, weights_only=False)
        self.meta_names = ckpt["meta_names"]
        self.eval_size = int(ckpt.get("eval_size", 192))
        self.mean = torch.tensor(ckpt["mean"], device=DEVICE)
        self.std = torch.tensor(ckpt["std"], device=DEVICE)
        self.model = load_checkpoint_model(ckpt, len(self.meta_names))
        self.epoch = int(ckpt.get("epoch", -1))
        val_bacc = ckpt.get("metrics", {}).get("bacc")
        if isinstance(val_bacc, (int, float)):
            self.spec["val_bacc_ref"] = f"{val_bacc * 100:.2f}%"
        self._finish_init()

    def prepare(self, pil_img, meta):
        X_meta, names, _ = self._encode_meta(pd.DataFrame([meta]))
        if names != self.meta_names:  # căn theo tên cột cho chắc
            aligned = np.zeros((1, len(self.meta_names)), dtype=np.float32)
            idx = {n: i for i, n in enumerate(names)}
            for j, n in enumerate(self.meta_names):
                if n in idx:
                    aligned[0, j] = X_meta[0, idx[n]]
            X_meta = aligned
        arr = self._sog(self._square_crop(pil_img.convert("RGB"), 256), 6)
        x0 = torch.from_numpy(np.array(arr, dtype=np.uint8, copy=True)).permute(2, 0, 1).float().div_(255.0)
        x = self._normalize(self._resize(x0.unsqueeze(0).to(DEVICE), self.eval_size), self.mean, self.std)
        return x, torch.from_numpy(X_meta).to(DEVICE)

    def forward(self, x, mv, want_mask):
        out = self.model(x, mv, return_seg=want_mask)
        seg = None
        if want_mask:
            seg = out.get("seg")
            if seg is None:
                seg = out.get("seg_logits")
        return out["logits"], seg


_ADAPTER_CACHE: Dict[str, BaseAdapter] = {}
_FACTORIES: Dict[str, Callable[[], BaseAdapter]] = {
    "clin_mobilevit": ClinMobileViTAdapter,
    "dermnet": lambda: DermNetFamilyAdapter("dermnet"),
    "lgeffnet": lambda: DermNetFamilyAdapter("lgeffnet"),
    "hmv_densenet": HMVDenseNetAdapter,
}


def get_adapter(model_id: str) -> BaseAdapter:
    if model_id not in _FACTORIES:
        raise ValueError(f"Unknown model_id: {model_id}")
    if model_id not in _ADAPTER_CACHE:
        _ADAPTER_CACHE[model_id] = _FACTORIES[model_id]()
    return _ADAPTER_CACHE[model_id]
