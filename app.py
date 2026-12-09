"""Unified 4-Model Web Demo for Skin Lesion Classification (8 Classes, From Scratch).

Supports all 4 team models side-by-side + Ensemble:
1. Clin-MobileViT-S (MobileViT-S + [CLIN] Prompt Token, 192px, 5.18M)
2. DermNet (ResNet-18 + Multi-scale + AttnPool, 448px, 11.36M)
3. LG-EffNet E (EfficientNet-B2 + Mid SegHead, 448px, 7.77M)
4. HMV-DenseNet-121 (DenseNet-121 + ColorStem + StatGate, 192px, 8.75M)
"""
from __future__ import annotations

import base64
import io
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image

DEMO_DIR = Path(__file__).resolve().parent
VENDOR_CLIN_MOBILEVIT = DEMO_DIR / "vendor" / "clin_mobilevit"
for p in (str(DEMO_DIR), str(VENDOR_CLIN_MOBILEVIT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from adapters import DEVICE, MODEL_ORDER, MODEL_SPECS, get_adapter
from dataset import (
    CLASSES,
    SEX_CATEGORIES,
    SITE_CATEGORIES,
    SYMPTOM_COLS,
    shades_of_gray_gpu,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

# Optional local dataset folder (for "Random Val Fold 0 sample" button)
_CANDIDATE_DATASETS = [
    DEMO_DIR / "dermnet_dataset_384_v1",
    DEMO_DIR.parent / "dermnet_dataset_384_v1",
]
DATASET_DIR = next((d for d in _CANDIDATE_DATASETS if (d / "metadata.csv").exists()), DEMO_DIR / "dermnet_dataset_384_v1")
IMAGES_DIR = DATASET_DIR / "images"
METADATA_CSV = DATASET_DIR / "metadata.csv"

CLASS_INFO: Dict[str, Dict[str, str]] = {
    "MEL": {
        "en": "Melanoma",
        "vi": "U hắc tố ác tính",
        "risk": "malignant",
        "risk_vi": "Ác tính — Nguy cơ cao",
        "desc": "Ung thư da ác tính nguy hiểm nhất, cần khám chuyên khoa da liễu sớm.",
    },
    "BCC": {
        "en": "Basal Cell Carcinoma",
        "vi": "Ung thư biểu mô tế bào đáy",
        "risk": "malignant",
        "risk_vi": "Ác tính",
        "desc": "Loại ung thư da phổ biến nhất, tiến triển chậm nhưng có thể xâm lấn tại chỗ.",
    },
    "SCC": {
        "en": "Squamous Cell Carcinoma",
        "vi": "Ung thư biểu mô tế bào vảy",
        "risk": "malignant",
        "risk_vi": "Ác tính",
        "desc": "Ung thư da tế bào vảy, có nguy cơ di căn nếu không điều trị kịp thời.",
    },
    "AK": {
        "en": "Actinic Keratosis",
        "vi": "Dày sừng quang hóa",
        "risk": "premalignant",
        "risk_vi": "Tiền ác tính",
        "desc": "Tổn thương tiền ung thư do tia UV, có thể tiến triển thành SCC.",
    },
    "NV": {
        "en": "Melanocytic Nevus",
        "vi": "Nốt ruồi sắc tố lành tính",
        "risk": "benign",
        "risk_vi": "Lành tính",
        "desc": "Nốt ruồi lành tính phổ biến, thường chỉ cần theo dõi định kỳ.",
    },
    "BKL": {
        "en": "Benign Keratosis-like Lesion",
        "vi": "Tổn thương dày sừng lành tính",
        "risk": "benign",
        "risk_vi": "Lành tính",
        "desc": "Bao gồm dày sừng tiết bã, đồi mồi lành tính, không phải ung thư.",
    },
    "DF": {
        "en": "Dermatofibroma",
        "vi": "U xơ da lành tính",
        "risk": "benign",
        "risk_vi": "Lành tính",
        "desc": "Nốt xơ nhỏ lành tính dưới da, thường gặp ở chi dưới.",
    },
    "VASC": {
        "en": "Vascular Lesion",
        "vi": "Tổn thương mạch máu lành tính",
        "risk": "benign",
        "risk_vi": "Lành tính",
        "desc": "U máu, giãn mao mạch hoặc xuất huyết lành tính trên da.",
    },
}

_VAL_DF: Optional[pd.DataFrame] = None


def get_val_df() -> Optional[pd.DataFrame]:
    """Load Validation Fold 0 ONLY (keeps Test split strictly sealed)."""
    global _VAL_DF
    if _VAL_DF is not None:
        return _VAL_DF
    if METADATA_CSV.exists():
        df = pd.read_csv(METADATA_CSV)
        _VAL_DF = df[(df["split"] == "train") & (df["fold"] == 0)].reset_index(drop=True)
    return _VAL_DF


def pil_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def make_mask_overlay(rgb_01: np.ndarray, mask_prob: np.ndarray) -> Image.Image:
    alpha = np.clip(mask_prob * 0.62, 0.0, 0.62)[..., None]
    heat = np.zeros_like(rgb_01)
    heat[..., 0] = 1.0
    heat[..., 1] = np.clip(1.0 - mask_prob * 0.75, 0.15, 0.85)
    heat[..., 2] = 0.1
    blended = rgb_01 * (1.0 - alpha) + heat * alpha

    binary = (mask_prob >= 0.5).astype(np.uint8)
    if binary.any():
        padded = np.pad(binary, 1, mode="constant")
        eroded = (
            padded[1:-1, 1:-1]
            & padded[:-2, 1:-1]
            & padded[2:, 1:-1]
            & padded[1:-1, :-2]
            & padded[1:-1, 2:]
        )
        edge = (binary - eroded) > 0
        blended[edge] = np.array([1.0, 0.95, 0.25])

    return Image.fromarray(np.clip(blended * 255.0, 0, 255).astype(np.uint8))


def format_probs(probs_np: np.ndarray) -> Dict[str, Any]:
    order = np.argsort(-probs_np)
    top_idx = int(order[0])
    top_code = CLASSES[top_idx]
    preds = []
    for idx in order:
        code = CLASSES[int(idx)]
        info = CLASS_INFO[code]
        preds.append(
            {
                "code": code,
                "en": info["en"],
                "vi": info["vi"],
                "risk": info["risk"],
                "risk_vi": info["risk_vi"],
                "prob": round(float(probs_np[int(idx)]) * 100.0, 2),
            }
        )
    return {
        "top_class": {
            "code": top_code,
            **CLASS_INFO[top_code],
            "prob": round(float(probs_np[top_idx]) * 100.0, 2),
        },
        "predictions": preds,
    }


def make_base_visuals(pil_img: Image.Image, size: int = 192) -> Dict[str, Any]:
    img_rgb = pil_img.convert("RGB").resize((size, size), Image.BILINEAR)
    arr_u8 = np.array(img_rgb, dtype=np.uint8, copy=True)
    x_01 = torch.from_numpy(arr_u8).permute(2, 0, 1).unsqueeze(0).to(DEVICE, dtype=torch.float32).div_(255.0)
    with torch.no_grad():
        sog_01 = shades_of_gray_gpu(x_01, p=6)
    sog_np = sog_01[0].permute(1, 2, 0).cpu().numpy()
    sog_pil = Image.fromarray(np.clip(sog_np * 255.0, 0, 255).astype(np.uint8))
    return {
        "rgb_01": arr_u8.astype(np.float32) / 255.0,
        "original": pil_to_data_url(img_rgb),
        "sog": pil_to_data_url(sog_pil),
    }


def load_request_image() -> Optional[Image.Image]:
    if "image" in request.files and request.files["image"].filename:
        return Image.open(request.files["image"].stream).convert("RGB")
    sample_id = request.form.get("sample_id", "").strip()
    if sample_id:
        safe_id = Path(sample_id).name
        for ext in (".jpg", ".png", ".jpeg"):
            p = IMAGES_DIR / f"{safe_id}{ext}"
            if p.exists():
                return Image.open(p).convert("RGB")
    return None


def parse_meta_from_form() -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "modality": request.form.get("modality", "dermoscopy"),
        "age": request.form.get("age", ""),
        "sex": request.form.get("sex", "unknown"),
        "site": request.form.get("site", "unknown"),
        "fitzpatrick": request.form.get("fitzpatrick", ""),
    }
    for s in SYMPTOM_COLS:
        meta[s] = request.form.get(s, "-1")
    return meta


@app.route("/")
def index():
    val_df = get_val_df()
    models_ui = [
        {
            "id": mid,
            "name": MODEL_SPECS[mid]["name"],
            "backbone": MODEL_SPECS[mid]["backbone"],
            "img_size": MODEL_SPECS[mid]["img_size"],
            "val_bacc_ref": MODEL_SPECS[mid]["val_bacc_ref"],
        }
        for mid in MODEL_ORDER
    ]
    return render_template(
        "index.html",
        classes=CLASSES,
        class_info=CLASS_INFO,
        sex_categories=SEX_CATEGORIES,
        site_categories=SITE_CATEGORIES,
        symptom_cols=SYMPTOM_COLS,
        models=models_ui,
        has_dataset=val_df is not None and len(val_df) > 0,
        device=str(DEVICE).upper(),
    )


@app.route("/api/random_sample")
def random_sample():
    val_df = get_val_df()
    if val_df is None or len(val_df) == 0:
        return jsonify({"error": "Không tìm thấy thư mục dermnet_dataset_384_v1 trên máy."}), 404

    cls_filter = request.args.get("class_name", "ALL").strip().upper()
    sub = val_df[val_df["label_name"] == cls_filter] if cls_filter in CLASSES else val_df
    if len(sub) == 0:
        sub = val_df

    row = sub.sample(n=1).iloc[0]
    img_id = str(row["image_id"])
    img_path = IMAGES_DIR / f"{img_id}.jpg"
    if not img_path.exists():
        img_path = IMAGES_DIR / f"{img_id}.png"
    if not img_path.exists():
        return jsonify({"error": f"Không tìm thấy file ảnh: {img_id}"}), 404

    img = Image.open(img_path).convert("RGB")
    img.thumbnail((384, 384))

    def clean_val(v, default=""):
        return default if pd.isna(v) else v

    age_val = clean_val(row.get("age", np.nan), "")
    fitz_val = clean_val(row.get("fitzpatrick", np.nan), "")
    meta = {
        "modality": str(clean_val(row.get("modality", "dermoscopy"), "dermoscopy")).lower(),
        "age": "" if age_val == "" else str(int(float(age_val))),
        "sex": str(clean_val(row.get("sex", "unknown"), "unknown")).lower(),
        "site": str(clean_val(row.get("site", "unknown"), "unknown")).lower(),
        "fitzpatrick": "" if fitz_val == "" else str(int(float(fitz_val))),
    }
    for s in SYMPTOM_COLS:
        meta[s] = str(int(float(clean_val(row.get(s, -1), -1))))

    gt_code = str(row["label_name"])
    return jsonify(
        {
            "sample_id": img_id,
            "source": str(row.get("source", "")),
            "ground_truth": {
                "code": gt_code,
                **CLASS_INFO.get(gt_code, {"en": gt_code, "vi": gt_code, "risk": "benign", "risk_vi": ""}),
            },
            "metadata": meta,
            "preview_url": pil_to_data_url(img),
        }
    )


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        pil_img = load_request_image()
    except Exception as exc:
        return jsonify({"error": f"Không đọc được file ảnh: {exc}"}), 400
    if pil_img is None:
        return jsonify({"error": "Vui lòng tải lên một ảnh hoặc chọn ảnh mẫu từ tập Validation."}), 400

    meta_dict = parse_meta_from_form()
    mode = request.form.get("mode", "compare_all").strip()
    model_id = request.form.get("model_id", "clin_mobilevit").strip()
    use_tta = request.form.get("use_tta", "false").lower() == "true"

    base_vis = make_base_visuals(pil_img, size=192)
    target_ids: List[str] = MODEL_ORDER if mode == "compare_all" else [model_id]

    results: List[Dict[str, Any]] = []
    all_probs: List[np.ndarray] = []

    try:
        for mid in target_ids:
            ad = get_adapter(mid)
            probs, mask_prob, ms = ad.predict(pil_img, meta_dict, use_tta=use_tta, mask_size=192)
            all_probs.append(probs)
            formatted = format_probs(probs)
            mask_url = (
                pil_to_data_url(make_mask_overlay(base_vis["rgb_01"], mask_prob))
                if mask_prob is not None
                else None
            )
            results.append(
                {
                    "model_id": mid,
                    "name": ad.spec["name"],
                    "short_name": ad.spec["short_name"],
                    "backbone": ad.spec["backbone"],
                    "img_size": ad.spec["img_size"],
                    "params_m": ad.params_m,
                    "epoch": ad.epoch,
                    "val_bacc_ref": ad.spec["val_bacc_ref"],
                    "color": ad.spec["color"],
                    "inference_ms": round(ms, 1),
                    "mask_overlay": mask_url,
                    **formatted,
                }
            )
    except Exception as exc:
        return jsonify({"error": f"Lỗi khi chạy mô hình: {exc}"}), 500

    payload: Dict[str, Any] = {
        "mode": mode,
        "device": str(DEVICE).upper(),
        "use_tta": use_tta,
        "visuals": {"original": base_vis["original"], "sog": base_vis["sog"]},
        "models": results,
    }

    if len(all_probs) > 1:
        ens_probs = np.mean(np.stack(all_probs, axis=0), axis=0)
        payload["ensemble"] = {
            **format_probs(ens_probs),
            "total_ms": round(sum(r["inference_ms"] for r in results), 1),
        }

    return jsonify(payload)


if __name__ == "__main__":
    print(f"[Team 4-Model Demo] Preloading Clin-MobileViT-S on {DEVICE} (others lazy-load on demand)...")
    get_adapter("clin_mobilevit")
    print("[Team 4-Model Demo] Ready! Open http://127.0.0.1:5000 in your browser.")
    app.run(host="127.0.0.1", port=5000, debug=False)
