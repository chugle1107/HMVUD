"""Web demo 4 mô hình của nhóm — phân loại tổn thương da 8 lớp (train từ đầu).

    python app.py            → http://127.0.0.1:5000
    python app.py --lan      → mở cho máy khác cùng mạng (http://<IP máy>:5000)
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image, ImageOps

DEMO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO_DIR))

from adapters import DEVICE, MODEL_ORDER, MODEL_SPECS, get_adapter  # noqa: E402
from dataset import CLASSES, SITE_CATEGORIES, SYMPTOM_COLS  # noqa: E402

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

VIS_SIZE = 256
MALIGNANT = ["MEL", "BCC", "SCC"]
RESULTS_JSON = DEMO_DIR / "results" / "test_results.json"
CALIB_JSON = DEMO_DIR / "results" / "calibration_lookup.json"  # sinh bởi eval_calibration.py
CALIB_LUT = json.loads(CALIB_JSON.read_text(encoding="utf-8"))["lut"] if CALIB_JSON.exists() else {}


def reliability(model_id: str, top_prob: float):
    """Ở mức tự tin này, mô hình đúng bao nhiêu % trên tập test (cửa sổ ±5 điểm)."""
    rows = CALIB_LUT.get(model_id)
    if not rows:
        return None
    r = rows[int(round(min(max(top_prob, 0.0), 1.0) * 100))]
    return {"acc": r[0], "n": r[1]} if r else None


SAMPLES_DIR = DEMO_DIR / "samples"
SAMPLES: List[Dict[str, Any]] = json.loads((SAMPLES_DIR / "samples.json").read_text(encoding="utf-8")) \
    if (SAMPLES_DIR / "samples.json").exists() else []

# Bộ dữ liệu đầy đủ (tùy chọn) cho nút "ảnh ngẫu nhiên" — lấy từ TẬP TEST: ảnh duy nhất chưa mô hình nào được train
# (val fold 0 của DermNet/LG-EffNet/Clin lại nằm trong tập train của HMV-DenseNet → demo sẽ thiên vị)
_CANDIDATE_DATASETS = [
    DEMO_DIR / "dermnet_dataset_384_v1",
    DEMO_DIR.parent / "dermnet_dataset_384_v1",
    DEMO_DIR.parents[1] / "data" / "processed512",
]
DATASET_DIR = next((d for d in _CANDIDATE_DATASETS if (d / "metadata.csv").exists()), None)

CLASS_INFO: Dict[str, Dict[str, str]] = {
    "MEL": {"en": "Melanoma", "vi": "U hắc tố ác tính", "risk": "malignant", "risk_vi": "Ác tính",
            "desc": "Ung thư da nguy hiểm nhất, cần khám chuyên khoa da liễu sớm."},
    "BCC": {"en": "Basal Cell Carcinoma", "vi": "Ung thư biểu mô tế bào đáy", "risk": "malignant", "risk_vi": "Ác tính",
            "desc": "Ung thư da phổ biến nhất, tiến triển chậm nhưng có thể xâm lấn tại chỗ."},
    "SCC": {"en": "Squamous Cell Carcinoma", "vi": "Ung thư biểu mô tế bào vảy", "risk": "malignant", "risk_vi": "Ác tính",
            "desc": "Ung thư da tế bào vảy, có nguy cơ di căn nếu không điều trị kịp thời."},
    "AK": {"en": "Actinic Keratosis", "vi": "Dày sừng quang hóa", "risk": "premalignant", "risk_vi": "Tiền ác tính",
           "desc": "Tổn thương tiền ung thư do tia UV, có thể tiến triển thành SCC."},
    "NV": {"en": "Melanocytic Nevus", "vi": "Nốt ruồi lành tính", "risk": "benign", "risk_vi": "Lành tính",
           "desc": "Nốt ruồi lành tính phổ biến, thường chỉ cần theo dõi định kỳ."},
    "BKL": {"en": "Benign Keratosis", "vi": "Dày sừng lành tính", "risk": "benign", "risk_vi": "Lành tính",
            "desc": "Gồm dày sừng tiết bã, đồi mồi — không phải ung thư."},
    "DF": {"en": "Dermatofibroma", "vi": "U xơ da", "risk": "benign", "risk_vi": "Lành tính",
           "desc": "Nốt xơ nhỏ lành tính dưới da, thường gặp ở chi dưới."},
    "VASC": {"en": "Vascular Lesion", "vi": "Tổn thương mạch máu", "risk": "benign", "risk_vi": "Lành tính",
             "desc": "U máu, giãn mao mạch hoặc xuất huyết lành tính."},
}
SITE_VI = {
    "anterior torso": "Thân trước", "posterior torso": "Lưng", "lateral torso": "Hông/sườn",
    "head/neck": "Đầu / cổ", "upper extremity": "Tay", "lower extremity": "Chân",
    "palms/soles": "Lòng bàn tay / chân", "oral/genital": "Miệng / sinh dục",
}

# ---------------------------------------------------------------- ảnh & lớp phủ


def to_data_url(img: Image.Image, fmt: str = "JPEG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=90)
    mime = "jpeg" if fmt == "JPEG" else "png"
    return f"data:image/{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _jet(v: np.ndarray) -> np.ndarray:
    """Colormap kiểu jet (không cần matplotlib). v ∈ [0,1] → RGB ∈ [0,1]."""
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)


def cam_overlay(rgb: np.ndarray, cam: np.ndarray) -> Image.Image:
    alpha = (0.25 + 0.45 * cam)[..., None]
    out = rgb * (1 - alpha) + _jet(cam) * alpha
    return Image.fromarray(np.clip(out * 255, 0, 255).astype(np.uint8))


def mask_overlay(rgb: np.ndarray, mask: np.ndarray) -> Image.Image:
    tint = np.array([0.0, 0.85, 0.75])
    alpha = np.clip(mask * 0.45, 0, 0.45)[..., None]
    out = rgb * (1 - alpha) + tint * alpha
    binary = mask >= 0.5
    if binary.any():
        pad = np.pad(binary, 1)
        inner = pad[1:-1, 1:-1] & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
        edge = binary & ~inner
        edge = edge | np.roll(edge, 1, 0) | np.roll(edge, 1, 1)  # viền dày 2px cho dễ nhìn trên máy chiếu
        out[edge] = [1.0, 0.92, 0.2]
    return Image.fromarray(np.clip(out * 255, 0, 255).astype(np.uint8))


def format_probs(probs: np.ndarray) -> Dict[str, Any]:
    order = np.argsort(-probs)
    top = CLASSES[int(order[0])]
    return {
        "top_class": {"code": top, **CLASS_INFO[top], "prob": round(float(probs[order[0]]) * 100, 2)},
        "predictions": [{"code": CLASSES[int(i)], **CLASS_INFO[CLASSES[int(i)]], "prob": round(float(probs[int(i)]) * 100, 2)}
                        for i in order],
        "probs": {c: round(float(probs[i]) * 100, 2) for i, c in enumerate(CLASSES)},
    }


# ---------------------------------------------------------------- đọc request


def load_request_image() -> Optional[Image.Image]:
    if "image" in request.files and request.files["image"].filename:
        img = Image.open(request.files["image"].stream)
        return ImageOps.exif_transpose(img).convert("RGB")  # ảnh điện thoại hay bị xoay theo EXIF
    sample_id = Path(request.form.get("sample_id", "").strip()).name
    if sample_id:
        for d in [SAMPLES_DIR] + ([DATASET_DIR / "images"] if DATASET_DIR else []):
            for ext in (".jpg", ".png", ".jpeg"):
                p = d / f"{sample_id}{ext}"
                if p.exists():
                    return Image.open(p).convert("RGB")
    return None


def parse_meta() -> Dict[str, Any]:
    meta = {k: request.form.get(k, d) for k, d in
            [("modality", "dermoscopy"), ("age", ""), ("sex", "unknown"), ("site", "unknown"), ("fitzpatrick", "")]}
    for s in SYMPTOM_COLS:
        meta[s] = request.form.get(s, "-1")
    return meta


# ---------------------------------------------------------------- routes


@app.route("/")
def index():
    models_ui = [{k: MODEL_SPECS[m][k] for k in ("id", "name", "short_name", "backbone", "img_size",
                                                  "val_bacc_ref", "test_bacc_ref", "color")}
                 for m in MODEL_ORDER]
    for m in models_ui:
        ad = get_adapter(m["id"])
        m["params_m"] = ad.params_m
    return render_template(
        "index.html", classes=CLASSES, class_info=CLASS_INFO, site_categories=SITE_CATEGORIES, site_vi=SITE_VI,
        symptom_cols=SYMPTOM_COLS, models=models_ui, samples=SAMPLES, has_dataset=DATASET_DIR is not None,
        has_results=RESULTS_JSON.exists(),
        device="GPU (CUDA)" if DEVICE.type == "cuda" else "CPU",
    )


@app.route("/api/results")
def results():
    if not RESULTS_JSON.exists():
        return jsonify({"error": "Chưa có kết quả test (chạy eval_4models.py, eval_fair_calib.py, build_results.py)."}), 404
    data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    for m in data["models"]:
        m["color"] = MODEL_SPECS[m["id"]]["color"]
        m["params_m"] = get_adapter(m["id"]).params_m
    return jsonify(data)


@app.route("/samples/<path:fname>")
def sample_file(fname):
    return send_from_directory(SAMPLES_DIR, fname)


_VAL_DF: Optional[pd.DataFrame] = None


@app.route("/api/random_sample")
def random_sample():
    global _VAL_DF
    if DATASET_DIR is None:
        return jsonify({"error": "Không có bộ dữ liệu đầy đủ trên máy — dùng thư viện ảnh mẫu bên trên."}), 404
    if _VAL_DF is None:
        df = pd.read_csv(DATASET_DIR / "metadata.csv")
        _VAL_DF = df[df["split"] == "test"].reset_index(drop=True)
    cls = request.args.get("class_name", "ALL").strip().upper()
    sub = _VAL_DF[_VAL_DF["label_name"] == cls] if cls in CLASSES else _VAL_DF
    row = sub.sample(n=1).iloc[0]
    img_id = str(row["image_id"])
    img_path = next((DATASET_DIR / "images" / f"{img_id}{e}" for e in (".jpg", ".png")
                     if (DATASET_DIR / "images" / f"{img_id}{e}").exists()), None)
    if img_path is None:
        return jsonify({"error": f"Không tìm thấy file ảnh: {img_id}"}), 404
    img = Image.open(img_path).convert("RGB")
    img.thumbnail((512, 512))

    def val(k, d):
        v = row.get(k, d)
        return d if pd.isna(v) else v

    meta = {"modality": str(val("modality", "dermoscopy")).lower(),
            "age": "" if val("age", "") == "" else str(int(float(val("age", 0)))),
            "sex": str(val("sex", "unknown")).lower(), "site": str(val("site", "unknown")).lower(),
            "fitzpatrick": "" if val("fitzpatrick", "") == "" else str(int(float(val("fitzpatrick", 0))))}
    for s in SYMPTOM_COLS:
        meta[s] = str(int(float(val(s, -1))))
    return jsonify({"id": img_id, "label": str(row["label_name"]), "source": str(row.get("source", "")),
                    "meta": meta, "preview_url": to_data_url(img)})


_ALL_DF: Optional[pd.DataFrame] = None


@app.route("/api/lookup")
def lookup():
    """Tên file chứa mã ảnh (ISIC_xxx / PAT_xxx) → nhãn thật + metadata thật, nếu có bộ dữ liệu trên máy."""
    global _ALL_DF
    import re
    name = Path(request.args.get("name", "")).stem
    label = next((c for c in CLASSES if name.upper().startswith(c + "_")), None)
    out: Dict[str, Any] = {"label": label, "meta": None}
    m = re.search(r"(ISIC_\d+(?:_downsampled)?|PAT_\d+_\d+_\d+)", name)
    if m and DATASET_DIR is not None:
        if _ALL_DF is None:
            _ALL_DF = pd.read_csv(DATASET_DIR / "metadata.csv").drop_duplicates("image_id").set_index("image_id")
        if m.group(1) in _ALL_DF.index:
            row = _ALL_DF.loc[m.group(1)]

            def val(k, d):
                v = row.get(k, d)
                return d if pd.isna(v) else v

            meta = {"modality": str(val("modality", "dermoscopy")).lower(),
                    "age": "" if val("age", "") == "" else str(int(float(val("age", 0)))),
                    "sex": str(val("sex", "unknown")).lower(), "site": str(val("site", "unknown")).lower(),
                    "fitzpatrick": "" if val("fitzpatrick", "") == "" else str(int(float(val("fitzpatrick", 0))))}
            for s in SYMPTOM_COLS:
                meta[s] = str(int(float(val(s, -1))))
            out.update(meta=meta, label=label or str(row["label_name"]), split=str(row.get("split", "")))
    return jsonify(out)


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        pil_img = load_request_image()
    except Exception as exc:
        return jsonify({"error": f"Không đọc được file ảnh: {exc}"}), 400
    if pil_img is None:
        return jsonify({"error": "Hãy tải một ảnh lên hoặc chọn ảnh mẫu trước."}), 400

    meta = parse_meta()
    use_tta = request.form.get("use_tta", "false") == "true"
    want_cam = request.form.get("use_cam", "true") == "true"
    compare_meta = request.form.get("compare_meta", "false") == "true"
    ids = [m for m in request.form.get("models", ",".join(MODEL_ORDER)).split(",") if m in MODEL_SPECS] or MODEL_ORDER

    vis_rgb = np.asarray(pil_img.resize((VIS_SIZE, VIS_SIZE), Image.BILINEAR), dtype=np.float32) / 255.0
    results, all_probs = [], []
    try:
        for mid in ids:
            ad = get_adapter(mid)
            r = ad.run(pil_img, meta, use_tta=use_tta, want_cam=want_cam, out_size=VIS_SIZE)
            all_probs.append(r["probs"])
            nometa = None
            if compare_meta:  # cùng ảnh, metadata để trống hoàn toàn (chỉ giữ loại ảnh)
                r0 = ad.run(pil_img, {"modality": meta.get("modality", "dermoscopy")}, use_tta=use_tta, want_cam=False)
                nometa = {c: round(float(r0["probs"][i]) * 100, 2) for i, c in enumerate(CLASSES)}
            results.append({
                "model_id": mid, **{k: ad.spec[k] for k in ("name", "short_name", "backbone", "img_size",
                                                            "val_bacc_ref", "test_bacc_ref", "color")},
                "params_m": ad.params_m, "inference_ms": round(r["ms"], 1),
                "mask_overlay": to_data_url(mask_overlay(vis_rgb, r["mask"])) if r["mask"] is not None else None,
                "cam_overlay": to_data_url(cam_overlay(vis_rgb, r["cam"])) if r["cam"] is not None else None,
                "malignant": round(float(sum(r["probs"][CLASSES.index(c)] for c in MALIGNANT)) * 100, 1),
                "probs_nometa": nometa,
                "reliability": reliability(mid, float(np.max(r["probs"]))),
                "lesion_area": round(float((r["mask"] >= 0.5).mean()) * 100, 1) if r["mask"] is not None else None,
                **format_probs(r["probs"]),
            })
    except Exception as exc:
        return jsonify({"error": f"Lỗi khi chạy mô hình: {exc}"}), 500

    # Đồng thuận: bao nhiêu mô hình cùng chọn một lớp
    tops = [r["top_class"]["code"] for r in results]
    vote_code = max(set(tops), key=lambda c: (tops.count(c), sum(p[CLASSES.index(c)] for p in all_probs)))
    payload: Dict[str, Any] = {
        "use_tta": use_tta,
        "original": to_data_url(Image.fromarray((vis_rgb * 255).astype(np.uint8))),
        "models": results,
        "consensus": {"code": vote_code, **CLASS_INFO[vote_code], "votes": tops.count(vote_code), "total": len(tops),
                      "voters": [r["short_name"] for r in results if r["top_class"]["code"] == vote_code],
                      # hòa phiếu: liệt kê mọi lớp cùng số phiếu cao nhất, lớp nguy hiểm nhất đứng trước
                      "tied": sorted({c for c in tops if tops.count(c) == tops.count(vote_code)},
                                     key=lambda c: (["malignant", "premalignant", "benign"].index(CLASS_INFO[c]["risk"]), c))},
        "total_ms": round(sum(r["inference_ms"] for r in results), 1),
        "malignant_avg": round(float(np.mean([r["malignant"] for r in results])), 1),
    }
    if len(all_probs) > 1:  # chỉ để tham khảo — mỗi mô hình của nhóm là một mô hình đơn
        payload["ensemble"] = format_probs(np.mean(np.stack(all_probs), axis=0))
    return jsonify(payload)


def warmup():
    dummy = Image.fromarray((np.random.default_rng(0).random((384, 512, 3)) * 255).astype(np.uint8))
    for mid in MODEL_ORDER:
        ad = get_adapter(mid)
        ad.run(dummy, {}, want_cam=True)
        print(f"  ✓ {ad.spec['name']:<32} {ad.params_m:>6}M tham số")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lan", action="store_true", help="mở cho máy khác trong cùng mạng LAN")
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()
    print(f"[Demo] Nạp và làm nóng 4 mô hình trên {DEVICE} ...")
    warmup()
    host = "0.0.0.0" if args.lan else "127.0.0.1"
    print(f"[Demo] Sẵn sàng! Mở http://127.0.0.1:{args.port}" + ("  (máy khác: http://<IP máy này>:%d)" % args.port if args.lan else ""))
    app.run(host=host, port=args.port, debug=False, threaded=False)
