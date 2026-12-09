"""Bộ metric đánh giá dùng chung (xem METRICS.md). Chỉ cần numpy + scikit-learn.

    from metrics import compute_metrics, clinical_metrics
    m = compute_metrics(probs, labels, modality)   # probs (N,8), labels (N,), modality (N,) 0=dermoscopy 1=clinical
    print(m["bacc"], m["f1_macro"], m["auc_macro"])
"""
import warnings

import numpy as np
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)

CLASSES = ["MEL", "BCC", "SCC", "AK", "NV", "BKL", "DF", "VASC"]
MODALITIES = ["dermoscopy", "clinical"]
MALIGNANT = [0, 1, 2]          # MEL, BCC, SCC
PRECANCEROUS = [3]             # AK
BENIGN = [4, 5, 6, 7]          # NV, BKL, DF, VASC


def compute_metrics(probs: np.ndarray, labels: np.ndarray, modality: np.ndarray) -> dict:
    """Metric chính (bacc) + metric phụ. Dự đoán = argmax(probs)."""
    probs, labels, modality = np.asarray(probs), np.asarray(labels), np.asarray(modality)
    pred = probs.argmax(1)
    k = len(CLASSES)
    out = {
        "bacc": balanced_accuracy_score(labels, pred),
        "acc": float((pred == labels).mean()),
        "f1_macro": f1_score(labels, pred, average="macro", labels=range(k), zero_division=0),
    }
    rec = recall_score(labels, pred, average=None, labels=range(k), zero_division=0)
    prec = precision_score(labels, pred, average=None, labels=range(k), zero_division=0)
    out["precision_macro"] = float(prec.mean())
    for i, c in enumerate(CLASSES):
        out[f"recall_{c}"] = float(rec[i])
        out[f"precision_{c}"] = float(prec[i])
        out[f"predfrac_{c}"] = float((pred == i).mean())  # tỉ lệ ảnh bị đoán là lớp c
    present = np.unique(labels)
    out["auc_macro"] = float(np.mean([roc_auc_score(labels == c, probs[:, c]) for c in present])) if len(present) > 1 else float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # có lớp vắng mặt trong một loại ảnh (DF/VASC ở ảnh điện thoại)
        for i, m in enumerate(MODALITIES):
            sel = modality == i
            out[f"bacc_{m}"] = balanced_accuracy_score(labels[sel], pred[sel]) if sel.any() else float("nan")
    out["confusion"] = confusion_matrix(labels, pred, labels=range(k)).tolist()
    return out


def clinical_metrics(probs: np.ndarray, labels: np.ndarray, sensitivities=(0.90, 0.95), thresholds=None) -> dict:
    """Metric theo nhóm lâm sàng (ác tính / tiền ung thư / lành tính).
    thresholds: ngưỡng đã chọn TRÊN VALIDATION ({độ nhạy: ngưỡng}); để None thì hàm tự tính ngưỡng trên dữ liệu
    đưa vào (chỉ dùng như vậy khi đang ở validation, KHÔNG dùng để chọn ngưỡng trên test)."""
    probs, labels = np.asarray(probs), np.asarray(labels)
    pred = probs.argmax(1)
    mal = np.isin(labels, MALIGNANT)
    score = probs[:, MALIGNANT].sum(1)
    out = {
        "auc_malignant_vs_rest": float(roc_auc_score(mal, score)) if mal.any() and (~mal).any() else float("nan"),
        "malignant_missed_as_benign": float(np.isin(pred[mal], BENIGN).mean()) if mal.any() else float("nan"),
    }
    fpr, tpr, thr = roc_curve(mal, score)
    out["thresholds"] = {}
    for s in sensitivities:
        t = thresholds[s] if thresholds else float(thr[np.argmax(tpr >= s)])
        flag = score >= t
        out["thresholds"][s] = t
        out[f"sensitivity@{s}"] = float(flag[mal].mean())
        out[f"specificity@{s}"] = float((~flag[~mal]).mean())
    return out


def bootstrap_ci(probs, labels, modality, key="bacc", n=1000, seed=0):
    """Khoảng tin cậy 95% của một metric bằng bootstrap (dùng cho tập test, nhất là lớp hiếm)."""
    rng = np.random.default_rng(seed)
    probs, labels, modality = np.asarray(probs), np.asarray(labels), np.asarray(modality)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(labels), len(labels))
        vals.append(compute_metrics(probs[i], labels[i], modality[i])[key])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
