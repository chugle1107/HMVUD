"""Metric đánh giá. Metric chính: balanced accuracy (= trung bình recall các lớp, chuẩn ISIC)."""
import warnings

import numpy as np
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from dermnet.constants import CLASSES, MODALITIES


def compute_metrics(probs: np.ndarray, labels: np.ndarray, modality: np.ndarray) -> dict:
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
    try:
        present = np.unique(labels)
        out["auc_macro"] = float(np.mean([roc_auc_score(labels == c, probs[:, c]) for c in present]))
    except ValueError:
        out["auc_macro"] = float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # lớp vắng mặt trong một miền (DF/VASC ở ảnh điện thoại)
        for i, m in enumerate(MODALITIES):
            sel = modality == i
            out[f"bacc_{m}"] = balanced_accuracy_score(labels[sel], pred[sel]) if sel.any() else float("nan")
    out["confusion"] = confusion_matrix(labels, pred, labels=range(k)).tolist()
    return out
