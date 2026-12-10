"""Gom kết quả test (từ eval_4models.py + eval_fair_calib.py) thành results/test_results.json cho tab "Kết quả test".

    python build_results.py
Chỉ chứa số tổng hợp (chỉ số, ma trận nhầm lẫn), không chứa ảnh hay dữ liệu từng bệnh nhân.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

DEMO_DIR = Path(__file__).resolve().parent
ROOT = DEMO_DIR.parents[1]
SRC = ROOT / "reports" / "eval_4models_test"
OUT = DEMO_DIR / "results" / "test_results.json"

MODELS = [  # (id, tên hiển thị như trong summary.md)
    ("clin_mobilevit", "Clin-MobileViT-S"), ("dermnet", "DermNet"),
    ("lgeffnet", "LG-EffNet E"), ("hmv_densenet", "HMV-DenseNet"),
]
CLASSES = ["MEL", "BCC", "SCC", "AK", "NV", "BKL", "DF", "VASC"]
PCOLS = [f"p_{c}" for c in CLASSES]


def bacc_on(y, pred, mask):
    return float(balanced_accuracy_score(y[mask], pred[mask])) if mask.any() else None


def main():
    raw = json.loads((SRC / "metrics.json").read_text(encoding="utf-8"))
    fair = json.loads((SRC / "fair_calib.json").read_text(encoding="utf-8"))
    fair_rows = {r["mô hình"]: r for r in fair["rows"]}

    models, y = [], None
    for mid, name in MODELS:
        df = pd.read_csv(SRC / f"predictions_{mid}.csv")
        y, P = df.label.to_numpy(), df[PCOLS].to_numpy()
        pred = P.argmax(1)
        cm = confusion_matrix(y, pred, labels=range(len(CLASSES)))
        mod = df.modality.to_numpy()
        f = fair_rows[name]
        models.append({
            "id": mid, "name": name,
            "bacc": float(balanced_accuracy_score(y, pred)), "acc": float(accuracy_score(y, pred)),
            "f1": float(f1_score(y, pred, average="macro")),
            "auc": float(roc_auc_score(y, P, multi_class="ovr", average="macro")),
            "bacc_derm": bacc_on(y, pred, mod == "dermoscopy"), "bacc_clin": bacc_on(y, pred, mod == "clinical"),
            "recall": {c: float(cm[i, i] / cm[i].sum()) for i, c in enumerate(CLASSES)},
            "confusion": cm.tolist(),
            "t_star": f["t*"], "bacc_fair": f["BAcc test sau"],
        })
    out = {
        "n": int(len(y)), "classes": CLASSES,
        "class_counts": {c: int((y == i).sum()) for i, c in enumerate(CLASSES)},
        "models": models, "bootstrap": raw["bootstrap"], "bootstrap_fair": fair["bootstrap"],
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {OUT}  ({len(models)} mô hình, {len(y)} ảnh test)")


if __name__ == "__main__":
    main()
