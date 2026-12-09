#!/usr/bin/env python
"""Gom summary.json của các run thành bảng markdown (bảng ablation).

    python scripts/collect_results.py runs_kaggle
"""
import json
import sys
from pathlib import Path

import pandas as pd

CLASSES = ["MEL", "BCC", "SCC", "AK", "NV", "BKL", "DF", "VASC"]


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "runs_kaggle")
    rows = []
    for p in sorted(root.rglob("summary.json")):
        s = json.loads(p.read_text())
        b = s["best"]
        rows.append({"run": s["name"], "fold": s["fold"], "seed": s["seed"], "bacc": b["bacc"], "f1": b["f1_macro"],
                     "auc": b["auc_macro"], "bacc_derm": b["bacc_dermoscopy"], "bacc_clin": b["bacc_clinical"],
                     "best_ep": s["best_epoch"], "epochs": s["epochs_done"], "giờ": s["hours"],
                     **{c: b[f"recall_{c}"] for c in CLASSES}})
    if not rows:
        raise SystemExit(f"không có summary.json trong {root}")
    df = pd.DataFrame(rows).sort_values(["run", "fold", "seed"])
    print(df.to_markdown(index=False, floatfmt=".3f"))
    if df.groupby("run").size().max() > 1:
        agg = df.groupby("run")[["bacc", "f1", "auc", "bacc_derm", "bacc_clin"]].agg(["mean", "std"])
        print("\n" + agg.to_markdown(floatfmt=".3f"))


if __name__ == "__main__":
    main()
