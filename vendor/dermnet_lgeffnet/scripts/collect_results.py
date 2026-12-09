"""Gom kết quả mọi lần chạy (experiments/**/summary.json + config.yaml) thành 1 bảng.

  python scripts/collect_results.py
→ reports/experiments.csv (đầy đủ) + reports/experiments.md (bảng gọn, sắp theo bacc)
"""
import json
import sys
from pathlib import Path

import pandas as pd
import yaml
from sklearn.metrics import precision_score

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["MEL", "BCC", "SCC", "AK", "NV", "BKL", "DF", "VASC"]


def get(d, path, default=None):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = []
    for s in sorted((ROOT / "experiments").rglob("summary.json")):
        if "_smoke" in s.parts or "_speed" in s.parts:
            continue
        m = json.load(open(s, encoding="utf-8"))
        oof = s.parent / "oof_val.csv"
        if "predfrac_DF" not in m and oof.exists():  # lần chạy cũ chưa có metric này → tính bù từ dự đoán
            o = pd.read_csv(oof)
            pred = o[[f"p_{c}" for c in CLASSES]].values.argmax(1)
            prec = precision_score(o["label"], pred, labels=range(len(CLASSES)), average=None, zero_division=0)
            m["precision_macro"] = float(prec.mean())
            m["predfrac_DF"] = float((pred == CLASSES.index("DF")).mean())
        cfg_p = s.parent / "config.yaml"
        cfg = yaml.safe_load(open(cfg_p, encoding="utf-8")) if cfg_p.exists() else {}
        hist_p = s.parent / "history.csv"
        n_ep = len(pd.read_csv(hist_p)) if hist_p.exists() else None
        rows.append({
            "run": str(s.parent.relative_to(ROOT / "experiments")).replace("\\", "/"),
            "name": cfg.get("name"),
            "model": get(cfg, "model.name"),
            "params_M": round(m.get("params_M", float("nan")), 2),
            "data": get(cfg, "data.variant", "384"),
            "epochs_cfg": get(cfg, "train.epochs"),
            "epochs_run": n_ep,
            "best_ep": m["best_epoch"] + 1,
            "tau": get(cfg, "train.la_tau", 1.0),
            "vignette": get(cfg, "data.vignette_p", 0.0),
            "meta_drop": get(cfg, "data.meta_dropout", 0.0),
            "clin_x": get(cfg, "data.clinical_oversample", 1.0),
            "bacc": m["bacc"], "bacc_derm": m["bacc_dermoscopy"], "bacc_clin": m["bacc_clinical"],
            "f1": m["f1_macro"], "prec": m.get("precision_macro"), "auc": m["auc_macro"],
            "DF_pct": 100 * m["predfrac_DF"] if "predfrac_DF" in m else None,
            **{f"rec_{c}": m[f"recall_{c}"] for c in CLASSES},
        })
    if not rows:
        print("Chưa có kết quả nào.")
        return
    df = pd.DataFrame(rows).sort_values("bacc", ascending=False)
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "experiments.csv", index=False)

    short = df[["run", "model", "params_M", "data", "epochs_run", "best_ep", "tau", "vignette",
                "bacc", "bacc_derm", "bacc_clin", "f1", "prec", "auc", "DF_pct"]].copy()
    for c in ["bacc", "bacc_derm", "bacc_clin", "f1", "prec", "auc"]:
        short[c] = short[c].map(lambda v: f"{v:.4f}" if pd.notna(v) else "")
    short["DF_pct"] = short["DF_pct"].map(lambda v: f"{v:.1f}" if pd.notna(v) else "")
    md = ("# Bảng kết quả thí nghiệm (tự sinh bởi scripts/collect_results.py — fold 0, tập validation)\n\n"
          + short.to_markdown(index=False) + "\n")
    (out / "experiments.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
