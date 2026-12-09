"""Tải kết quả kernel Kaggle về experiments/kaggle/<slug>/ và in tóm tắt.

  python scripts/kaggle_pull.py --slug dermnet-train
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = "tnthongvn95"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", default="dermnet-train")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    out = ROOT / "experiments" / "kaggle" / args.slug
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "kaggle", "kernels", "output", f"{USER}/{args.slug}",
                    "-p", str(out), "-o"], check=True)
    for s in sorted(out.rglob("summary.json")):
        m = json.load(open(s))
        print(f"{s.parent.name:35s} bacc {m['bacc']:.4f} | f1 {m['f1_macro']:.4f} | auc {m['auc_macro']:.4f}"
              f" | derm {m['bacc_dermoscopy']:.4f} | clin {m['bacc_clinical']:.4f} | best ep {m['best_epoch'] + 1}")


if __name__ == "__main__":
    main()
