"""So sánh công bằng 4 mô hình của nhóm trên CÙNG một tập ảnh, CÙNG thước đo, KHÔNG TTA.

Dùng chính các adapter của web demo → tiền xử lý của từng mô hình giống hệt lúc demo
(DermNet / LG-EffNet đã kiểm tra khớp scripts/test_final.py).

    # chạy thử trên val fold 0 (không đụng tập test)
    python eval_4models.py --split val0 --limit 300

    # tập test — CHỈ chạy khi cả nhóm đã đồng ý (luật: mỗi mô hình mở test một lần)
    python eval_4models.py --split test --confirm-test

Với tập test, DermNet và LG-EffNet mặc định DÙNG LẠI file dự đoán đã có
(reports/test_final/predictions_1.csv, reports/test_e18/predictions_1.csv) → không mở test lần hai.
Thêm --rerun-all nếu muốn chạy lại cả hai.

Kết quả: reports/eval_4models_<split>/ (summary.md, metrics.json, predictions_<model>.csv)
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import balanced_accuracy_score

DEMO_DIR = Path(__file__).resolve().parent
ROOT = DEMO_DIR.parents[1]
sys.path.insert(0, str(DEMO_DIR))

from adapters import MODEL_ORDER, MODEL_SPECS, get_adapter  # noqa: E402
from dataset import CLASSES  # noqa: E402
from dermnet.constants import MODALITIES  # noqa: E402
from dermnet.training.metrics import compute_metrics  # noqa: E402  (bản copy y hệt src/dermnet)

DATA = ROOT / "data" / "processed512"
REUSE_TEST = {  # dự đoán test đã có, chạy một lần theo danh sách chốt trong docs/experiment-log.md
    "dermnet": ROOT / "reports" / "test_final" / "predictions_1.csv",
    "lgeffnet": ROOT / "reports" / "test_e18" / "predictions_1.csv",
}
TRAIN_FOLD = {"clin_mobilevit": 0, "dermnet": 0, "lgeffnet": 0, "hmv_densenet": 4}  # fold dùng làm val khi train


def row_meta(r: pd.Series) -> dict:
    keys = ["modality", "age", "sex", "site", "fitzpatrick", "itch", "grew", "hurt", "changed", "bleed", "elevation"]
    return {k: ("" if pd.isna(r.get(k)) else r.get(k)) for k in keys}


def predict_all(mid: str, df: pd.DataFrame) -> np.ndarray:
    ad = get_adapter(mid)
    P = np.zeros((len(df), len(CLASSES)), dtype=np.float32)
    t0 = time.time()
    for i, (_, r) in enumerate(df.iterrows()):
        img = Image.open(DATA / "images" / f"{r.image_id}.jpg").convert("RGB")
        P[i] = ad.run(img, row_meta(r), use_tta=False, want_cam=False)["probs"]
        if (i + 1) % 200 == 0 or i + 1 == len(df):
            print(f"  {MODEL_SPECS[mid]['short_name']}: {i + 1}/{len(df)}  ({time.time() - t0:.0f}s)", flush=True)
    return P


def load_reused(mid: str, df: pd.DataFrame) -> np.ndarray:
    pr = pd.read_csv(REUSE_TEST[mid]).set_index("image_id")
    missing = set(df.image_id) - set(pr.index)
    if missing:
        raise SystemExit(f"{REUSE_TEST[mid]} thiếu {len(missing)} ảnh so với tập test hiện tại")
    return pr.loc[df.image_id, [f"p_{c}" for c in CLASSES]].to_numpy(np.float32)


def paired_bootstrap(y, preds: dict, n=2000, seed=0) -> list:
    """Khoảng tin cậy 95% của chênh lệch BAcc giữa từng cặp mô hình (lấy mẫu lại ảnh, ghép cặp)."""
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(n)]
    out = []
    for a, b in itertools.combinations(preds, 2):
        d = np.array([balanced_accuracy_score(y[i], preds[a][i]) - balanced_accuracy_score(y[i], preds[b][i]) for i in idx])
        lo, hi = np.percentile(d, [2.5, 97.5])
        out.append({"a": a, "b": b, "diff": float(balanced_accuracy_score(y, preds[a]) - balanced_accuracy_score(y, preds[b])),
                    "lo": float(lo), "hi": float(hi), "significant": bool(lo > 0 or hi < 0)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val0", "test"], default="val0")
    ap.add_argument("--confirm-test", action="store_true", help="bắt buộc khi --split test")
    ap.add_argument("--models", default=",".join(MODEL_ORDER))
    ap.add_argument("--limit", type=int, default=0, help="chỉ lấy N ảnh đầu (chạy thử)")
    ap.add_argument("--rerun-all", action="store_true", help="test: chạy lại cả DermNet/LG-EffNet thay vì dùng file cũ")
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()

    if args.split == "test" and not args.confirm_test:
        raise SystemExit("Tập test chỉ mở một lần. Khi cả nhóm đồng ý, chạy lại với --confirm-test.")

    meta = pd.read_csv(DATA / "metadata.csv")
    df = meta[meta.split == "test"] if args.split == "test" else meta[(meta.split == "train") & (meta.fold == 0)]
    df = df.reset_index(drop=True)
    if args.limit:
        df = df.sample(n=min(args.limit, len(df)), random_state=0).reset_index(drop=True)
    y = df.label.to_numpy()
    models = [m for m in args.models.split(",") if m in MODEL_SPECS]
    print(f"Tập {args.split}: {len(df)} ảnh · mô hình: {', '.join(models)}")

    out = ROOT / "reports" / f"eval_4models_{args.split}{'_lim' + str(args.limit) if args.limit else ''}"
    out.mkdir(parents=True, exist_ok=True)
    probs, rows, notes = {}, [], []
    for mid in models:
        name = MODEL_SPECS[mid]["short_name"]
        if args.split == "test" and mid in REUSE_TEST and not args.rerun_all and not args.limit:
            P = load_reused(mid, df)
            notes.append(f"{name}: dùng lại {REUSE_TEST[mid].relative_to(ROOT)}")
        else:
            P = predict_all(mid, df)
        if args.split == "val0" and TRAIN_FOLD[mid] != 0:
            notes.append(f"{name}: train với val = fold {TRAIN_FOLD[mid]} → ảnh val fold 0 nằm trong tập train của nó, "
                         "số val0 bị thổi phồng, KHÔNG so được")
        probs[name] = P
        pd.concat([df[["image_id", "label", "label_name", "modality"]],
                   pd.DataFrame(P, columns=[f"p_{c}" for c in CLASSES])], axis=1).to_csv(out / f"predictions_{mid}.csv", index=False)
        r = compute_metrics(P, y, df.modality.map(MODALITIES.index).to_numpy())
        r.pop("confusion", None)
        rows.append({"mô hình": name, "tham số (M)": get_adapter(mid).params_m, **r})

    res = pd.DataFrame(rows)
    keep = [c for c in ["mô hình", "tham số (M)", "bacc", "acc", "f1_macro", "auc_macro", "bacc_dermoscopy", "bacc_clinical"] if c in res]
    rec = [c for c in res.columns if c.startswith("recall_")]
    boot = paired_bootstrap(y, {k: v.argmax(1) for k, v in probs.items()}, n=args.bootstrap) if len(probs) > 1 else []

    md = [f"# So sánh {len(models)} mô hình — tập {args.split} ({len(df)} ảnh), không TTA\n",
          res[keep].sort_values("bacc", ascending=False).to_markdown(index=False, floatfmt=".4f")]
    if rec:
        md += ["\n## Recall từng lớp\n", res[["mô hình"] + rec].to_markdown(index=False, floatfmt=".3f")]
    if boot:
        md += ["\n## Chênh lệch BAcc từng cặp (bootstrap ghép cặp, 95%)\n",
               "| A | B | A − B | KTC 95% | khác biệt rõ? |", "|---|---|---:|---|---|"]
        md += [f"| {b['a']} | {b['b']} | {b['diff']:+.4f} | [{b['lo']:+.4f}, {b['hi']:+.4f}] | {'có' if b['significant'] else 'không'} |" for b in boot]
        md.append("\nKTC chứa 0 → chưa đủ bằng chứng nói mô hình nào hơn.")
    if notes:
        md += ["\n## Ghi chú\n"] + [f"- {n}" for n in notes]
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({"rows": rows, "bootstrap": boot, "notes": notes}, ensure_ascii=False, indent=1,
                                                 default=float), encoding="utf-8")
    print("\n".join(md))
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
