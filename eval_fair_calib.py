"""Phân tích BỔ SUNG (làm SAU khi đã mở test): san bằng độ lệch về lớp hiếm giữa 4 mô hình.

Vấn đề: mỗi mô hình train với mức logit adjustment khác nhau (tau 0.75 / 1.0 / ...), nên mức "ưu tiên lớp hiếm"
khác nhau → BAcc bị chi phối bởi lựa chọn đó chứ không chỉ bởi khả năng phân biệt.

Cách làm (CÙNG một quy tắc cho mọi mô hình, chỉ 1 tham số, chọn trên VAL của chính mô hình đó):
    p_adj ∝ p · π^(−t)          π = tần suất lớp trong tập train gốc
    t* = argmax BAcc trên val    (lưới t ∈ [−1.5, 1.5], bước 0.05)
Rồi áp t* lên dự đoán test ĐÃ CÓ (reports/eval_4models_test/predictions_*.csv) — không chạy thêm ảnh test nào.

    python eval_fair_calib.py
Kết quả: reports/eval_4models_test/fair_calib.md
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

DEMO_DIR = Path(__file__).resolve().parent
ROOT = DEMO_DIR.parents[1]
sys.path.insert(0, str(DEMO_DIR))
from eval_4models import DATA, TRAIN_FOLD, paired_bootstrap, predict_all  # noqa: E402
from adapters import MODEL_ORDER, MODEL_SPECS  # noqa: E402
from dataset import CLASSES  # noqa: E402

OUT = ROOT / "reports" / "eval_4models_test"
VAL_EXISTING = {  # dự đoán val fold 0 lúc train (không TTA)
    "dermnet": ROOT / "experiments/e16/e16a/experiments/e16_full_448_fold0/oof_val.csv",
    "lgeffnet": ROOT / "experiments/e18/e18es42/experiments/e18_e_448_fold0/oof_val.csv",
}
PCOLS = [f"p_{c}" for c in CLASSES]
GRID = np.round(np.arange(-1.5, 1.5001, 0.05), 2)


def val_probs(mid: str, meta: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    fold = TRAIN_FOLD[mid]
    if mid in VAL_EXISTING:
        df = pd.read_csv(VAL_EXISTING[mid])
        return df[PCOLS].to_numpy(), df.label.to_numpy()
    cache = OUT / f"val_fold{fold}_{mid}.csv"
    if cache.exists():
        df = pd.read_csv(cache)
        return df[PCOLS].to_numpy(), df.label.to_numpy()
    df = meta[(meta.split == "train") & (meta.fold == fold)].reset_index(drop=True)
    print(f"Chạy val fold {fold} cho {MODEL_SPECS[mid]['short_name']} ({len(df)} ảnh)...")
    P = predict_all(mid, df)
    pd.concat([df[["image_id", "label"]], pd.DataFrame(P, columns=PCOLS)], axis=1).to_csv(cache, index=False)
    return P, df.label.to_numpy()


def adjust(P, prior, t):
    q = P * prior[None, :] ** (-t)
    return q / q.sum(1, keepdims=True)


def main():
    meta = pd.read_csv(DATA / "metadata.csv")
    tr = meta[meta.split == "train"].label.value_counts().reindex(range(len(CLASSES))).to_numpy(float)
    prior = tr / tr.sum()

    rows, test_adj, test_raw = [], {}, {}
    for mid in MODEL_ORDER:
        name = MODEL_SPECS[mid]["short_name"]
        Pv, yv = val_probs(mid, meta)
        scores = [balanced_accuracy_score(yv, adjust(Pv, prior, t).argmax(1)) for t in GRID]
        t_best = float(GRID[int(np.argmax(scores))])
        te = pd.read_csv(OUT / f"predictions_{mid}.csv")
        Pt, yt = te[PCOLS].to_numpy(), te.label.to_numpy()
        Pa = adjust(Pt, prior, t_best)
        test_raw[name], test_adj[name] = Pt.argmax(1), Pa.argmax(1)
        rows.append({
            "mô hình": name, "val fold": TRAIN_FOLD[mid], "t*": t_best,
            "BAcc val gốc": balanced_accuracy_score(yv, Pv.argmax(1)), "BAcc val sau": max(scores),
            "BAcc test gốc": balanced_accuracy_score(yt, Pt.argmax(1)),
            "BAcc test sau": balanced_accuracy_score(yt, Pa.argmax(1)),
            "F1 test sau": f1_score(yt, Pa.argmax(1), average="macro"),
            "AUC test": roc_auc_score(yt, Pt, multi_class="ovr", average="macro"),
            **{f"recall {c}": float((Pa.argmax(1)[yt == i] == i).mean()) for i, c in enumerate(CLASSES)},
        })
    res = pd.DataFrame(rows).sort_values("BAcc test sau", ascending=False)
    boot = paired_bootstrap(yt, test_adj, n=2000)

    main_cols = ["mô hình", "val fold", "t*", "BAcc val gốc", "BAcc val sau", "BAcc test gốc", "BAcc test sau", "F1 test sau", "AUC test"]
    md = ["# Phân tích bổ sung — san bằng độ ưu tiên lớp hiếm (làm sau khi đã mở test)\n",
          "Quy tắc chung: p ∝ p·π^(−t), t chọn trên val của từng mô hình, áp nguyên lên test. AUC không phụ thuộc t.\n",
          res[main_cols].to_markdown(index=False, floatfmt=".4f"),
          "\n## Recall từng lớp sau khi san bằng\n",
          res[["mô hình"] + [f"recall {c}" for c in CLASSES]].to_markdown(index=False, floatfmt=".3f"),
          "\n## Chênh lệch BAcc test (sau san bằng), bootstrap ghép cặp 95%\n",
          "| A | B | A − B | KTC 95% | khác biệt rõ? |", "|---|---|---:|---|---|"]
    md += [f"| {b['a']} | {b['b']} | {b['diff']:+.4f} | [{b['lo']:+.4f}, {b['hi']:+.4f}] | {'có' if b['significant'] else 'không'} |" for b in boot]
    (OUT / "fair_calib.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    import json
    (OUT / "fair_calib.json").write_text(json.dumps({"rows": rows, "bootstrap": boot}, ensure_ascii=False, indent=1, default=float),
                                         encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
