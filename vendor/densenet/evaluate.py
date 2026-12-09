#!/usr/bin/env python
"""Đánh giá theo đúng METRICS.md.

1) Validation (OOF): mỗi checkpoint dự đoán fold validation của chính nó, gộp các fold lại; chọn ngưỡng sàng lọc
   ác tính trên đây (lưu thresholds.json).
    python evaluate.py --runs runs/final_r34 --split val --tta 8

2) Test: ensemble TẤT CẢ checkpoint trên tập test. CHỈ chạy MỘT LẦN khi đã chốt mô hình (cần --final);
   chạy xong sẽ ghi TEST_DONE.json và từ chối chạy lại.
    python evaluate.py --runs runs/final_r34 --split test --tta 8 --final
"""
import argparse
import datetime
import json
from pathlib import Path

import numpy as np
import torch

from hmvud.data import CLASSES, BatchDataset, CacheData, make_loader
from hmvud.engine import ensemble_by_row, predict
from hmvud.metrics import clinical_metrics, compute_metrics
from hmvud.models import load_checkpoint_model

REPORT_KEYS = ["bacc", "acc", "f1_macro", "precision_macro", "auc_macro", "bacc_dermoscopy", "bacc_clinical"]


def load_ckpt(path, meta_dim, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = load_checkpoint_model(ck, meta_dim)
    return model.to(device).to(memory_format=torch.channels_last).eval(), ck


def bootstrap(probs, labels, modality, n, seed=0):
    rng = np.random.default_rng(seed)
    keys = REPORT_KEYS + [f"recall_{c}" for c in CLASSES]
    vals = {k: [] for k in keys}
    for _ in range(n):
        i = rng.integers(0, len(labels), len(labels))
        m = compute_metrics(probs[i], labels[i], modality[i])
        for k in keys:
            vals[k].append(m[k])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in vals.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="thư mục chứa các <...>/best.pt (tìm đệ quy)")
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--cache-dir", default="data/cache_256")
    ap.add_argument("--tta", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out", help="mặc định = --runs")
    ap.add_argument("--final", action="store_true", help="bắt buộc khi --split test")
    args = ap.parse_args()

    runs, out = Path(args.runs), Path(args.out or args.runs)
    out.mkdir(parents=True, exist_ok=True)
    ckpts = sorted(runs.rglob("best.pt"))
    if not ckpts:
        raise SystemExit(f"không có best.pt nào trong {runs}")
    if args.split == "test":
        if not args.final:
            raise SystemExit("Tập test chỉ chạy MỘT LẦN khi đã chốt mô hình. Thêm --final nếu chắc chắn.")
        if (out / "TEST_DONE.json").exists():
            raise SystemExit(f"Đã chạy test rồi ({out / 'TEST_DONE.json'}). Không chạy lại.")
        if not (out / "thresholds.json").exists():
            raise SystemExit("Chưa có thresholds.json — chạy --split val trước để chọn ngưỡng trên validation.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = CacheData(args.cache_dir)
    preds = []
    for p in ckpts:
        model, ck = load_ckpt(p, data.meta.shape[1], device)
        rows = data.rows("val", ck["fold"]) if args.split == "val" else data.rows("test")
        loader = make_loader(BatchDataset(data, rows), args.batch_size, False, num_workers=args.workers)
        mean, std = torch.tensor(ck["mean"], device=device), torch.tensor(ck["std"], device=device)
        res = predict(model, loader, ck["eval_size"], mean, std, device, True, args.tta, ck["cfg"]["model"]["use_meta"])
        m = compute_metrics(res["probs"], res["label"], res["modality"])
        print(f"{p.parent}: fold {ck['fold']} seed {ck['seed']} epoch {ck['epoch']} -> bacc {m['bacc']:.4f}", flush=True)
        preds.append(res)
        del model
    ens = ensemble_by_row(preds)
    met = compute_metrics(ens["probs"], ens["label"], ens["modality"])

    if args.split == "val":
        per_fold = [compute_metrics(p["probs"], p["label"], p["modality"])["bacc"] for p in preds]
        clin = clinical_metrics(ens["probs"], ens["label"])
        (out / "thresholds.json").write_text(json.dumps({str(k): v for k, v in clin["thresholds"].items()}, indent=2))
    else:
        th = {float(k): v for k, v in json.loads((out / "thresholds.json").read_text()).items()}
        clin = clinical_metrics(ens["probs"], ens["label"], sensitivities=tuple(th), thresholds=th)
        per_fold = None

    result = {"split": args.split, "tta": args.tta, "n_images": int(len(ens["label"])),
              "checkpoints": [str(p) for p in ckpts], "metrics": {k: met[k] for k in REPORT_KEYS},
              "recall": {c: met[f"recall_{c}"] for c in CLASSES}, "precision": {c: met[f"precision_{c}"] for c in CLASSES},
              "predfrac": {c: met[f"predfrac_{c}"] for c in CLASSES}, "confusion": met["confusion"],
              "clinical": {k: v for k, v in clin.items() if k != "thresholds"}, "thresholds": clin["thresholds"]}
    if per_fold is not None:
        result["bacc_per_checkpoint"] = per_fold
        result["bacc_mean_std"] = [float(np.mean(per_fold)), float(np.std(per_fold))]
    if args.split == "test" and args.bootstrap:
        result["ci95"] = bootstrap(ens["probs"], ens["label"], ens["modality"], args.bootstrap)

    np.savez(out / f"{args.split}_probs.npz", **ens)
    (out / f"{args.split}_metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    if args.split == "test":
        (out / "TEST_DONE.json").write_text(json.dumps({"time": datetime.datetime.now().isoformat(),
                                                         "bacc": met["bacc"]}, indent=2))
    print(json.dumps({k: result[k] for k in ("metrics", "recall", "clinical")}, indent=2, ensure_ascii=False))
    if per_fold is not None:
        print(f"bacc từng checkpoint: {np.round(per_fold, 4).tolist()} -> {np.mean(per_fold):.4f} ± {np.std(per_fold):.4f}")


if __name__ == "__main__":
    main()
