#!/usr/bin/env python
"""Train 1 fold, từ đầu (khởi tạo ngẫu nhiên).

    python train.py --config configs/a0_baseline.yaml --fold 0 --seed 42 --out runs
    python train.py --config configs/final_r50.yaml --fold 3 --set train.epochs=10 data.num_workers=2

Kết quả trong <out>/<name>/f<fold>_s<seed>/: config.yaml, history.csv, best.pt (trọng số EMA tốt nhất theo
balanced accuracy trên validation), best_val.npz (xác suất trên validation), summary.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from hmvud.augment import GpuAugment
from hmvud.config import load_config
from hmvud.data import CLASSES, NUM_CLASSES, BatchDataset, CacheData, make_loader
from hmvud.engine import predict, prepare_train_batch
from hmvud.losses import ClsLoss, seg_loss
from hmvud.metrics import compute_metrics
from hmvud.models import build_model
from hmvud.utils import ModelEMA, param_groups, seed_everything, size_at, warmup_cosine

SCALAR_KEYS = ["bacc", "acc", "f1_macro", "auc_macro", "bacc_dermoscopy", "bacc_clinical"] + \
              [f"recall_{c}" for c in CLASSES]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--cache-dir")
    ap.add_argument("--set", nargs="*", default=[], help="ghi đè config, vd train.epochs=10 model.arch=resnet34")
    ap.add_argument("--resume", action="store_true", help="tiếp tục từ last.pt nếu có")
    ap.add_argument("--max-steps", type=int, default=0, help="debug: giới hạn số step mỗi epoch")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    seed = cfg["seed"] if args.seed is None else args.seed
    tc, dc, lc = cfg["train"], cfg["data"], cfg["loss"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(tc["amp"]) and device.type == "cuda"
    seed_everything(seed)
    torch.backends.cudnn.benchmark = True

    run_dir = Path(args.out) / cfg["name"] / f"f{args.fold}_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))

    data = CacheData(args.cache_dir or dc["cache_dir"])
    train_rows = data.rows("train", args.fold, dc["use_extra"])
    val_rows = data.rows("val", args.fold)
    counts = np.bincount(data.labels[train_rows], minlength=NUM_CLASSES)
    print(f"[{cfg['name']} fold {args.fold} seed {seed}] train {len(train_rows)} ảnh, val {len(val_rows)} ảnh, "
          f"device {device}", flush=True)
    print("số ảnh train mỗi lớp:", dict(zip(CLASSES, counts.tolist())), flush=True)

    use_seg = bool(cfg["model"].get("seg_head")) and lc.get("seg_weight", 0) > 0
    weights = None
    if cfg["sampler"]["power"] > 0:
        weights = counts[data.labels[train_rows]].astype(np.float64) ** -cfg["sampler"]["power"]
    train_loader = make_loader(BatchDataset(data, train_rows, with_masks=use_seg), tc["batch_size"], True, weights,
                               drop_last=True, num_workers=dc["num_workers"], seed=seed)
    val_loader = make_loader(BatchDataset(data, val_rows), tc["batch_size"] * 2, False,
                             num_workers=dc["num_workers"], seed=seed)

    model = build_model(cfg, data.meta.shape[1]).to(device)
    cl = bool(tc.get("channels_last", True))
    if cl:
        model = model.to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"model {cfg['model']['arch']} meta={cfg['model']['use_meta']} seg={use_seg}: {n_params:.1f}M tham số")
    ema = ModelEMA(model, tc["ema_decay"]) if tc.get("ema_decay", 0) > 0 else None
    opt = torch.optim.AdamW(param_groups(model, tc["weight_decay"]), lr=tc["lr"])
    steps = args.max_steps or len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, warmup_cosine(tc["warmup_epochs"] * steps, tc["epochs"] * steps, tc["min_lr_ratio"]))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    crit = ClsLoss(lc["type"], counts, lc.get("tau", 1.0), lc.get("label_smoothing", 0.0),
                   lc.get("class_weight_power", 1.0)).to(device)
    aug = GpuAugment(cfg["aug"])
    mean, std = torch.tensor(data.mean, device=device), torch.tensor(data.std, device=device)
    groups = torch.tensor(data.meta_groups, device=device)

    start_epoch, best, history = 0, -1.0, []
    last_path = run_dir / "last.pt"
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        if ema:
            ema.module.load_state_dict(ck["ema"])
            ema.updates = ck["ema_updates"]
        start_epoch, best, history = ck["epoch"] + 1, ck["best"], ck["history"]
        print(f"resume từ epoch {start_epoch}", flush=True)

    t_start = time.time()
    for epoch in range(start_epoch, tc["epochs"]):
        size = size_at(tc["sizes"], epoch, tc["epochs"])
        model.train()
        t0, loss_sum, n_seen = time.time(), torch.zeros((), device=device), 0
        for step, batch in enumerate(train_loader):
            if step >= steps:
                break
            x, y, meta, m, has = prepare_train_batch(batch, aug, size, mean, std, groups, device, NUM_CLASSES,
                                                     use_seg, cl)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                out = model(x, meta, return_seg=use_seg)
            loss = crit(out["logits"].float(), y)
            if use_seg:
                loss = loss + lc["seg_weight"] * seg_loss(out["seg"].float(), m, has)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if tc.get("grad_clip"):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema:
                ema.update(model)
            loss_sum += loss.detach() * x.shape[0]
            n_seen += x.shape[0]
        train_time = time.time() - t0
        rec = {"epoch": epoch + 1, "size": size, "lr": opt.param_groups[0]["lr"],
               "train_loss": loss_sum.item() / max(n_seen, 1), "img_per_s": n_seen / train_time}

        last = epoch + 1 == tc["epochs"]
        if (epoch + 1) % tc.get("eval_every", 1) == 0 or last:
            eval_model = ema.module if ema else model
            res = predict(eval_model, val_loader, tc["eval_size"], mean, std, device, amp, 1,
                          cfg["model"]["use_meta"], cl)
            met = compute_metrics(res["probs"], res["label"], res["modality"])
            rec.update({k: met[k] for k in SCALAR_KEYS})
            if met["bacc"] > best:
                best = met["bacc"]
                torch.save({"model": eval_model.state_dict(), "cfg": cfg, "fold": args.fold, "seed": seed,
                            "epoch": epoch + 1, "meta_names": data.meta_names, "mean": data.mean.tolist(),
                            "std": data.std.tolist(), "eval_size": tc["eval_size"], "classes": CLASSES,
                            "metrics": {k: met[k] for k in SCALAR_KEYS}}, run_dir / "best.pt")
                np.savez(run_dir / "best_val.npz", **res, epoch=epoch + 1)
                rec["best"] = True
        history.append(rec)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()
                       if k in ("epoch", "size", "lr", "train_loss", "img_per_s", "bacc", "f1_macro", "auc_macro",
                                "bacc_dermoscopy", "bacc_clinical", "best")), flush=True)

        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "ema": ema.module.state_dict() if ema else None,
                    "ema_updates": ema.updates if ema else 0, "epoch": epoch, "best": best, "history": history},
                   last_path)
        if (time.time() - t_start) / 3600 > tc.get("max_hours", 1e9) and not last:
            print(f"Hết giờ (max_hours={tc['max_hours']}), dừng ở epoch {epoch + 1}. Chạy lại với --resume.")
            break
    else:
        last_path.unlink(missing_ok=True)  # train xong thì xóa checkpoint resume cho nhẹ output

    hist = pd.DataFrame(history)
    best_row = hist.loc[hist["bacc"].idxmax()].to_dict() if "bacc" in hist else {}
    summary = {"name": cfg["name"], "fold": args.fold, "seed": seed, "best_epoch": best_row.get("epoch"),
               "best": {k: best_row.get(k) for k in SCALAR_KEYS}, "epochs_done": len(history),
               "hours": (time.time() - t_start) / 3600}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
