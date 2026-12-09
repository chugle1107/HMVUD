"""Huấn luyện 1 thí nghiệm trên 1 fold.

Ví dụ:
  python scripts/train.py --config configs/baseline_resnet18.yaml
  python scripts/train.py --config configs/baseline_resnet18.yaml train.epochs=2 data.debug_limit=256

Cấu hình = configs/base.yaml  ⊕  file --config  ⊕  ghi đè dạng key.sub=value trên dòng lệnh.
Tự resume từ <out_dir>/last.pt nếu có. Dừng an toàn khi hết time_budget_h (cho phiên Kaggle).
"""
import argparse
import json
import os
import sys

# albumentations tự kiểm tra phiên bản mới qua mạng mỗi lần import; trên Windows mỗi DataLoader worker
# import lại → các worker treo chờ mạng (lần chạy laptop 22/11 kẹt ở epoch 1). Tắt việc kiểm tra này.
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dermnet.constants import CLASSES  # noqa: E402
from dermnet.data.dataset import SkinDataset, find_data_root, load_split  # noqa: E402
from dermnet.data.transforms import build_transforms  # noqa: E402
from dermnet.models import build_model  # noqa: E402
from dermnet.training.engine import (EMA, predict, seed_everything,  # noqa: E402
                                     train_one_epoch, warmup_cosine)
from dermnet.training.losses import ClassificationLoss, MultiTaskLoss  # noqa: E402
from dermnet.training.metrics import compute_metrics  # noqa: E402


# ----------------------------------------------------------------------------- config
def deep_update(base: dict, new: dict) -> dict:
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str, overrides: list[str]) -> dict:
    cfg = yaml.safe_load(open(ROOT / "configs" / "base.yaml", encoding="utf-8"))
    deep_update(cfg, yaml.safe_load(open(path, encoding="utf-8")) or {})
    for ov in overrides:
        key, val = ov.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    return cfg


def make_loader(ds, cfg, train):
    nw = cfg["data"]["num_workers"]
    sampler = None
    k = cfg["data"].get("clinical_oversample", 1.0)
    if train and k != 1.0:
        # lấy mẫu ảnh điện thoại nhiều gấp k lần (chỉ ~8% dữ liệu) — số mẫu mỗi epoch giữ nguyên
        w = np.where(ds.modality == 1, k, 1.0)
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(ds), replacement=True)
    return DataLoader(ds, batch_size=cfg["train"]["batch_size"] * (1 if train else 2),
                      shuffle=train and sampler is None, sampler=sampler, drop_last=train,
                      num_workers=nw, pin_memory=True, persistent_workers=nw > 0)


def fmt(m: dict) -> str:
    return (f"bacc {m['bacc']:.4f} | f1 {m['f1_macro']:.4f} | auc {m['auc_macro']:.4f} | "
            f"derm {m['bacc_dermoscopy']:.4f} | clin {m['bacc_clinical']:.4f} | "
            f"prec {m['precision_macro']:.3f} | DF% {m['predfrac_DF'] * 100:.1f}")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

    cfg = load_config(args.config, args.overrides)
    dcfg, tcfg = cfg["data"], cfg["train"]
    out_dir = Path(cfg.get("out_root", ROOT / "experiments")) / f"{cfg['name']}_fold{dcfg['fold']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, open(out_dir / "config.yaml", "w", encoding="utf-8"), allow_unicode=True)
    seed_everything(tcfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    root = find_data_root(dcfg.get("root"), dcfg.get("variant", "384"))
    tr_df, va_df, _ = load_split(root, dcfg["fold"], extra=dcfg.get("extra", False))
    if dcfg.get("train_all"):
        # BẢN CUỐI: train trên TOÀN BỘ train (5 fold) + ảnh bổ sung; KHÔNG còn validation thật.
        # Giữ 1000 ảnh fold đang chọn chỉ để theo dõi (đã nằm trong train → số liệu lạc quan, KHÔNG dùng để chọn gì).
        tr_df = pd.concat([tr_df, va_df], ignore_index=True)
        va_df = va_df.sample(min(len(va_df), 1000), random_state=0).reset_index(drop=True)
        assert tcfg.get("select_last"), "data.train_all cần train.select_last: true (không có val để chọn epoch)"
    if dcfg.get("debug_limit"):
        tr_df = tr_df.sample(min(len(tr_df), dcfg["debug_limit"]), random_state=0)
        va_df = va_df.sample(min(len(va_df), dcfg["debug_limit"]), random_state=0)
    print(f"[data] {root} | train {len(tr_df)} | val {len(va_df)} | device {device}"
          f"{' ' + torch.cuda.get_device_name(device) if device.type == 'cuda' else ''}")

    # Distillation: file CSV (image_id, p_<lớp>) chứa xác suất của mô hình thầy trên chính ảnh train của fold này
    soft = None
    if tcfg.get("kd_w", 0) > 0:
        tpath = Path(tcfg["kd_teacher"])
        if not tpath.is_absolute():
            tpath = ROOT / tpath
        tdf = pd.read_csv(tpath).set_index("image_id")[[f"p_{c}" for c in CLASSES]]
        soft = tdf.reindex(tr_df["image_id"]).values
        miss = np.isnan(soft).any(1)
        assert miss.mean() < 0.01, f"thầy thiếu {miss.sum()} ảnh train — sai fold?"
        soft[miss] = np.eye(len(CLASSES))[tr_df["label"].values[miss]]
        print(f"[kd] thầy {tpath.name} | kd_w {tcfg['kd_w']} | T {tcfg.get('kd_T', 2.0)}")

    def build_data(img_size):
        d = {**dcfg, "img_size": img_size}
        tr = SkinDataset(tr_df, root, build_transforms(d, train=True), meta_dropout=dcfg.get("meta_dropout", 0.0),
                         soft=soft, pseudo_masks=dcfg.get("pseudo_masks"),
                         pseudo_modality=dcfg.get("pseudo_modality"))
        va = SkinDataset(va_df, root, build_transforms(d, train=False))
        return tr, va, make_loader(tr, cfg, True), make_loader(va, cfg, False)

    # ---- các giai đoạn huấn luyện (mặc định 1 giai đoạn = hành vi cũ) ----
    # Giai đoạn k>1 nạp lại best.pt rồi train tiếp với lr nhỏ hơn (mặc định ×0.2), có thể ở ảnh lớn hơn.
    stages = [dict(s) for s in (tcfg.get("stages") or [{}])]
    for i, st in enumerate(stages):
        st.setdefault("epochs", tcfg["epochs"])
        st.setdefault("lr", tcfg["lr"] if i == 0 else stages[i - 1]["lr"] * 0.2)
        st.setdefault("warmup_epochs", tcfg["warmup_epochs"] if i == 0 else 1)
        st.setdefault("img_size", dcfg["img_size"])
        st.setdefault("from_best", i > 0)
    patience = 0 if tcfg.get("select_last") else tcfg.get("early_stop_patience", 0)  # 0 = tắt early stopping
    multi = len(stages) > 1

    model = build_model(cfg["model"], len(CLASSES)).to(device)
    mem_fmt = torch.channels_last if tcfg.get("channels_last", False) else torch.contiguous_format
    model = model.to(memory_format=mem_fmt)  # channels_last chậm ~6x trên GPU Turing (T4/RTX 3050) — mặc định tắt
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] {cfg['model']['name']} | {n_params / 1e6:.2f}M tham số"
          + (f" | {len(stages)} giai đoạn: " + ", ".join(f"{s['epochs']}ep lr {s['lr']:.1e} {s['img_size']}px"
                                                        for s in stages) if multi else ""))

    counts = np.bincount(tr_df["label"], minlength=len(CLASSES))
    KC = tuple(cfg["model"].get("kc_classes", (1, 2, 3)))
    assert not (tcfg.get("kc_w", 0) > 0 and not cfg["model"].get("kc_head")), "train.kc_w > 0 cần model.kc_head: true"
    criterion = MultiTaskLoss(
        ClassificationLoss(counts, tcfg["loss"], tcfg.get("la_tau", 1.0), tcfg.get("label_smoothing", 0.0)),
        seg_w=tcfg.get("seg_w", 0.5), align_w=tcfg.get("align_w", 0.2),
        kd_w=tcfg.get("kd_w", 0.0), kd_T=tcfg.get("kd_T", 2.0),
        # head phụ BCC/SCC/AK (model.kc_head): LA theo tỉ lệ 3 lớp trong nhóm, cùng tau/smoothing
        kc_loss=ClassificationLoss(counts[list(KC)], tcfg["loss"], tcfg.get("la_tau", 1.0),
                                   tcfg.get("label_smoothing", 0.0)) if tcfg.get("kc_w", 0) > 0 else None,
        kc_w=tcfg.get("kc_w", 0.0), kc_classes=KC).to(device)

    def make_optim(st, steps_per_epoch):
        decay, no_decay = [], []
        for p in model.parameters():
            (no_decay if p.ndim <= 1 else decay).append(p)  # không weight-decay bias/BN
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": tcfg["weight_decay"]},
                                 {"params": no_decay, "weight_decay": 0.0}], lr=st["lr"])
        sch = torch.optim.lr_scheduler.LambdaLR(
            opt, warmup_cosine(steps_per_epoch * st["epochs"], steps_per_epoch * st["warmup_epochs"]))
        return opt, sch

    best, history, start_stage, start_ep, no_improve, resumed, ck = -1.0, [], 0, 0, 0, False, None
    ckpt_path = out_dir / "last.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        best, history = ck["best"], ck["history"]
        start_stage = ck.get("stage", 0)
        if ck.get("stage_done"):
            start_stage += 1
        else:
            resumed, start_ep, no_improve = True, ck.get("epoch_in_stage", ck["epoch"]) + 1, ck.get("no_improve", 0)
        print(f"[resume] best bacc {best:.4f} | " + (f"giai đoạn {start_stage + 1}, epoch {start_ep + 1}"
              if start_stage < len(stages) else "đã train xong mọi giai đoạn → chỉ đánh giá lại"))
    elif tcfg.get("init_from"):
        r = model.load_state_dict(torch.load(tcfg["init_from"], map_location=device, weights_only=False)["model"],
                                  strict=False)
        print(f"[init] nạp trọng số từ {tcfg['init_from']} (thiếu {len(r.missing_keys)} khóa)")

    t_start = time.time()
    budget_s = tcfg.get("time_budget_h", 1e9) * 3600
    cur_size, train_dl = None, None
    for si in range(start_stage, len(stages)):
        st = stages[si]
        resuming = resumed and si == start_stage
        if st["img_size"] != cur_size:
            train_ds, val_ds, train_dl, val_dl = build_data(st["img_size"])
            cur_size = st["img_size"]
        if not resuming and st["from_best"] and (out_dir / "best.pt").exists():
            bk = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
            model.load_state_dict(bk["model"])
            print(f"[giai đoạn {si + 1}] bắt đầu từ checkpoint tốt nhất (epoch {bk['epoch'] + 1}, "
                  f"bacc {bk['metrics']['bacc']:.4f}) | lr {st['lr']:.1e} | {st['img_size']}px")
        optimizer, scheduler = make_optim(st, len(train_dl))
        scaler = torch.amp.GradScaler(enabled=tcfg["amp"] and device.type == "cuda")
        ema = EMA(model, tcfg["ema_decay"]) if tcfg.get("ema_decay") else None
        ep0, ni = 0, 0
        if resuming:
            optimizer.load_state_dict(ck["optimizer"])
            scheduler.load_state_dict(ck["scheduler"])
            scaler.load_state_dict(ck["scaler"])
            if ema is not None and ck.get("ema"):
                ema.load_state_dict(ck["ema"])
            ep0, ni = start_ep, no_improve

        for ep in range(ep0, st["epochs"]):
            t0 = time.time()
            ecfg = {**tcfg, "mix_p": st.get("mix_p", tcfg.get("mix_p", 0.0)),  # tắt trộn ảnh ở giai đoạn cuối được
                    "micro_batches": st.get("micro_batches", tcfg.get("micro_batches", 1))}  # tích lũy gradient
            loss = train_one_epoch(model, train_dl, criterion, optimizer, scheduler, scaler, ema, device, ecfg, mem_fmt)
            eval_model = ema.module if ema is not None else model
            probs, labels, mod, _ = predict(eval_model, val_dl, device, tcfg["amp"], mem_fmt)
            m = compute_metrics(probs, labels, mod)
            g = len(history)  # chỉ số epoch toàn cục
            row = {"epoch": g, "stage": si + 1, "epoch_in_stage": ep, "lr": scheduler.get_last_lr()[0],
                   "img_size": st["img_size"], "train_loss": loss,
                   **{k: v for k, v in m.items() if k != "confusion"}, "time_s": time.time() - t0}
            history.append(row)
            is_best = m["bacc"] > best or bool(tcfg.get("select_last"))  # select_last: luôn lấy epoch cuối
            if is_best:
                best, ni = m["bacc"], 0
                torch.save({"model": eval_model.state_dict(), "cfg": cfg, "epoch": g, "stage": si + 1,
                            "metrics": m}, out_dir / "best.pt")
            else:
                ni += 1
            tag = f" s{si + 1}" if multi else ""
            print(f"[ep {ep + 1:3d}/{st['epochs']}{tag}] loss {loss:.4f} | {fmt(m)} | "
                  f"{row['time_s']:.0f}s{' *' if is_best else ''}")

            pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
            # chỉ cho dừng sớm khi đã qua phần lớn lịch lr: cosine giữ lr cao ở nửa đầu nên val đi ngang rồi
            # mới tăng mạnh lúc lr giảm (E4: patience 10 cắt e4_dn_noaux ở epoch 18 trong khi DermNet đạt đỉnh epoch 51)
            stop = patience and ni >= patience and (ep + 1) >= tcfg.get("early_stop_start", 0.7) * st["epochs"]
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                        "ema": ema.state_dict() if ema is not None else None,
                        "epoch": g, "stage": si, "epoch_in_stage": ep, "no_improve": ni,
                        "stage_done": bool(stop) or ep + 1 == st["epochs"],
                        "best": best, "history": history}, ckpt_path)
            if stop:
                print(f"[early stop] {ni} epoch liền không cải thiện — kết thúc giai đoạn {si + 1}")
                break
            elapsed = time.time() - t_start
            if elapsed + 1.5 * row["time_s"] > budget_s:
                print(f"[budget] hết thời gian ({elapsed / 3600:.2f}h) — dừng, chạy lại để resume")
                return

    # Kết quả cuối: dự đoán val bằng best checkpoint (out-of-fold) để dùng cho ensemble/phân tích
    best_ck = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    size = stages[best_ck.get("stage", 1) - 1]["img_size"]
    if cur_size != size:  # đánh giá ở đúng độ phân giải của checkpoint tốt nhất
        train_ds, val_ds, train_dl, val_dl = build_data(size)
    ck = best_ck
    model.load_state_dict(ck["model"])
    probs, labels, mod, idx = predict(model, val_dl, device, tcfg["amp"], mem_fmt)
    m = compute_metrics(probs, labels, mod)
    oof = val_ds.df.iloc[idx][["image_id", "label", "modality"]].reset_index(drop=True)
    oof[[f"p_{c}" for c in CLASSES]] = probs
    oof.to_csv(out_dir / "oof_val.csv", index=False)
    json.dump({"best_epoch": ck["epoch"], "params_M": n_params / 1e6, **m},
              open(out_dir / "summary.json", "w"), indent=2)
    print(f"[done] best epoch {ck['epoch'] + 1} | {fmt(m)}")
    print("recall theo lớp: " + " ".join(f"{c} {m['recall_' + c]:.2f}" for c in CLASSES))


if __name__ == "__main__":
    main()
