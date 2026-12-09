"""Đánh giá mô hình cuối: ensemble nhiều checkpoint + TTA (8 phép lật/xoay), xuất số liệu & hình cho báo cáo.

  # chạy thử trên VALIDATION (không đụng tập test):
  python scripts/evaluate.py --ckpts experiments/aws/e7spot/experiments/e7_dn_final_fold0/best.pt --split val --fold 0 --out reports/eval_dryrun
  # ĐÁNH GIÁ CUỐI trên TEST — chỉ chạy MỘT LẦN khi đã chốt mô hình:
  python scripts/evaluate.py --ckpts experiments/final/f*/experiments/final_dn_fold*/best.pt --split test --out reports/test_final

Kết quả: <out>/metrics.json, predictions.csv, confusion.png, summary.md
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dermnet.constants import CLASSES, CLASS_NAMES_VI, RISK_GROUP  # noqa: E402
from dermnet.data.dataset import SkinDataset, find_data_root, load_split  # noqa: E402
from dermnet.data.meta import drop_metadata  # noqa: E402
from dermnet.data.transforms import build_transforms  # noqa: E402
from dermnet.models import build_model  # noqa: E402
from dermnet.training.metrics import compute_metrics  # noqa: E402

DIHEDRAL = [(k, f) for f in (False, True) for k in range(4)]  # 4 góc xoay × có/không lật = 8 phép


@torch.no_grad()
def predict(model, loader, device, tta: bool, drop_meta: bool):
    model.eval()
    out = []
    for b in loader:
        x = b["image"].to(device)
        meta = b["meta"].numpy()
        if drop_meta:
            meta = np.stack([drop_metadata(v) for v in meta])
        meta = torch.from_numpy(meta).to(device)
        probs = 0
        ops = DIHEDRAL if tta else [(0, False)]
        for k, f in ops:
            xi = torch.rot90(x, k, dims=(2, 3))
            if f:
                xi = torch.flip(xi, dims=(3,))
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(xi, meta)["logits"]
            probs = probs + torch.softmax(logits.float(), 1)
        out.append((probs / len(ops)).cpu())
    return torch.cat(out).numpy()


def summarize(name, probs, labels, modality):
    m = compute_metrics(probs, labels, modality)
    mal = np.isin(labels, [CLASSES.index(c) for c in CLASSES if RISK_GROUP[c] == "malignant"])
    p_mal = probs[:, [CLASSES.index(c) for c in CLASSES if RISK_GROUP[c] == "malignant"]].sum(1)
    m["auc_malignant_vs_rest"] = float(roc_auc_score(mal, p_mal)) if mal.any() and (~mal).any() else float("nan")
    pred = probs.argmax(1)
    m["malignant_missed_as_benign"] = float(np.isin(pred[mal], [CLASSES.index(c) for c in CLASSES
                                                                if RISK_GROUP[c] == "benign"]).mean())
    m["name"] = name
    return m


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--fold", type=int, default=0, help="fold dùng làm val khi --split val")
    ap.add_argument("--variant", default="384")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--scales", default="1.0",
                    help="TTA đa tỉ lệ: các hệ số nhân độ phân giải của checkpoint, vd '1.0,1.167' (384→448). "
                         "Mỗi tỉ lệ × 8 phép lật/xoay, lấy trung bình xác suất.")
    args = ap.parse_args()
    scales = [float(s) for s in args.scales.split(",")]

    paths = sorted({p for c in args.ckpts for p in glob.glob(c)})
    assert paths, "Không tìm thấy checkpoint"
    if args.split == "test":
        print("⚠ ĐÁNH GIÁ TRÊN TẬP TEST — chỉ nên chạy một lần với mô hình đã chốt.")
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = find_data_root("auto", args.variant)
    _, va, te = load_split(root, args.fold)
    df = te if args.split == "test" else va
    print(f"[data] {args.split}: {len(df)} ảnh | {len(paths)} checkpoint | {device}")

    per_model, per_model_tta, per_model_nometa = [], [], []
    for p in paths:
        ck = torch.load(p, map_location=device, weights_only=False)
        cfg = ck["cfg"]
        stages = cfg["train"].get("stages") or [{}]
        size = (stages[ck.get("stage", 1) - 1].get("img_size") or cfg["data"]["img_size"])
        model = build_model(cfg["model"], len(CLASSES)).to(device)
        model.load_state_dict(ck["model"])
        def loader(sz):
            ds_ = SkinDataset(df, root, build_transforms({**cfg["data"], "img_size": sz}, train=False))
            return ds_, DataLoader(ds_, batch_size=args.batch, num_workers=0)
        ds, dl = loader(size)
        per_model.append(predict(model, dl, device, tta=False, drop_meta=False))
        tta_probs, sizes = [], []
        for s in scales:
            sz = int(round(size * s / 32) * 32)  # bội của 32 cho khớp stride của mạng
            sizes.append(sz)
            tta_probs.append(predict(model, dl if sz == size else loader(sz)[1], device, tta=True, drop_meta=False))
        per_model_tta.append(np.mean(tta_probs, 0))
        per_model_nometa.append(predict(model, dl, device, tta=True, drop_meta=True))  # chỉ tỉ lệ gốc
        print(f"  ✓ {p} ({size}px, TTA ở {sizes})")
        labels, modality = ds.labels, ds.modality

    results = []
    for i, p in enumerate(paths):
        results.append(summarize(f"model {i} (không TTA)", per_model[i], labels, modality))
        results.append(summarize(f"model {i} + TTA", per_model_tta[i], labels, modality))
    ens = np.mean(per_model_tta, 0)
    results.append(summarize("ENSEMBLE + TTA", ens, labels, modality))
    results.append(summarize("ENSEMBLE + TTA, KHÔNG metadata", np.mean(per_model_nometa, 0), labels, modality))
    results.append(summarize("ENSEMBLE không TTA", np.mean(per_model, 0), labels, modality))

    json.dump(results, open(out / "metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    pred_df = df[["image_id", "label", "label_name", "modality"]].reset_index(drop=True)
    pred_df[[f"p_{c}" for c in CLASSES]] = ens
    pred_df["pred"] = [CLASSES[i] for i in ens.argmax(1)]
    pred_df.to_csv(out / "predictions.csv", index=False)

    keys = ["bacc", "bacc_dermoscopy", "bacc_clinical", "f1_macro", "precision_macro", "auc_macro",
            "auc_malignant_vs_rest", "malignant_missed_as_benign", "acc"]
    table = pd.DataFrame([{**{"cấu hình": r["name"]}, **{k: round(r[k], 4) for k in keys}} for r in results])
    best = results[-3]
    rec = pd.DataFrame({"lớp": CLASSES, "tên": [CLASS_NAMES_VI[c] for c in CLASSES],
                        "recall": [round(best[f"recall_{c}"], 3) for c in CLASSES],
                        "precision": [round(best[f"precision_{c}"], 3) for c in CLASSES]})
    md = (f"# Đánh giá ({args.split}, {len(df)} ảnh, {len(paths)} mô hình, TTA tỉ lệ {scales})\n\n" + table.to_markdown(index=False)
          + "\n\n## Từng lớp (ENSEMBLE + TTA)\n\n" + rec.to_markdown(index=False) + "\n")
    (out / "summary.md").write_text(md, encoding="utf-8")
    print(md)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.array(best["confusion"], dtype=float)
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cmn[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thực tế")
    ax.set_title(f"Ma trận nhầm lẫn — {args.split} (ensemble + TTA), bacc {best['bacc']:.3f}")
    plt.tight_layout()
    plt.savefig(out / "confusion.png", dpi=120)
    print(f"Đã lưu: {out}")


if __name__ == "__main__":
    main()
