"""Tạo nhãn mềm của mô hình thầy cho distillation (born-again): thầy = mô hình cuối của CÙNG fold,
dự đoán trên chính ảnh TRAIN của fold đó → không rò rỉ validation/test, không dùng dữ liệu ngoài.

  python scripts/make_teacher.py --ckpt experiments/final/final-f0/experiments/final_dn_fold0/best.pt --fold 0
  → teachers/final_dn_fold0.csv (image_id, p_MEL, ..., p_VASC)
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from dermnet.constants import CLASSES  # noqa: E402
from dermnet.data.dataset import SkinDataset, find_data_root, load_split  # noqa: E402
from dermnet.data.transforms import build_transforms  # noqa: E402
from dermnet.models import build_model  # noqa: E402
from evaluate import predict  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tta", action="store_true", help="trung bình 8 phép lật/xoay (chậm hơn 8 lần)")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    assert cfg["data"]["fold"] == args.fold, f"checkpoint thuộc fold {cfg['data']['fold']}, không phải {args.fold}"
    stages = cfg["train"].get("stages") or [{}]
    size = stages[ck.get("stage", 1) - 1].get("img_size") or cfg["data"]["img_size"]
    model = build_model(cfg["model"], len(CLASSES)).to(device)
    model.load_state_dict(ck["model"])
    root = find_data_root("auto", cfg["data"].get("variant", "384"))
    tr, _, _ = load_split(root, args.fold)
    ds = SkinDataset(tr, root, build_transforms({**cfg["data"], "img_size": size}, train=False))
    dl = DataLoader(ds, batch_size=64, num_workers=4)
    probs = predict(model, dl, device, tta=args.tta, drop_meta=False)
    out = Path(args.out or ROOT / "teachers" / f"{cfg['name']}_fold{args.fold}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df = tr[["image_id"]].copy()
    df[[f"p_{c}" for c in CLASSES]] = probs.round(5)
    df.to_csv(out, index=False)
    acc = (probs.argmax(1) == tr["label"].values).mean()
    conf = probs.max(1).mean()
    print(f"{out} | {len(df)} ảnh train | {size}px | acc trên train {acc:.3f} | độ tự tin TB {conf:.3f}")


if __name__ == "__main__":
    main()
