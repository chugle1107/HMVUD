"""E20 — tạo PSEUDO-MASK cho ảnh TRAIN chưa có mask (ảnh gốc fold ≠ 0 + toàn bộ ảnh bổ sung extra/extra_e13)
bằng nhánh phân vùng của LG-EffNet E (mô hình thầy, train trên đúng fold 0). KHÔNG tạo cho val fold 0 / test.

  python scripts/make_pseudo_masks.py --ckpt experiments/e18/e18es42/experiments/e18_e_fold0/best.pt

Ghi: <root>/masks_pseudo/<id>.png (nhị phân p > 0.5, cùng kích thước ảnh đã tiền xử lý) + masks_pseudo.csv (diện tích).
Lọc chốt trước: bỏ ảnh có diện tích mask (p > 0.5) < 1% hoặc > 90% ảnh (không đáng tin) → giữ "không có mask".
Chất lượng: báo Dice trên ảnh val fold 0 CÓ mask thật (chỉ để báo cáo, không dùng để chọn gì).
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dermnet.data.dataset import find_data_root, load_split  # noqa: E402
from dermnet.data.transforms import build_transforms  # noqa: E402
from dermnet.models import build_model  # noqa: E402

MIN_AREA, MAX_AREA = 0.01, 0.90


class Imgs(Dataset):
    def __init__(self, ids, root, tf):
        self.ids, self.root, self.tf = list(ids), Path(root), tf

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(str(self.root / "images" / f"{self.ids[i]}.jpg")), cv2.COLOR_BGR2RGB)
        return self.tf(image=img)["image"], i, img.shape[0], img.shape[1]


@torch.no_grad()
def run(model, ids, root, tf, dev, batch, on_mask):
    dl = DataLoader(Imgs(ids, root, tf), batch_size=batch, num_workers=6)
    for x, idx, h, w in dl:
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            s = model(x.to(dev))["seg_logits"].float()
        for k in range(len(idx)):
            p = torch.sigmoid(F.interpolate(s[k:k + 1], size=(int(h[k]), int(w[k])), mode="bilinear",
                                            align_corners=False))[0, 0].cpu().numpy()
            on_mask(ids[int(idx[k])], p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--variant", default="384")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default="masks_pseudo")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ROOT / a.ckpt, map_location=dev, weights_only=False)
    cfg = ck["cfg"]
    fold, extra = cfg["data"]["fold"], cfg["data"].get("extra", False)
    size = (cfg["train"].get("stages") or [{}])[ck.get("stage", 1) - 1].get("img_size") or cfg["data"]["img_size"]
    m = build_model(cfg["model"], 8).to(dev).eval()
    m.load_state_dict(ck["model"])
    root = find_data_root("auto", a.variant)
    tf = build_transforms({**cfg["data"], "img_size": size}, train=False)
    tr, va, _ = load_split(root, fold, extra=extra)
    print(f"thầy: {a.ckpt} | {size}px | fold {fold} | root {root}")

    # 1) chất lượng: Dice trên val fold 0 có mask thật
    dices = []

    def dice(i, p):
        g = cv2.imread(str(root / "masks" / f"{i}.png"), cv2.IMREAD_GRAYSCALE) > 127
        b = p > 0.5
        dices.append(2 * (b & g).sum() / (b.sum() + g.sum() + 1e-6))

    run(m, va[va.has_mask].image_id.values, root, tf, dev, a.batch, dice)
    print(f"Dice val fold {fold} (ảnh có mask thật, n={len(dices)}): TB {np.mean(dices):.3f} | trung vị {np.median(dices):.3f}")

    # 2) pseudo-mask cho ảnh train chưa có mask
    out = root / a.out
    out.mkdir(exist_ok=True)
    rows = []

    def save(i, p):
        area = float((p > 0.5).mean())
        keep = MIN_AREA <= area <= MAX_AREA
        if keep:
            cv2.imwrite(str(out / f"{i}.png"), ((p > 0.5) * 255).astype(np.uint8))  # nhị phân → file nhỏ
        rows.append((i, area, keep))

    ids = tr[~tr.has_mask].image_id.values
    assert not set(ids) & set(va.image_id) and not set(ids) & set(load_split(root, fold)[2].image_id)
    run(m, ids, root, tf, dev, a.batch, save)
    r = pd.DataFrame(rows, columns=["image_id", "area", "kept"])
    r.to_csv(root / f"{a.out}.csv", index=False)
    print(f"pseudo-mask: {r.kept.sum()}/{len(r)} giữ (lọc diện tích {MIN_AREA:.0%}–{MAX_AREA:.0%}) → {out}")
    print(f"mask train: thật {int(tr.has_mask.sum())} + giả {int(r.kept.sum())} / {len(tr)} ảnh")


if __name__ == "__main__":
    main()
