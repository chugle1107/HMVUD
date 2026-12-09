"""Chuẩn bị thư mục để train.py chạy THÊM giai đoạn tiếp theo (vd giai đoạn 3 ở 384px, giai đoạn 4 ở 448px)
từ một lượt đã train xong (config mới = config cũ + 1 giai đoạn).

Sao chép best.pt + history.csv của lượt cũ sang thư mục mới, rồi tạo last.pt đánh dấu "giai đoạn 2 đã xong"
→ train.py resume, bỏ qua giai đoạn 1–2, vào thẳng giai đoạn 3; giai đoạn 3 nạp best.pt (from_best) như lượt
e9_hires chạy liền 3 giai đoạn. best.pt vẫn là checkpoint tốt nhất qua CẢ 3 giai đoạn (giống e9_hires).
Không cần last.pt gốc (lượt final đẩy lên Kaggle không kèm last.pt; máy f4 đã mất).

  python scripts/prep_stage3.py <thư-mục-lượt-cũ> <thư-mục-mới>
"""
import shutil
import sys
from pathlib import Path

import pandas as pd
import torch

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
if (dst / "last.pt").exists():
    print(f"{dst}/last.pt đã có → giữ nguyên (đang resume giai đoạn 3)")
    sys.exit(0)
dst.mkdir(parents=True, exist_ok=True)
shutil.copy2(src / "best.pt", dst / "best.pt")
shutil.copy2(src / "history.csv", dst / "history.csv")
bk = torch.load(dst / "best.pt", map_location="cpu", weights_only=False)
hist = pd.read_csv(dst / "history.csv")
n_done = int(hist["stage"].max())  # số giai đoạn lượt cũ đã train xong (2 → chạy giai đoạn 3, 3 → giai đoạn 4, ...)
best = float(bk["metrics"]["bacc"])
# best.pt = epoch có bacc cao nhất, hoặc = epoch CUỐI khi train bản cuối (train.select_last, không có validation thật)
assert abs(best - hist["bacc"].max()) < 1e-6 or abs(best - hist["bacc"].iloc[-1]) < 1e-6, "best.pt không khớp history"
torch.save({"model": bk["model"], "epoch": int(hist["epoch"].max()), "stage": n_done - 1, "stage_done": True,
            "best": best, "history": hist.to_dict("records")}, dst / "last.pt")
print(f"{src.name} → {dst} | best bacc {best:.4f} (giai đoạn {bk.get('stage')}, epoch {bk['epoch'] + 1}) "
      f"| {len(hist)} epoch lịch sử, đã xong {n_done} giai đoạn")
