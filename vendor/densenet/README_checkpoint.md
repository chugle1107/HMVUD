# Checkpoint HMV-DenseNet-121

| File | Nguồn gốc | Ghi chú |
|---|---|---|
| `hmv_densenet_cv2f4_s42_192.pt` | `runs_kaggle/hmvud-cv2/runs/hmv_dn121_80/f4_s42/best.pt` | HMV-DenseNet-121, 80 epoch, fold 4, seed 42, ảnh 192 px. bacc validation 0,717 (cao nhất trong 10 lượt train). 35,5 MB |

- Đây là **1 mô hình đơn**. Kết quả test 0,740 trong README là ensemble 10 mô hình (2 seed × 5 fold), nên 1 checkpoint này không tái tạo được con số đó; dùng nó cho demo / suy luận một mô hình.
- Nạp bằng `load_checkpoint_model()` trong `01_mo_hinh/models.py`, config `04_cau_hinh_mo_hinh_cuoi/hmv_dn121_80.yaml` (kế thừa `base.yaml`).
