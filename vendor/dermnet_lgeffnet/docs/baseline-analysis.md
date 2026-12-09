# Phân tích baseline (fold 0, Kaggle T4, 100 epoch) — 2026-11-22

| Mô hình | Tham số | Bacc | Bacc dermoscopy | Bacc điện thoại | F1 macro | AUC | Epoch tốt nhất |
|---|---|---|---|---|---|---|---|
| SimpleCNN | 1.18M | 0.625 | 0.620 | 0.375 | 0.443 | 0.913 | 87 |
| ResNet-18 (từ đầu) | 11.2M | 0.637 | 0.628 | 0.492 | 0.476 | 0.902 | 60 |

Công thức chung: logit-adjusted CE (tau=1), label smoothing 0.1, AdamW, cosine, EMA, augmentation xoay/lật/màu, Shades of Gray, 256px.
Lưu ý: epoch tốt nhất được chọn trên chính fold val → số liệu hơi lạc quan; tập test chưa mở.

## Phát hiện

1. **Học tắt theo góc đen (shortcut) — đã xác nhận.**
   Tỉ lệ ảnh dermoscopy có góc tối khác hẳn giữa các lớp: NV 12% vs AK 50%, BCC 43%, MEL 35%.
   Recall NV trên ảnh có góc đen chỉ 0.21 (SimpleCNN) / 0.31 (ResNet-18), so với 0.57 / 0.65 trên ảnh không góc đen
   → mô hình dùng "có viền đen" như bằng chứng "không phải nốt ruồi lành".
2. **Logit adjustment tau=1 bù quá tay cho lớp hiếm.**
   DF chiếm 1% dữ liệu nhưng bị dự đoán 13–20% số lần (24% NV và 20% MEL bị đoán thành DF ở SimpleCNN).
   Giảm mức bù (tương đương tau≈0.75) đưa tỉ lệ đoán DF về 3–5%, recall NV 0.51→0.76, recall MEL tăng, DF vẫn ~0.8
   (thử hậu kỳ trên chính val — chỉ để chẩn đoán).
3. **ResNet-18 overfit, SimpleCNN underfit.** ResNet-18 đạt đỉnh epoch 60 rồi giảm (0.637→0.585) trong khi train loss tiếp tục giảm;
   SimpleCNN vẫn tăng đến epoch 100. Độ tự tin trung bình thấp (~0.44).
4. **Ảnh điện thoại kém:** recall NV điện thoại 0.10–0.33, MEL 0–0.33 (chỉ ~7 ảnh MEL điện thoại trong val → rất nhiễu).
5. **Nhầm lẫn có ý nghĩa lâm sàng:** BCC↔SCC↔AK (nhóm tế bào sừng) và MEL↔NV↔BKL (sắc tố). MEL→NV 9–13% là lỗi nguy hiểm nhất.
6. AUC ác tính (MEL+BCC+SCC) vs lành ≈ 0.865 → đủ dùng cho đầu ra "mức nguy cơ".

7. **Tốc độ:** ~170 s/epoch trên Kaggle. Đo lại sau đó (22/11): `channels_last` làm ResNet-18 chậm ~6× trên GPU Turing
   (RTX 3050: 67 vs 421 ảnh/s; T4 cùng kiến trúc) → baseline nhiều khả năng bị giới hạn bởi GPU chứ không chỉ CPU.
   Đã tắt mặc định; thêm bản dữ liệu 288×288 để giảm tải giải mã ảnh.

## Hệ quả cho thiết kế
- Augmentation viền tối/vignette ngẫu nhiên + attention theo mask (chống shortcut góc đen).
- Tau là siêu tham số (thử 0.5 / 0.75 / 1.0); báo cáo thêm F1 macro & tỉ lệ dự đoán từng lớp.
- Mô hình chính cỡ giữa (5–8M) + stochastic depth; lịch huấn luyện đủ dài.
- Nhánh metadata (triệu chứng PAD: chảy máu, lớn lên, thay đổi…) và cân bằng lấy mẫu theo miền ảnh cho ảnh điện thoại.
- Khối đa tỉ lệ cho kết cấu mịn (BCC/SCC/AK, MEL/NV).
