# Web Demo 4 Mô Hình — Phân Loại Tổn Thương Da (8 Lớp, Train Từ Đầu)

Ứng dụng web Flask gọn nhẹ (chạy mượt trên CPU, không cần GPU) cho phép tải ảnh tổn thương da + nhập thông tin lâm sàng (metadata) và chạy so sánh trực tiếp **cả 4 mô hình của nhóm + Ensemble**:

| Mô hình | Kiến trúc | Kích thước ảnh | Tham số | Checkpoint |
|---|---|---:|---:|---|
| **Clin-MobileViT-S** | Hybrid CNN–ViT + `[CLIN]` Prompt Token | 192×192 | 5.18M | `checkpoints/clin_mobilevit_s_ablation2_s42_fold0.pth` |
| **DermNet** | ResNet-18 + Multi-scale + AttnPool + SegHead | 448×448 | 11.36M | `checkpoints/dermnet_e16_s42_448.pt` |
| **LG-EffNet E** | EfficientNet-B2 + Mid SegHead | 448×448 | 7.77M | `checkpoints/lgeffnet_e_s42_448.pt` |
| **HMV-DenseNet-121** | DenseNet-121 + ColorStem + StatGate + LesionPool | 192×192 | 8.75M | `checkpoints/hmv_densenet_cv2f4_s42_192.pt` |

## Cài đặt & Chạy trên máy mới

```bash
# 1. Cài thư viện (Python 3.10+)
pip install -r requirements.txt

# 2. Chạy web demo (nạp + làm nóng cả 4 mô hình lúc khởi động)
python app.py
# hoặc cho máy khác cùng Wi-Fi mở được:  python app.py --lan
```

Sau khi hiện dòng `Ready! Open http://127.0.0.1:5000 in your browser.`, mở trình duyệt và truy cập **http://127.0.0.1:5000**.

## Ghi chú
- Không cần tải bộ dữ liệu `dermnet_dataset_384_v1` vẫn chạy demo bằng cách tải ảnh bất kỳ từ máy lên.
- Nếu muốn bật thêm nút **"🎲 Lấy ảnh mẫu (Val Fold 0)"**, chỉ cần giải nén thư mục `dermnet_dataset_384_v1` đặt ngay bên trong thư mục này (hoặc cùng cấp với thư mục này).
- Ứng dụng phục vụ mục đích demo nghiên cứu học thuật, không thay thế chẩn đoán y khoa.

## Tính năng
- **Thư viện 24 ảnh mẫu** (3 ảnh/lớp, lấy từ **tập test**: chỉ tập này là chưa mô hình nào được train. Val fold 0 nằm trong tập train của HMV-DenseNet nên không dùng) có sẵn trong `samples/`: bấm là chạy, metadata thật được điền tự động, có nhãn thật để so ✓/✗.
- Kéo thả, chọn file hoặc **dán ảnh (Ctrl+V)**; tự xoay đúng chiều ảnh điện thoại (EXIF).
- **Đồng thuận k/4 mô hình**, 4 thẻ mô hình cạnh nhau, chuyển đồng loạt **Ảnh gốc / Vùng tổn thương / Grad-CAM** (phím 1-2-3).
- **Bảng xác suất 8 lớp × 4 mô hình** dạng heatmap; cột trung bình chỉ để tham khảo.
- Phím **Enter** để chạy; TTA×8 mặc định TẮT (khớp cách đánh giá test).
- DermNet / LG-EffNet: tiền xử lý giống hệt `scripts/test_final.py` (Shades of Gray trên ảnh đầy đủ → resize 448), đã kiểm tra lệch tensor < 1e-6.
- Tab **Kết quả test**: bảng BAcc/Acc/F1/AUC của 4 mô hình, recall từng lớp, ma trận nhầm lẫn, kiểm định bootstrap.
  Cập nhật số liệu: `python eval_4models.py --split test --confirm-test` → `python eval_fair_calib.py` → `python build_results.py`.
- Ô **Nguy cơ ác tính** (MEL + BCC + SCC) kèm cảnh báo khi nguy cơ cao hoặc các mô hình không thống nhất.
