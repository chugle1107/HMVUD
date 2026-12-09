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

# 2. Chạy web demo
python app.py
```

Sau khi hiện dòng `Ready! Open http://127.0.0.1:5000 in your browser.`, mở trình duyệt và truy cập **http://127.0.0.1:5000**.

## Ghi chú
- Không cần tải bộ dữ liệu `dermnet_dataset_384_v1` vẫn chạy demo bằng cách tải ảnh bất kỳ từ máy lên.
- Nếu muốn bật thêm nút **"🎲 Lấy ảnh mẫu (Val Fold 0)"**, chỉ cần giải nén thư mục `dermnet_dataset_384_v1` đặt ngay bên trong thư mục này (hoặc cùng cấp với thư mục này).
- Ứng dụng phục vụ mục đích demo nghiên cứu học thuật, không thay thế chẩn đoán y khoa.
