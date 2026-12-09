# Nhận diện và phân loại tổn thương da từ hình ảnh

Mô hình tự thiết kế, huấn luyện từ đầu (không pretrain, không fine-tune).
Dataset chính: ISIC 2019 (25.331 ảnh, 8 lớp), chia theo `lesion_id`.

## Cấu trúc

```
configs/            cấu hình thí nghiệm (yaml)
data/               -> C:\Users\ADMIN\Downloads\ISIC_data (junction)
  raw/              dữ liệu gốc tải về
  processed/        ảnh đã resize 384px, mask, file chia fold
src/dermnet/
  models/           kiến trúc (LesionBlock, decoder, pooling, FiLM)
  data/             Dataset, augmentation, sampler
  training/         vòng lặp train/eval, loss, metric
  utils/            tiện ích chung
scripts/            tiền xử lý, train, đánh giá (chạy dòng lệnh)
notebooks/eda/      khám phá dữ liệu
notebooks/kaggle/   notebook chạy trên Kaggle GPU
kaggle/kernels/     metadata để đẩy notebook bằng kaggle CLI
experiments/        checkpoint, log, kết quả (không commit)
reports/            hình ảnh, bảng ablation, báo cáo
app/                demo web
tests/              kiểm thử
docs/               ghi chú thiết kế, quyết định
```

## Chạy

```
python scripts/preprocess.py                       # tiền xử lý (1 lần)
python scripts/train.py --config configs/baseline_resnet18.yaml train.epochs=2 data.debug_limit=256   # chạy thử local
python scripts/kaggle_push.py --exp baseline_simplecnn baseline_resnet18 --slug dermnet-baselines  # train trên Kaggle
python -m kaggle kernels status tnthongvn95/dermnet-baselines
python scripts/kaggle_pull.py --slug dermnet-baselines   # tải kết quả về experiments/kaggle/
```

## Môi trường

Dùng Python hệ thống (3.13) đã có sẵn PyTorch 2.8.0 + CUDA 12.6 (RTX 3050 Laptop 4GB).
Thiếu thư viện thì cài: `python -m pip install -r requirements.txt`
