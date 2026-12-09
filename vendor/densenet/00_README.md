# DoAn_PhanLoaiTonThuongDa_DenseNet

Đồ án **DenseNet-121 (gốc) vs HMV-DenseNet-121 (nhóm)**: phân loại 8 lớp tổn thương da, train từ đầu (không pretrain). Mã nguồn gốc: thư mục `hmvud`.

## Cấu trúc thư mục

| Thư mục | Nội dung |
|---|---|
| 01_mo_hinh | `models.py` (DenseNet-121, CSPDenseNet-121, HMV-DenseNet-121), `__init__.py`, tài liệu kiến trúc `DE_XUAT_KIEN_TRUC.md`, `kien_truc_hmv_densenet.md` |
| 02_du_lieu | `data.py`, `augment.py`, `preprocess.py` (Shades of Gray), `prepare_cache.py` |
| 03_huan_luyen | `train.py`, `engine.py`, `losses.py`, `metrics.py`, `utils.py`, `config.py`, script chạy Kaggle (`runner_template.py`, `kaggle_launch.py`), `collect_results.py` |
| 04_cau_hinh_mo_hinh_cuoi | `base.yaml` + config cuối: `hmv_dn121_80.yaml`, `dn121_80.yaml` (gốc), `csp_dn121_80.yaml` (đối chứng) |
| 05_danh_gia | `evaluate.py` (mở test 1 lần, bootstrap CI), `inference.py`, demo `app.py` |
| 06_ket_qua | `test_final_summary.md`, `val_tta.md`, `test_final_metrics_*.json` (4 cấu hình), script vẽ hình; `hinh/` 12 hình kiến trúc + kết quả |
| 07_nhat_ky_thi_nghiem | `experiment-log_hmv_densenet.md` (toàn bộ lượt chạy) |
| 08_checkpoint | `hmv_densenet_cv2f4_s42_192.pt` (1 mô hình tốt nhất) + `README_checkpoint.md` |
| 09_log_train | `densenet121_s42`, `hmv_densenet_s42`, `hmv_densenet_s7`, `cspdensenet121_s42`: log + history từng fold (5 fold) + `summary_5fold.json` |
| 10_log_kaggle_bo_sung | `log_kaggle_kernel_hmvud.zip`: log 16 kernel Kaggle (ablation, thử kiến trúc, CV, test) |

---

## Tổng quan (README gốc)

Phân loại **8 loại tổn thương da** (MEL, BCC, SCC, AK, NV, BKL, DF, VASC) từ ảnh soi da (dermoscopy) và ảnh chụp
thường, kèm metadata lâm sàng (tuổi, giới, vị trí, triệu chứng). Bộ dữ liệu: `dermnet_dataset_384_v1` của nhóm.

**Ràng buộc:** chỉ dùng **kiến trúc**; **không pretrain, không finetune**. Mọi mô hình được tự cài đặt trong
`hmvud/models.py` và khởi tạo ngẫu nhiên. Không dùng `torchvision.models`, `timm`, `torch.hub` hay trọng số tải về.
Đánh giá theo `METRICS.md` của nhóm: metric chính là **balanced accuracy (bacc)**, split/fold cố định, test chỉ chạy 1 lần.

## 1. Khung đề tài

| Thành phần | Nội dung |
|---|---|
| Bài toán | Phân loại 8 lớp tổn thương da, ảnh soi da + ảnh chụp thường + metadata |
| Mô hình gốc | **DenseNet-121** (Huang et al., CVPR 2017) |
| Mô hình cải tiến của nhóm | **HMV-DenseNet-121**: DenseNet gốc thay 3 bước (tách màu/kết cấu, đo độ loang lổ, so tổn thương với da xung quanh) |
| Đóng góp dữ liệu | Thu thêm dữ liệu (split `extra`, `extra_e13`) + chuẩn hóa định dạng + làm giàu bằng xoay/lật/màu |

## 2. Kiến trúc: mô hình gốc và mô hình của nhóm

![Mô hình gốc và mô hình của nhóm](https://i.postimg.cc/CxkMhNvd/arch0-goc-vs-cai-tien-don-gian.png)

### 2.1 Nói ngắn gọn

Cả hai mô hình làm cùng một việc: **nhìn ảnh da, đọc thêm thông tin bệnh nhân (tuổi, vị trí, triệu chứng…) rồi đoán
tổn thương thuộc loại nào trong 8 loại.** Mô hình của nhóm giữ nguyên "khung" của mô hình gốc và chỉ **thay 3 bước**,
để mô hình nhìn ảnh giống cách bác sĩ da liễu đọc ảnh hơn.

| Bước | Mô hình gốc: DenseNet-121 | Mô hình của nhóm: HMV-DenseNet | Vì sao đổi |
|---|---|---|---|
| Nhận ảnh | Ảnh da (soi da hoặc chụp điện thoại) | *giữ nguyên* | |
| **① Nhìn sơ bộ** | Một bộ lọc lớn quét ảnh, trộn màu và hình dạng ngay từ đầu | **Tách riêng MÀU và KẾT CẤU** ngay từ đầu | Màu là dấu hiệu quan trọng nhất: ung thư hắc tố thường nhiều màu, u mạch máu màu đỏ tím, nốt ruồi lành thường nâu đều |
| **② Trích đặc trưng** | 4 khối DenseNet chồng lên nhau | 4 khối gọn hơn (chia đôi luồng), **sau mỗi khối đo độ "loang lổ"** của màu và kết cấu | Bác sĩ nghi ung thư da khi thấy 4 dấu hiệu "ABCD": hình dạng lệch (**A**), bờ nham nhở (**B**), màu loang lổ không đều (**C**), to hơn 6 mm (**D**). Mô hình học theo dấu hiệu C: đo xem màu có đều không, rồi chú ý hơn vào chỗ loang lổ |
| **③ Tóm tắt ảnh** | Lấy trung bình cả ảnh, trộn chung tổn thương với da nền | **Tự khoanh vùng tổn thương**, rồi so bên trong với da xung quanh | Bác sĩ luôn so tổn thương với da bình thường bên cạnh. Demo hiển thị được vùng khoanh này |
| Thêm thông tin bệnh nhân | Tuổi, giới, vị trí, loại da, 6 triệu chứng | *giữ nguyên* | |
| Kết luận | 8 loại tổn thương | *giữ nguyên* | |

**Kết quả:**
- Trên tập test, độ chính xác cân bằng tăng từ **73,3% lên 74,0%**.
- Trên validation, mô hình của nhóm tốt hơn mô hình gốc ở **9/10 lần thử**.
- Mô hình chỉ lớn hơn một chút: 8,5 triệu so với 7,0 triệu tham số.

### 2.2 Chi tiết kỹ thuật (cho người đọc chuyên môn)

| | DenseNet-121 (gốc, Huang et al. 2017) | HMV-DenseNet-121 (nhóm) |
|---|---|---|
| ① Stem | Conv 7×7 stride 2 + MaxPool 3×3 → 64 kênh | **Color-Texture Stem**: Conv 1×1 (16 kênh, "màu") song song Conv 3×3 (16 kênh, "kết cấu") → nối → 2× Conv 3×3 stride 2 → 64 kênh, bỏ MaxPool |
| ② Khối đặc trưng | 4 dense block (6/12/24/16 lớp, growth 32), xen transition nén ½ | 4 khối cùng số lớp, mỗi khối **chia đôi luồng**: ½ kênh đi tắt, ½ kênh qua các dense layer rồi ghép lại (kỹ thuật cross-stage partial, Wang et al. 2020); **StatGate** sau mỗi stage: cổng kênh tính từ **trung bình + độ lệch chuẩn** mỗi kênh |
| ③ Gộp đặc trưng | Global Average Pooling → 1024 | **Lesion-Aware Pooling**: nhánh phân vùng (FPN nhẹ) dự đoán mask; gộp riêng [trong tổn thương ‖ da xung quanh] → 2048 |
| Dùng chung | Nhánh metadata (32 → MLP 128), Dropout 0,3, FC 8 lớp; nhánh phân vùng phụ khi train (BCE + Dice) | giống |
| Tham số phần thân / GMAC (192 px) | 6,95M / 2,08 | 8,49M / 2,54 |

**Mức đóng góp của từng thay đổi** (thử trên fold 0, bỏ từng thành phần):
- Bỏ ① (dùng lại stem 7×7): −0,009 bacc. Đây là thay đổi đóng góp nhiều nhất.
- Bỏ StatGate ở ②: −0,002.
- ③ cho điểm ngang cách lấy trung bình cũ, được giữ vì giúp diễn giải và cho demo hiển thị vùng tổn thương.

Tài liệu đầy đủ:
- `docs/DE_XUAT_KIEN_TRUC.md`: đề xuất, có công thức.
- `docs/kien_truc_hmv_densenet.md`: mô tả chi tiết.

## 3. Đóng góp về dữ liệu

| Biện pháp | Chi tiết |
|---|---|
| Thu thập thêm | Ngoài 23.682 ảnh train gốc (ISIC 2019 + PAD-UFES-20), dùng thêm 3.982 ảnh `extra` + 15.178 ảnh `extra_e13` (chỉ để train; validation/test luôn là ảnh gốc) |
| Chuẩn hóa định dạng | Resize cạnh ngắn → cắt vuông 256×256 → cân bằng màu **Shades of Gray** (p=6) để ảnh từ nhiều máy/nguồn có màu đồng nhất; chuẩn hóa theo mean/std của tập train |
| Làm giàu (augmentation) | Crop ngẫu nhiên, **xoay 0–360°**, lật ngang/dọc, chỉnh độ sáng/tương phản/bão hòa/màu, viền tối ngẫu nhiên (chống học "tắt" theo viền ống soi), MixUp/CutMix, che ngẫu nhiên metadata |

Hiệu quả đo bằng chuỗi ablation trên ResNet-18 (fold 0, 50 epoch), mỗi bước thêm 1 thành phần:

| Bước | Thêm vào | bacc | Thay đổi |
|---|---|---|---|
| a0 | Mô hình cơ sở | 0,557 | |
| a1 | + xoay / màu / viền tối | 0,566 | +0,009 |
| a2 | **+ dữ liệu thu thêm** | 0,619 | **+0,053** |
| a3 | + loss chống mất cân bằng (logit-adjusted) | 0,653 | +0,034 |
| a4 | + MixUp/CutMix | 0,655 | +0,002 |
| a5 | **+ metadata** (riêng ảnh chụp thường: 0,50 → 0,71) | 0,682 | +0,027 |
| a6 | + nhánh phân vùng phụ | 0,681 | ±0 |

## 4. Quá trình cải thiện mô hình

### 4.1 Thử nghiệm trên fold 0 (50 epoch, cùng công thức train)

| Mô hình | bacc | Ghi chú |
|---|---|---|
| DenseNet-121 (gốc) | 0,692 | |
| HMV-DenseNet (đầy đủ) | 0,686 | |
| ↳ dùng lại stem 7×7 | 0,677 | Stem màu–kết cấu giúp **+0,009** |
| ↳ bỏ StatGate | 0,684 | StatGate giúp +0,002 |
| ↳ + DropPath 0,2 | 0,678 | Không giúp ở 50 epoch |
| ↳ bớt lớp (block 3/4: 16/12) | 0,687 | Ngang bản đầy đủ, **ít hơn 35% tham số** (5,58M) |
| ↳ bớt lớp + DropPath | 0,681 | Không giúp |

### 4.2 Train dài hơn: điểm then chốt

| Mô hình (fold 0) | 50 epoch | 80 epoch | 120 epoch |
|---|---|---|---|
| DenseNet-121 | 0,692 | 0,697 | |
| HMV-DenseNet | 0,686 | **0,706** | 0,701 |

HMV-DenseNet có nhiều thành phần hơn nên cần train lâu hơn mới phát huy. Ở 80 epoch nó vượt mô hình gốc; lên 120
epoch không tăng thêm. Vì vậy **công thức cuối là 80 epoch** (160 px nửa đầu, 192 px nửa sau).

### 4.3 Lỗi đã gặp và cách sửa

Nhánh phân vùng ban đầu cộng đặc trưng 4 tầng mà không chuẩn hóa. Sau 20–40 epoch, phương sai trong BatchNorm của
nhánh này lên tới khoảng 7×10⁷, tràn fp16 và sinh ra NaN. Cách sửa: thêm BatchNorm sau mỗi nhánh ngang của FPN.
Checkpoint cũ vẫn nạp được qua `load_checkpoint_model()`.

## 5. Kết quả

### 5.1 Test (chạy MỘT lần, 27/11/2026): ensemble + TTA ×8, 3.947 ảnh

| Cấu hình | bacc [CI 95%] | Accuracy | F1 macro | AUC macro [CI 95%] | bacc soi da | bacc chụp thường |
|---|---|---|---|---|---|---|
| DenseNet-121 (gốc), ensemble 5 fold | 0,733 [0,705–0,755] | 74,9% | 0,602 | 0,952 [0,944–0,958] | 0,704 | 0,703 |
| HMV-DenseNet (nhóm), 5 fold | 0,736 [0,711–0,759] | 75,0% | 0,604 | 0,953 [0,943–0,961] | 0,711 | 0,720 |
| **HMV-DenseNet (nhóm), 10 mô hình = hệ thống cuối** | **0,740 [0,714–0,762]** | **75,0%** | 0,604 | **0,953 [0,943–0,961]** | **0,714** | 0,712 |

- Recall lớp hiếm trên test (HMV-DenseNet 10 mô hình): DF 0,941 [0,85–1,00], VASC 0,889 [0,77–0,98].
- Sàng lọc ác tính trên test: AUC 0,926. Với ngưỡng chọn trên validation, bắt được 92,8% ca ác tính ở độ đặc hiệu
  71,5%, hoặc 97,0% ca ác tính ở độ đặc hiệu 58,9%.
- Chi tiết đầy đủ (recall từng lớp, CI, sàng lọc): `results/test_final.md`.
- Thứ tự trên test giống validation: gốc < nhóm (5 fold) < nhóm (10 mô hình). Khoảng tin cậy của các cấu hình
  chồng lên nhau, nên mức hơn trên test (+0,003 đến +0,007) chỉ là bằng chứng bổ sung. Bằng chứng chính là validation
  10 lần train (mục 5.2).

### 5.2 Validation 5 fold (80 epoch, gộp dự đoán out-of-fold, TTA ×8)

| Mô hình | bacc (mean ± std theo fold) | AUC macro | F1 macro | Accuracy | bacc soi da | bacc chụp thường |
|---|---|---|---|---|---|---|
| DenseNet-121 (gốc) | 0,694 ± 0,015 | 0,938 | 0,564 | 71,5% | 0,676 | 0,637 |
| **HMV-DenseNet (nhóm)** | **0,700 ± 0,016** | **0,939** | **0,567** | **71,9%** | **0,684** | **0,652** |
| **HMV-DenseNet, gộp 2 seed** | **0,707** | **0,943** | **0,572** | **72,4%** | **0,691** | **0,669** |

So từng fold (bacc, chưa TTA). HMV-DenseNet được train 2 lần với 2 seed khởi tạo khác nhau, và **thắng DenseNet-121 ở 9/10
cặp so sánh** (trung bình 10 lần train 0,702 so với 0,693):

| Fold | 0 | 1 | 2 | 3 | 4 | Trung bình |
|---|---|---|---|---|---|---|
| DenseNet-121 | 0,697 | 0,685 | 0,673 | 0,701 | 0,711 | 0,693 |
| HMV-DenseNet seed 42 | 0,706 | 0,708 | 0,668 | 0,702 | 0,717 | 0,700 |
| HMV-DenseNet seed 7 | 0,706 | 0,708 | 0,687 | 0,702 | 0,716 | 0,704 |

Sàng lọc ác tính trên validation (MEL + BCC + SCC so với còn lại, TTA ×8):

| Mô hình | AUC ác tính | Specificity khi sensitivity = 90% | Specificity khi sensitivity = 95% |
|---|---|---|---|
| DenseNet-121 | 0,897 | 70,6% | 56,1% |
| **HMV-DenseNet** | **0,901** | **71,8%** | **58,4%** |

**Nhận xét:**
- Trên validation, HMV-DenseNet cao hơn DenseNet-121 ở mọi chỉ số.
- Mức hơn nhỏ (khoảng +0,007–0,009) nhưng **lặp lại ở 9/10 cặp fold** qua 2 seed, và giữ nguyên thứ tự trên test.
- Gộp 2 seed (ensemble) tăng thêm khoảng +0,007 trên validation (0,700 → 0,707) và +0,004 trên test.
- TTA gần như không đổi bacc (chỉ +0,003 AUC), vì lúc train đã xoay 0–360° và lật ngẫu nhiên.

### 5.3 So với mốc công bố

Đội vô địch ISIC 2019 (Gessert et al.) dùng ensemble EfficientNet **có pretrain ImageNet** + metadata + dữ liệu ngoài.
Họ đạt bacc 74,2% (cross-validation) và 63,6% trên test chính thức (có thêm lớp "unknown"). HMV-DenseNet train từ đầu:
70,0% (một mô hình, validation) và **74,0% trên test của nhóm** (ensemble 10 mô hình). Hai test set khác nhau nên không
so trực tiếp được, nhưng mức điểm tương đương dù nhóm không dùng pretrain.

Các con số > 90% hay gặp trong bài báo thường dùng pretrain, báo accuracy thường trên bộ lệch lớp (riêng NV chiếm
khoảng 47–67%), bị rò rỉ dữ liệu (cùng tổn thương ở cả train và test), hoặc là bài toán 2 lớp.

## 6. Công thức train (chung cho mọi mô hình)

- 80 epoch, batch 128, AdamW (lr 2e-3, weight decay 0,05), warmup 3 epoch + cosine, AMP fp16, EMA trọng số 0,9995,
  gradient clip 5. Ảnh 160 px ở 50% epoch đầu, sau đó 192 px.
- Loss: logit-adjusted cross-entropy (τ = 1, Menon et al. 2021) + label smoothing 0,1; loss phân vùng BCE + Dice (×0,3).
- Chọn checkpoint theo bacc validation.

