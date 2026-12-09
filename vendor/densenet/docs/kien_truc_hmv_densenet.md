# Kiến trúc HMV-DenseNet-121 và các thay đổi so với mô hình gốc

Tài liệu mô tả 2 kiến trúc dùng trong đồ án: **DenseNet-121** (mô hình gốc) và **HMV-DenseNet-121** (mô hình của nhóm). Tài liệu nêu từng thay đổi và lý do, kèm bằng chứng thực nghiệm. Code nằm trong `hmvud/models.py`; tên class được ghi trong ngoặc.

> Cả 2 mô hình chỉ dùng **kiến trúc**: tự cài đặt, khởi tạo ngẫu nhiên (Kaiming normal cho conv, BN γ=1 β=0) và
> **không pretrain / finetune**. Để so sánh công bằng, cả 2 dùng chung nhánh metadata, nhánh phân vùng, công thức
> train và dữ liệu. Phần khác nhau chỉ nằm ở thân mạng và cách gộp đặc trưng.

---

## 1. Mô hình gốc: DenseNet-121 (Huang et al., CVPR 2017)

Ý tưởng: mỗi lớp nhận **toàn bộ** đặc trưng của các lớp trước (nối kênh), rồi thêm *k* kênh mới (growth rate *k* = 32).

| Tầng | Cấu tạo | Kênh ra | Kích thước (ảnh 192) |
|---|---|---|---|
| Stem | conv 7×7 stride 2 → BN → ReLU → max-pool 3×3 stride 2 | 64 | 48×48 |
| Dense block 1 | 6 dense layer | 64 + 6·32 = 256 | 48×48 |
| Transition 1 | BN → ReLU → conv 1×1 (nén ½) → avg-pool 2×2 | 128 | 24×24 |
| Dense block 2 | 12 dense layer | 128 + 12·32 = 512 | 24×24 |
| Transition 2 | như trên | 256 | 12×12 |
| Dense block 3 | 24 dense layer | 256 + 24·32 = 1024 | 12×12 |
| Transition 3 | như trên | 512 | 6×6 |
| Dense block 4 | 16 dense layer → BN → ReLU | 512 + 16·32 = 1024 | 6×6 |
| Gộp | Global average pooling | 1024 | |

**Dense layer** (`DenseLayer`): BN → ReLU → conv 1×1 (4k = 128 kênh) → BN → ReLU → conv 3×3 (k = 32 kênh), sau đó
**nối** 32 kênh mới vào đầu vào.

Phần thân: **6,95M tham số, 2,08 GMAC** ở ảnh 192 px.

---

## 2. Cải tiến của nhóm: HMV-DenseNet-121

HMV-DenseNet **giữ nguyên** khung DenseNet-121 (4 khối 6/12/24/16 dense layer, growth 32, các transition, cùng số kênh
ra mỗi khối), và có **3 thay đổi**:

| # | Thay đổi | Loại | Vị trí |
|---|---|---|---|
| ① | Thay stem conv 7×7 + max-pool bằng **ColorTextureStem** | Thay lớp | Đầu mạng |
| ② | Mỗi khối **chia đôi luồng**, và thêm **StatGate** sau mỗi khối (4 lớp) | Sửa khối + thêm lớp | 4 khối đặc trưng |
| ③ | Thay global average pooling bằng **gộp theo vùng tổn thương** | Thay lớp | Trước lớp phân loại |

### 2.1 Sơ đồ tổng thể

```
ảnh RGB 160→192 px (đã cân bằng màu Shades of Gray)
 │
 ├─ ① ColorTextureStem ─────────────────────────────────────────────────── 64 kênh, 48×48 (stride 4)
 │
 ├─ Khối 1 (6 layer, chia đôi luồng)  ─► ② StatGate ───────────────────── feat1: 256 kênh, 48×48
 ├─ Transition ─► Khối 2 (12 layer) ─► ② StatGate ────── feat2: 512 kênh, 24×24
 ├─ Transition ─► Khối 3 (24 layer) ─► ② StatGate ────── feat3: 1024 kênh, 12×12
 └─ Transition ─► Khối 4 (16 layer) ─► BN-ReLU ─► ② StatGate ── feat4: 1024 kênh, 6×6
                                                 │
     feat1..feat4 ─► Nhánh phân vùng (FPN nhẹ) ─► mask tổn thương 48×48
                                                 │ (dừng gradient)
 feat4 ──────────────► ③ Gộp theo vùng tổn thương ◄┘ ─► [f_trong ‖ f_ngoài] = 2048 chiều
                                                 │
 metadata (32 chiều) ─► MLP ─► 128 chiều ─────────┤
                                                 ▼
                              nối 2176 chiều ─► Dropout 0,3 ─► Linear ─► 8 lớp
```

Phần thân: **8,49M tham số, 2,54 GMAC** ở 192 px. Toàn mô hình (gồm nhánh metadata và nhánh phân vùng): **8,7M tham số**.

### 2.2 Thay đổi ①: ColorTextureStem (thay stem conv 7×7)

```
ảnh 3 kênh ─┬─ nhánh MÀU:    conv 1×1 (3→16) → BN → ReLU ─┐
            └─ nhánh KẾT CẤU: conv 3×3 (3→16) → BN → ReLU ─┴─ nối 32 kênh
                → conv 3×3 stride 2 (32→48) → BN → ReLU
                → conv 3×3 stride 2 (48→64) → BN → ReLU        (stride 4, giống stem gốc)
```

**Lý do:**
- Màu là dấu hiệu chẩn đoán chính trên ảnh da: u hắc tố (MEL) thường nhiều màu, có vùng xanh–trắng; tổn thương mạch
  máu (VASC) màu đỏ–tím; nốt ruồi (NV) màu nâu đồng nhất.
- Conv 1×1 trên ảnh gốc chỉ **trộn 3 kênh R, G, B tại từng điểm ảnh**, tương đương tự học một "không gian màu" riêng
  (giống chuyển RGB sang HSV/Lab, nhưng học từ dữ liệu). Conv 7×7 của bản gốc trộn màu với không gian ngay từ đầu.
- Nhánh 3×3 song song giữ thông tin cạnh, chấm, vân sắc tố nhỏ.
- **Bỏ max-pool** của stem gốc, thay bằng conv stride 2 học được, để không mất chi tiết màu ở các điểm ảnh nhỏ.

**Bằng chứng** (fold 0, 50 epoch): dùng lại stem 7×7 thì bacc giảm từ 0,686 xuống **0,677**. Đây là thay đổi có
đóng góp lớn nhất trong 3 thay đổi (**+0,009**).

### 2.3 Thay đổi ② (phần 1): khối chia đôi luồng (thay dense block thường)

```
đầu vào c kênh
  ├── nửa 1: c/2 kênh ─────────────────────────────────────────────┐ (đi tắt)
  └── nửa 2: c/2 kênh → n dense layer → partial transition 1×1 ────┤
                                                                   └─► nối kênh → c + n·32 kênh (như gốc)
```

- Dense block chỉ xử lý **một nửa** số kênh đầu vào; gradient của nửa đi tắt không bị lặp lại qua các dense layer.
- Số kênh ra mỗi khối giữ đúng như DenseNet-121 (256 / 512 / 1024 / 1024), nên các transition không đổi.
- Kỹ thuật này lấy từ cross-stage partial (Wang et al., 2020), code trong class `CSPStage`.

### 2.4 Thay đổi ② (phần 2): StatGate (thêm sau mỗi khối)

Cổng chú ý theo kênh. Khác SE-Net (chỉ dùng trung bình), StatGate dùng **trung bình và độ lệch chuẩn** của từng kênh:

```
x (C kênh, H×W)
  → μ_c = mean(x_c),  σ_c = sqrt(var(x_c) + 1e-5)       (tính bằng float32 cho ổn định số học)
  → s = [μ ‖ σ]                                          (2C)
  → conv 1×1 (2C → max(16, C/8)) → ReLU → conv 1×1 (→ C) → sigmoid → w (C)
  → x · w
```

**Lý do:**
- Bác sĩ da liễu nghi ung thư da khi thấy 4 dấu hiệu **"ABCD"**:
  - **A** (Asymmetry): hình dạng lệch, không đối xứng;
  - **B** (Border): bờ nham nhở;
  - **C** (Color): màu loang lổ, không đều;
  - **D** (Diameter): to hơn 6 mm.

  StatGate học theo dấu hiệu **C**.
- Trung bình chỉ cho biết một đặc trưng "có nhiều hay ít". **Độ lệch chuẩn** cho biết đặc trưng đó **phân bố không
  đều** trên ảnh, gần với khái niệm "loang lổ".
- Đặt sau **mỗi** stage, để mạng điều chỉnh kênh ở cả mức chi tiết thấp (stage 1–2) và mức ngữ nghĩa (stage 3–4).

**Bằng chứng** (fold 0, 50 epoch): bỏ StatGate thì bacc giảm từ 0,686 xuống 0,684 (+0,002, nhỏ). Ở thử nghiệm
HMVNet trước đó, bỏ StatGate làm bacc cuối quá trình train dao động hơn (0,683 → 0,668), nên StatGate giúp mô hình
ổn định hơn.

### 2.5 Thay đổi ③: Gộp theo vùng tổn thương (thay global average pooling)

Nhánh phân vùng (`SegHead`) là một FPN nhẹ:
- Mỗi feat_i đi qua conv 1×1 (→ 64 kênh) và BN.
- Các tầng được cộng dần từ trên xuống (upsample rồi cộng).
- Cuối cùng qua conv 3×3 + BN + ReLU, rồi conv 1×1 → 1 kênh, cho mask ở 48×48.
- Nhánh được học bằng loss **BCE + Dice** (trọng số 0,3), chỉ trên ảnh có mask (12.608 ảnh ISIC).

Mask dự đoán được dùng để gộp đặc trưng (`lesion_pool`):

```
m      = avgpool(sigmoid(mask), về 6×6)                 (dừng gradient: mask chỉ học từ loss phân vùng)
g      = trung bình feat4 trên toàn ảnh
f_trong = (Σ feat4·m       + g) / (Σ m       + 1)        đặc trưng TRONG tổn thương
f_ngoài = (Σ feat4·(1−m)   + g) / (Σ (1−m)   + 1)        đặc trưng DA XUNG QUANH
đầu ra = [f_trong ‖ f_ngoài]                            (2 × 1024 = 2048 chiều)
```

**Lý do:**
- Bác sĩ da liễu luôn **so tổn thương với nền da xung quanh**: màu, ranh giới, mức tương phản. Global average pooling
  trộn chung hai vùng này.
- Số hạng "+ g" và "+ 1" là một "điểm ảnh ảo" mang giá trị trung bình. Với ảnh soi da mà tổn thương kín khung (không
  có da xung quanh), f_ngoài tự lùi về trung bình toàn ảnh thay vì chia cho 0.
- Bonus: mô hình xuất được **mask tổn thương**, dùng được để hiển thị trong demo.

**Bằng chứng:** trên HMVNet (thử nghiệm trước), gộp theo vùng ngang với global average pooling (0,681 so với 0,683).
Thay đổi này được giữ vì lý do diễn giải và demo, không phải vì tăng điểm.

### 2.6 Phần dùng chung cho cả 2 mô hình

| Thành phần | Cấu tạo |
|---|---|
| Nhánh metadata | 32 chiều (tuổi, giới, 8 vị trí, loại ảnh, Fitzpatrick, 6 triệu chứng) → Linear 128 → BN → ReLU → Dropout 0,2 → Linear 128 → BN → ReLU |
| Đầu phân loại | nối [ảnh ‖ metadata] → Dropout 0,3 → Linear → 8 lớp |
| Nhánh phân vùng | FPN nhẹ như mục 2.5 (với DenseNet-121, nhánh này chỉ là loss phụ, không dùng khi dự đoán) |

**Sửa lỗi trong quá trình làm:** phiên bản đầu của nhánh phân vùng không có BN sau các conv 1×1 ngang. Sau 20–40 epoch,
giá trị phình lên (phương sai BN khoảng 7×10⁷), tràn số fp16 và sinh ra NaN. Nhóm thêm BN cho mỗi nhánh ngang để giữ
thang đo ổn định.

---

## 3. Tóm tắt so sánh

| | DenseNet-121 (gốc) | **HMV-DenseNet-121 (nhóm)** |
|---|---|---|
| Stem | conv 7×7 s2 + max-pool | **ColorTextureStem** (1×1 màu ‖ 3×3 kết cấu → 2 conv s2) |
| Khối đặc trưng | Dense block | **Khối chia đôi luồng** (½ kênh đi tắt) |
| Chú ý kênh | không | **StatGate** (trung bình + độ lệch chuẩn) sau mỗi khối |
| Gộp đặc trưng | Global average pooling | **Gộp theo vùng tổn thương** [trong ‖ ngoài] |
| Tham số phần thân | 6,95M | 8,49M |
| GMAC (192 px) | 2,08 | 2,54 |
| Tốc độ train trên T4 (ảnh/giây, 160 / 192 px) | 407 / 290 | 354 / 251 |

## 4. Kết quả

| | DenseNet-121 (gốc) | **HMV-DenseNet-121 (nhóm)** |
|---|---|---|
| Validation bacc, 5 fold (mean ± std) | 0,693 ± 0,015 | **0,700 ± 0,019** (seed 2: 0,704 ± 0,011) |
| Thắng mô hình gốc | | **9/10** cặp (2 seed × 5 fold) |
| Test bacc, ensemble 5 fold [CI 95%] | 0,733 [0,705–0,755] | **0,736** [0,711–0,759] |
| Test bacc, ensemble 10 mô hình | | **0,740** [0,714–0,762] |
| Test AUC macro | 0,952 | **0,953** |

Các thử nghiệm **không** đưa vào mô hình cuối, vì không cải thiện trên fold 0:
- DropPath 0,2: 0,678.
- Bớt lớp còn 6/12/16/12: 0,687, ngang bản đầy đủ nhưng ít hơn 35% tham số.
- Train 120 epoch: 0,701 so với 0,706 ở 80 epoch.

Các lựa chọn này vẫn có trong code (`blocks`, `drop_path` trong config).

**Kết luận:**
- Các thay đổi của nhóm, chủ yếu là stem màu–kết cấu, kết hợp với train đủ dài (80 epoch), giúp HMV-DenseNet vượt mô
  hình gốc một cách nhất quán (9/10 cặp fold). Mức hơn nhỏ, khoảng +0,007–0,01 bacc.
- Trên test, khoảng tin cậy các mô hình chồng nhau, nên kết luận chính dựa trên validation nhiều lần train.

## 5. Tài liệu tham khảo

- G. Huang, Z. Liu, L. van der Maaten, K. Weinberger. *Densely Connected Convolutional Networks.* CVPR 2017.
- C.-Y. Wang et al. *CSPNet: A New Backbone that can Enhance Learning Capability of CNN.* CVPR Workshops 2020 (kỹ thuật chia đôi luồng).
- J. Hu, L. Shen, G. Sun. *Squeeze-and-Excitation Networks.* CVPR 2018 (ý tưởng chú ý theo kênh).
- H. Lee, H.-E. Kim, H. Nam. *SRM: A Style-based Recalibration Module for CNNs.* ICCV 2019 (dùng trung bình + độ lệch chuẩn).
- T.-Y. Lin et al. *Feature Pyramid Networks for Object Detection.* CVPR 2017 (nhánh phân vùng).
- G. Finlayson, E. Trezzi. *Shades of Gray and Colour Constancy.* CIC 2004 (tiền xử lý màu).
- A. K. Menon et al. *Long-tail Learning via Logit Adjustment.* ICLR 2021 (loss chống mất cân bằng).
- N. Gessert et al. *Skin Lesion Classification Using Ensembles of Multi-Resolution EfficientNets with Meta Data.* MethodsX 2020 (mốc ISIC 2019).
