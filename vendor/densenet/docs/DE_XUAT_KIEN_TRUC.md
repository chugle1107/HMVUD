# Đề xuất Kiến trúc Mô hình: HMV-DenseNet-121 (Color-Texture Stem + StatGate + Lesion-Aware Pooling)

**Đề tài:** Xây dựng hệ thống nhận diện và phân loại tổn thương da từ hình ảnh (8 lớp, ảnh `160→192 px`, Train from Scratch)

---

## 1. Tổng quan Kiến trúc

* **Tên mô hình đề xuất:** **HMV-DenseNet-121** (*Color-Texture Stem + StatGate + Lesion-Aware Pooling*)
* **Khung so sánh của đề tài:**
  1. **Mô hình gốc:** DenseNet-121 (Huang et al., CVPR 2017).
  2. **Mô hình cải tiến của nhóm:** HMV-DenseNet-121. Nhóm giữ khung DenseNet-121 và thay 3 bước trong kiến trúc.
* **Kiến trúc nền tảng (Backbone):** **DenseNet-121**: 4 khối với 6 / 12 / 24 / 16 dense layer, growth rate 32,
  transition nén ½ kênh. Mỗi khối được **chia đôi luồng**: ½ kênh đi tắt, ½ kênh qua các dense layer rồi ghép lại
  (kỹ thuật cross-stage partial, Wang et al. 2020). Toàn bộ được **tự cài đặt** trong `hmvud/models.py`, khởi tạo ngẫu
  nhiên (Kaiming normal) và **huấn luyện từ đầu (Train from Scratch – không Pretrain, không Finetune)**.
* **Số lượng tham số:** **`8,5M`** tham số phần thân (`8,7M` toàn mô hình), **`2,54 GMAC`** ở ảnh 192 px. Con số này
  tương đương DenseNet-121 gốc (`6,95M`) và nhẹ hơn nhiều so với ResNet-50 (`~25,6M`) hay VGG-16 (`~138M`), giúp hạn chế
  overfitting khi không có trọng số pretrained.
* **Đầu vào Đa phương thức (Multi-Modal):**
  1. **Hình ảnh:** ảnh tổn thương da RGB, gồm cả ảnh soi da `dermoscopy` và ảnh chụp điện thoại `clinical`. Ảnh được
     cache ở `256x256`, khi train crop ngẫu nhiên về `160x160` (50% epoch đầu) rồi `192x192`.
  2. **Metadata lâm sàng:** vector 32 chiều mã hóa từ `metadata.csv`:
     - `age` và cờ biết/không biết tuổi;
     - `sex`;
     - 8 vị trí `site`;
     - `modality`;
     - `fitzpatrick` 1–6;
     - 6 triệu chứng (`itch`, `grew`, `hurt`, `changed`, `bleed`, `elevation`), mỗi triệu chứng 2 cột có/không.

     Trường thiếu được để toàn 0, nghĩa là "không biết".

---

## 2. Sơ đồ Luồng dữ liệu (Architecture Pipeline)

```text
[Ảnh 192x192] ──► ① Color-Texture Stem (1x1 màu // 3x3 kết cấu → 2 conv s2) ──► Khối 1 (+② StatGate) ──► Khối 2 (+② StatGate)
                                                                                     │ feat1                    │ feat2
              ┌──────────────────────────────────────────────────────────────────────┴──────────────────────────┘
              ▼
   ──► Khối 3 (+② StatGate) ──► Khối 4 (+BN-ReLU +② StatGate) ──────────────────► ③ Lesion-Aware Pooling [f_trong ‖ f_ngoài]
              │ feat3                         │ feat4                                                   ▲            │
              └───────────────► Seg Head (FPN nhẹ, BN mỗi nhánh) ──► Mask tổn thương 48x48 ──(detach)───┘            ├──► Concat ──► Dropout 0.3 ──► FC (8 lớp)
                                (học bằng BCE + Dice trên 12.608 ảnh có mask)                                         │
[Metadata lâm sàng 32 chiều] ──► Tabular MLP (Linear 128 + BN + ReLU + Dropout 0.2 + Linear 128 + BN + ReLU) ─────────┘
```

![So sánh tổng thể 3 kiến trúc](../results/figures/arch1_so_sanh_tong_the.png)

![Chi tiết các thay đổi](../results/figures/arch2_chi_tiet_thay_doi.png)

Kích thước đặc trưng (ảnh 192): stem 64×48×48 → stage 1: 256×48×48 → stage 2: 512×24×24 → stage 3: 1024×12×12 →
stage 4: 1024×6×6 → gộp theo vùng 2048 → nối metadata 2176 → 8 lớp.

---

## 3. Các Điểm Đổi mới & Cải tiến Cốt lõi (So sánh với mô hình gốc DenseNet-121)

| Thành phần | DenseNet-121 gốc | Kiến trúc đề xuất (**HMV-DenseNet**) | Lý do & Bằng chứng trên bộ dữ liệu của nhóm |
| :--- | :--- | :--- | :--- |
| **1. Tầng đầu vào (Stem)** | `Conv 7x7, stride 2` + `MaxPool 3x3` | **① Color-Texture Stem**: nhánh `Conv 1x1` (màu, 16 kênh) song song nhánh `Conv 3x3` (kết cấu, 16 kênh), sau đó 2 `Conv 3x3 stride 2` (bỏ MaxPool) | `Conv 1x1` chỉ trộn R, G, B tại từng điểm ảnh, tức tự học một "không gian màu" riêng. Màu là dấu hiệu chính: MEL nhiều màu, vùng xanh–trắng; VASC đỏ–tím. Bỏ MaxPool để không mất chi tiết sắc tố nhỏ. **Bằng chứng:** dùng lại stem 7×7 thì bacc giảm từ 0,686 xuống 0,677 (**+0,009**, đóng góp lớn nhất). |
| **2. Khối đặc trưng (Block)** | Dense block: mọi lớp nối toàn bộ đặc trưng trước | **Khối chia đôi luồng**: ½ kênh đi tắt, ½ kênh qua các dense layer + partial transition `1x1` rồi nối lại (kỹ thuật cross-stage partial) | Dense block chỉ xử lý một nửa số kênh, gradient của nửa đi tắt không bị lặp lại qua các dense layer; số kênh ra giữ như gốc. |
| **3. Cơ chế Attention** | Không có | **② StatGate** đặt sau **mỗi** stage (4 lớp): cổng kênh tính từ **trung bình + độ lệch chuẩn** của từng kênh | SE-Net chỉ dùng trung bình. Độ lệch chuẩn đo mức **"loang lổ"** của màu/kết cấu, tức dấu hiệu **C** trong 4 dấu hiệu **"ABCD"** bác sĩ dùng để nghi ung thư da (**A**: hình dạng lệch, **B**: bờ nham nhở, **C**: màu loang lổ không đều, **D**: to hơn 6 mm). **Bằng chứng:** bỏ StatGate thì bacc giảm 0,686 → 0,684; StatGate còn giúp đường học ổn định hơn ở cuối quá trình train. |
| **4. Gộp đặc trưng (Pooling) + Học đa nhiệm với Mask** | Global Average Pooling (GAP); không dùng 12.608 ảnh có `masks/` | **③ Lesion-Aware Pooling**: Seg Head (FPN nhẹ) dự đoán mask tổn thương; mask (detach) tách đặc trưng **trong tổn thương** và **da xung quanh**, rồi nối 2 vector | Bác sĩ luôn so tổn thương với nền da, còn GAP trộn chung hai vùng. Mask được học bằng BCE + Dice trên 12.608 ảnh ISIC có mask; nhánh này ép mạng nhìn đúng vào tổn thương, chống học tắt theo viền ống soi. Demo cũng **hiển thị được mask**. **Bằng chứng:** điểm ngang GAP (giữ vì giúp diễn giải và cho demo). |
| **5. Kết hợp Đa phương thức (Multi-Modal)** | Chỉ dùng ảnh | **Tabular MLP** (32 → 128) nối với vector ảnh trước lớp phân loại, kèm **metadata dropout** khi train (bỏ cả vector với p = 0,3, từng trường với p = 0,1) | Ảnh chụp điện thoại (PAD-UFES-20) khó hơn ảnh soi da; metadata (tuổi, vị trí, triệu chứng) bù thông tin. Metadata dropout giúp mô hình vẫn chạy được khi người dùng demo không nhập metadata. **Bằng chứng (ablation):** thêm metadata tăng bacc **+0,027**, riêng ảnh chụp thường tăng **0,50 → 0,71**. |
| **6. Hàm Loss & Xử lý lệch lớp** | Cross-Entropy | **Logit-Adjusted CE** + Label Smoothing 0,1 + Mask Loss (BCE + Dice) | Tối ưu trực tiếp cho **Balanced Accuracy** mà không làm méo xác suất như Weighted CE. **Bằng chứng (ablation):** Logit-Adjusted CE tăng **+0,034** so với Weighted CE. |

> Các thành phần 5 và 6 (nhánh metadata, loss, nhánh mask) được dùng **chung cho cả 2 mô hình** khi so sánh, để bảng
> so sánh chỉ phản ánh khác biệt ở thân mạng (1–4). Đóng góp của chúng được đo riêng bằng chuỗi ablation (mục 6).

---

## 4. Chi tiết Công thức

### 4.1 Hàm Loss

Tổng hàm mục tiêu khi huấn luyện:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{LA-CE}} + \lambda \cdot \mathcal{L}_{\text{mask}}, \qquad \lambda = 0{,}3$$

1. **Logit-Adjusted Cross-Entropy ($\mathcal{L}_{\text{LA-CE}}$)** (Menon et al., ICLR 2021):
   cộng log tần suất lớp $\pi_y$ vào logit khi tính loss (chỉ lúc train):
   $$\tilde{z}_y = z_y + \tau \cdot \log(\pi_y), \qquad \tau = 1$$
   Kết hợp label smoothing 0,1, và nhãn mềm khi dùng MixUp/CutMix. Khi dự đoán, dùng trực tiếp $z_y$: mô hình tự cân bằng
   giữa các lớp, nên lớp `NV` (khoảng 48% dữ liệu) không lấn át các lớp hiếm `DF`, `VASC`, `SCC`. Nhóm đã kiểm tra:
   chỉnh thêm độ lệch từng lớp sau khi train không tăng bacc, chứng tỏ loss đã cân bằng sẵn.
2. **Mask Loss ($\mathcal{L}_{\text{mask}}$):**
   chỉ tính trên ảnh có `has_mask == True` (12.608 ảnh). Đó là tổng $\text{BCE} + \text{Dice}$ ở độ phân giải `48x48`
   (mask thật được thu nhỏ theo diện tích).

### 4.2 StatGate

Với đặc trưng $x \in \mathbb{R}^{C \times H \times W}$:

$$\mu_c = \frac{1}{HW}\sum_{h,w} x_{c,h,w}, \qquad \sigma_c = \sqrt{\frac{1}{HW}\sum_{h,w}(x_{c,h,w}-\mu_c)^2 + 10^{-5}}$$

$$w = \text{sigmoid}\big(W_2 \cdot \text{ReLU}(W_1 \cdot [\mu \,\|\, \sigma])\big), \qquad x' = x \odot w$$

với $W_1: 2C \rightarrow \max(16, C/8)$ và $W_2: \max(16, C/8) \rightarrow C$ (conv `1x1`). $\mu, \sigma$ được tính bằng float32 để
ổn định khi train fp16.

### 4.3 Lesion-Aware Pooling

Với $F \in \mathbb{R}^{1024 \times 6 \times 6}$ là đặc trưng stage 4, $m$ là mask dự đoán (sau sigmoid, thu về `6x6`, dừng gradient),
và $g$ là trung bình toàn ảnh của $F$:

$$f_{\text{trong}} = \frac{\sum F \cdot m + g}{\sum m + 1}, \qquad f_{\text{ngoài}} = \frac{\sum F \cdot (1-m) + g}{\sum (1-m) + 1}$$

Đầu ra là $[f_{\text{trong}} \,\|\, f_{\text{ngoài}}] \in \mathbb{R}^{2048}$. Số hạng $+g$ và $+1$ là một "điểm ảnh ảo" mang giá trị
trung bình: khi tổn thương kín khung (thường gặp ở ảnh soi da), $f_{\text{ngoài}}$ tự lùi về trung bình toàn ảnh thay vì
chia cho 0.

---

## 5. Chiến lược Tiền xử lý & Tăng cường dữ liệu (Data Augmentation)

* **Chuẩn hóa định dạng & màu sắc:** resize cạnh ngắn về 256, cắt giữa `256x256`, áp dụng cân bằng trắng
  **Shades of Gray ($p=6$)**, rồi lưu cache `uint8`. Ảnh được chuẩn hóa với mean/std tính trên tập train của nhóm:
  `mean = (0.6075, 0.5811, 0.5701)`, `std = (0.1672, 0.1920, 0.2011)`.
* **Thu thập thêm dữ liệu (đóng góp về dữ liệu):** gộp **3.982 ảnh** `split == 'extra'` và **15.178 ảnh**
  `split == 'extra_e13'` vào tập train của mọi fold. Validation và test luôn chỉ là ảnh gốc.
  **Bằng chứng (ablation):** tăng bacc **+0,053**, là đóng góp lớn nhất trong cả công thức.
* **Tăng cường hình học (trên GPU):**
  - Random Resized Crop (tỉ lệ diện tích 0,35–1);
  - **xoay ngẫu nhiên 0–360°**, vì tổn thương da không có hướng chuẩn;
  - lật ngang và lật dọc;
  - đệm phản chiếu (reflection padding) để không tạo góc đen giả.
* **Tăng cường màu:** độ sáng, tương phản, bão hòa ±0,2; sắc độ ±0,03.
* **Chống học tắt viền đen ống kính:** **Random Microscope Vignette** (p = 0,3) vẽ viền tối hình tròn ngẫu nhiên (tâm,
  bán kính, độ mềm, độ tối đều ngẫu nhiên), để xóa tương quan giả giữa viền đen và nhãn bệnh.
* **MixUp / CutMix** (p = 0,5; α = 0,4 / 1,0): trộn ảnh, nhãn, metadata và mask.
* **Metadata dropout:** bỏ toàn bộ metadata với p = 0,3 và từng nhóm trường với p = 0,1. Điều này chống học tắt theo
  "có/không có tuổi": tỉ lệ thiếu tuổi khác nhau giữa các nguồn (1,5% ở train, khoảng 20% ở extra).
* **Huấn luyện:**
  - 80 epoch, batch 128;
  - AdamW (lr 2e-3, weight decay 0,05), warmup 3 epoch + cosine;
  - AMP fp16, EMA trọng số 0,9995, gradient clip 5;
  - progressive resize 160 → 192 px.
* **Tuân thủ quy ước đánh giá:**
  - Huấn luyện và chọn kiến trúc/epoch trên 5-Fold Cross-Validation (`split == 'train'`, `fold 0..4`), đánh giá bằng
    `compute_metrics` và `clinical_metrics` trong `metrics.py`.
  - Ngưỡng sàng lọc được chọn trên validation.
  - Tập `test` (`fold == -1`) **chỉ chạy duy nhất 1 lần** (27/11/2026), với ensemble + TTA ×8, kèm bootstrap CI 95%.

---

## 6. Kết quả Thực nghiệm

**Validation 5-fold (balanced accuracy, 80 epoch):**

| Mô hình | bacc (mean ± std) | AUC macro | Thắng mô hình gốc |
| :--- | :--- | :--- | :--- |
| DenseNet-121 (gốc) | 0,693 ± 0,015 | 0,935 | — |
| **HMV-DenseNet-121 (nhóm)** | **0,700 ± 0,019** (seed 2: 0,704 ± 0,011) | **0,936** | **9/10 cặp** (2 seed × 5 fold) |

**Test (chạy 1 lần, 3.947 ảnh, ensemble + TTA ×8, [CI 95%]):**

| Mô hình | Balanced Accuracy | Accuracy | AUC macro | Recall DF / VASC |
| :--- | :--- | :--- | :--- |
| DenseNet-121, 5 fold | 0,733 [0,705–0,755] | 74,9% | 0,952 | 0,912 / 0,889 |
| HMV-DenseNet-121, 5 fold | 0,736 [0,711–0,759] | 75,0% | 0,953 | 0,912 / 0,889 |
| **HMV-DenseNet-121, 10 mô hình (hệ thống cuối)** | **0,740 [0,714–0,762]** | **0,953** | **0,941 / 0,889** |

**Chuỗi ablation dữ liệu & công thức** (fold 0, 50 epoch, mỗi bước thêm 1 thành phần):

| Bước | a0 cơ sở | + xoay/màu/viền | + dữ liệu thu thêm | + Logit-Adjusted | + MixUp/CutMix | + metadata | + mask |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| bacc | 0,557 | 0,566 | **0,619** | 0,653 | 0,655 | **0,682** | 0,681 |

**Đã thử nhưng không đưa vào mô hình cuối:**
- DropPath 0,2: 0,678.
- Bớt lớp còn 6/12/16/12: 0,687, ngang bản đầy đủ với ít hơn 35% tham số.
- Train 120 epoch: 0,701 so với 0,706 ở 80 epoch.
- TTA: chỉ +0,003 AUC.
- Chỉnh độ lệch lớp sau khi train: không tăng.

**Kết luận:**
- HMV-DenseNet vượt DenseNet-121 gốc một cách **nhất quán** (9/10 cặp fold), dù mức hơn nhỏ (khoảng +0,007–0,01 bacc).
- Trên test, thứ tự giữ nguyên, nhưng khoảng tin cậy các mô hình chồng nhau.
- Mức điểm test (bacc 0,740, train từ đầu) tương đương mốc cross-validation của đội vô địch ISIC 2019 (0,742, có pretrain).
  Hai mốc đo trên hai tập dữ liệu khác nhau, nên chỉ để tham khảo.

Biểu đồ minh họa: `results/figures/` · Mô tả chi tiết kiến trúc: `docs/kien_truc_hmv_densenet.md` · Code: `hmvud/models.py`.
