# Nghiên cứu kiến trúc: các công trình liên quan → quyết định thiết kế

Ngày tổng hợp: 2026-11-22. Ràng buộc: train từ đầu (không pretrain, không fine-tune), GPU Kaggle T4/P100,
dữ liệu ISIC 2019 (dermoscopy) + PAD-UFES-20 (ảnh điện thoại), 8 lớp.

> Lưu ý: phần lớn số liệu dưới đây lấy từ tóm tắt/kết quả tìm kiếm, nhiều nguồn chưa bình duyệt và
> giao thức đánh giá khác nhau → chỉ dùng làm mốc tham khảo, không so sánh trực tiếp. Cần đọc bản đầy đủ
> trước khi trích dẫn trong báo cáo.

## 1. Mốc tham chiếu (để biết "vượt" là vượt cái gì)

| Bối cảnh | Kết quả | Nguồn |
|---|---|---|
| HAM10000, chia theo lesion, CNN nhỏ **từ đầu** | balanced acc ≈ 0.50 | [nitaid/ham10000](https://github.com/nitaid/ham10000-lesion-classification) |
| HAM10000, chia theo lesion, ResNet-18 **từ đầu** | balanced acc ≈ 0.58 | như trên |
| HAM10000, chia theo lesion, ResNet-18 **pretrained** | balanced acc ≈ 0.73 | như trên |
| HAM10000, 3 CNN từ đầu, chia theo lesion | balanced acc 0.55–0.59 | [MalekSum/ham10000](https://github.com/MalekSum/ham10000-skin-lesion-classification) |
| DermaMNIST (HAM10000), ResNet-18 224px | acc ≈ 0.754, AUC ≈ 0.92 (chưa rõ split có rò rỉ không) | [MedMNIST v2](https://arxiv.org/pdf/2110.14795) |
| HAM10000, Lie group-CNN (bất biến xoay + tỉ lệ) | acc 77.9% | [Lie Group-CNN](https://arxiv.org/pdf/2306.06934) |
| PAD-UFES-20, backbone pretrained + MetaBlock | balanced acc 0.77–0.80 | [de Lima & Krohling](https://arxiv.org/pdf/2205.15442) |
| PAD-UFES-20, MMF-Net (pretrained) | balanced acc 0.775 | [Ou et al.](https://www.frontiersin.org/journals/surgery/articles/10.3389/fsurg.2022.1029991/pdf) |
| ISIC 2019, hạng 1 (EfficientNet đa độ phân giải + metadata, pretrained, ensemble) | — | [Gessert et al.](https://arxiv.org/abs/1910.03910) |

**Kết luận:** mô hình train từ đầu "thông thường" chỉ đạt khoảng 0.50–0.60 balanced accuracy khi chia đúng theo lesion.
Mục tiêu hợp lý: **vượt rõ 0.60 và tiến sát mức pretrained (~0.70)** trên phần dermoscopy.
Các con số 95–99% trên mạng hầu hết do chia ngẫu nhiên theo ảnh (rò rỉ).

## 2. Phát hiện chính & hệ quả thiết kế

### 2.1 CNN thắng ViT khi train từ đầu với ít dữ liệu
- CNN vượt ViT khi train từ đầu ở chế độ ít dữ liệu; khoảng cách chỉ mất khi có pretrain
  ([Matsoukas et al.](https://arxiv.org/pdf/2108.09038), [review ViT y tế](https://arxiv.org/pdf/2211.10043)).
- Kiến trúc lai: CoAtNet — tích chập ở các tầng đầu, attention ở tầng sau, tốt nhất ở chế độ ít dữ liệu
  ([CoAtNet](https://arxiv.org/pdf/2106.04803)); nhưng lai vẫn không giải quyết hẳn bài toán train từ đầu ([Astroformer](https://arxiv.org/pdf/2304.05350)).
- **→ Thân chính là CNN; attention chỉ 1–2 block ở stage cuối (độ phân giải 8×8), phải được ablation chứng minh.**

### 2.2 Bất biến với phép xoay hợp với ảnh da
- Ảnh dermoscopy đối xứng xoay/lật; mạng group-conv (p4m) phân vùng ISIC 2017 tốt hơn các phương pháp trước
  ([Li et al. 2018](https://arxiv.org/abs/1807.02804)).
- Module Rotation Meanout tăng bất biến xoay cho CNN trên ISIC 2019 ([Zhang et al.](https://arxiv.org/pdf/2208.00627)).
- **→ Thử tích chập đồng biến C4 (xoay 90°) ở các stage đầu như điểm khác biệt chính. Là giả thuyết có cơ sở, cần ablation.**

### 2.3 Hợp nhất metadata
- MetaBlock (Pacheco & Krohling): metadata điều khiển, co giãn feature map (giống FiLM).
  Trên PAD-UFES-20: **CNN thường tốt hơn với ghép nối (concat), Transformer tốt hơn với MetaBlock**
  ([de Lima & Krohling](https://arxiv.org/pdf/2205.15442), [Yin et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9577400)).
- Đa số phương pháp giả định metadata đầy đủ lúc suy luận và không chia theo bệnh nhân → rủi ro
  ([preprint 2610.03991](https://arxiv.org/pdf/2610.03991)).
- **→ So sánh FiLM/MetaBlock với concat (không mặc định FiLM). Mã hóa giá trị thiếu bằng cờ "missing" + bỏ ngẫu nhiên metadata
  khi train (metadata dropout), để demo vẫn chạy khi người dùng không nhập tuổi/vị trí.**

### 2.4 Phân vùng hỗ trợ phân loại
- MB-DCNN: mask thô dẫn đường cho mạng phân loại ([Xie et al.](https://arxiv.org/pdf/1903.03313)).
- MDSkin-Net: dùng mask thật làm giám sát không gian "mềm" cho attention của bộ phân loại → tập trung vào tổn thương,
  tổng quát tốt sang PH2/ISIC 2018 ([MDSkin-Net](https://arxiv.org/pdf/2609.30855)).
- **→ Decoder phân vùng phụ + attention pooling có loss căn chỉnh với mask (chỉ tính trên ảnh có mask).**

### 2.5 Dấu vết gây học tắt (shortcut)
- 7 loại artifact: góc tối, lông, viền gel, bọt gel, thước đo, vết mực, miếng dán; các phương pháp khử thiên lệch hiện có
  chưa giải quyết được ([Bissoto 2020](https://arxiv.org/abs/2004.11457), [Bissoto 2022](https://arxiv.org/pdf/2208.09756)).
- **→ Augmentation thêm góc tối/viền tròn, lông, vết mực ngẫu nhiên; attention theo mask; đánh giá bằng "trap test"
  (che tổn thương xem mô hình còn đoán được không) + Grad-CAM.**

### 2.6 Ảnh dermoscopy vs ảnh điện thoại
- Mô hình học từ ảnh lâm sàng tổng quát tốt hơn sang cả hai miền so với mô hình học từ dermoscopy
  ([KFUPM 2024](https://pure.kfupm.edu.sa/en/publications/clinical-and-dermoscopy-image-based-deep-learning-models-for-skin/)).
- Có hướng thích nghi miền có giám sát cho dermoscopy↔lâm sàng ([SAT-DA, MICCAI 2025](https://papers.miccai.org/miccai-2025/0810-Paper2099.html)).
- **→ Train chung, đưa modality vào nhánh điều kiện; sampler cân bằng giữa hai miền; ablation thêm BatchNorm riêng theo miền.
  Báo cáo balanced acc tách riêng từng miền.**

### 2.7 Mất cân bằng lớp
- LDAM-DRW và logit adjustment cho kết quả gần nhau trên ISIC 2018/2019 ([ECL](https://arxiv.org/pdf/2307.04136)).
- **→ Chọn logit-adjusted CE (đơn giản, không thêm siêu tham số đáng kể); so sánh với weighted CE.**

### 2.8 Công thức huấn luyện
- "Kiến trúc ít quan trọng hơn công thức huấn luyện khi cùng tài nguyên" ([ResNet strikes back](https://arxiv.org/abs/2110.00476)).
- Mixup/CutMix có thể **làm giảm** hiệu năng mô hình nhẹ (MobileNetV3, EfficientNet-B0) so với AugMix —
  kết quả từ tìm kiếm, **chưa xác định chính xác bài báo, cần tìm lại trước khi trích dẫn**.
- Shades of Gray (p=6) cải thiện phân loại dermoscopy đa nguồn; cũng dùng được làm color augmentation
  ([Barata et al. 2015](https://dblp.org/rec/journals/titb/BarataCM15)).
- Bài toán dermoscopy dựa vào tổ hợp kết cấu + màu, ép "shape bias" có thể có hại
  ([Lucieri et al.](https://arxiv.org/abs/2206.06466)) → khối đa tỉ lệ bắt kết cấu là hợp lý.
- Giải nhất SIIM-ISIC 2020: CV ổn định, ensemble đa dạng (backbone/độ phân giải/metadata)
  ([Ha et al.](https://arxiv.org/abs/2010.05351)).
- **→ Augmentation hình học + màu mạnh; Mixup/CutMix chỉ là ablation; EMA; ensemble 5 fold + TTA ở cuối.**

## 3. Kiến trúc đề xuất (bản sau nghiên cứu)

```
Ảnh 256 (Shades of Gray)          Metadata (tuổi, giới, vị trí, triệu chứng, modality, cờ missing)
  │                                    │  metadata dropout khi train
  Stem conv (C4-equivariant*)          MLP encoder → e
  Stage1-2: LesionBlock (DW đa tỉ lệ 7/5d2/3d3 + SE) ×2,×2       [*]: tùy chọn, ablation
  Stage3:   LesionBlock ×6  ◄── điều kiện hóa bằng e (FiLM/MetaBlock)  hoặc concat ở cuối (ablation)
  Stage4:   LesionBlock ×2 + 1–2 MHSA (rel-pos)
  ├─► Decoder FPN nhẹ → mask (Dice+BCE, chỉ ảnh có mask)
  ▼
  Attention pooling (bản đồ chú ý A, loss căn chỉnh A↔mask)  ⊕  GeM toàn ảnh
  ▼
  FC → 8 lớp  (logit-adjusted CE + label smoothing)
```
~5–8M tham số. Mọi thành phần sau baseline đều phải qua ablation.

## 4. Thứ tự thí nghiệm (ưu tiên theo mức bằng chứng & chi phí)

1. Baseline: SimpleCNN, ResNet-18 (từ đầu) — cùng pipeline, cùng split.
2. Công thức huấn luyện: augmentation, logit-adjusted CE, EMA, Shades of Gray.
3. Backbone LesionBlock (đa tỉ lệ + SE) so với ResNet-18 / ConvNeXt-nhỏ cùng ngân sách tham số.
4. + Nhánh phân vùng + attention pooling theo mask.
5. + Metadata: concat vs FiLM/MetaBlock; metadata dropout.
6. + MHSA stage 4.
7. + C4-equivariant.
8. Modality: điều kiện hóa vs BN theo miền.
9. Mixup/CutMix, độ phân giải 224/256/256→320.
10. Mô hình cuối: 5 fold + TTA, mở tập test 1 lần; trap test + Grad-CAM; balanced acc theo từng miền.
