# Nhật ký thí nghiệm

Bảng số liệu đầy đủ: `reports/experiments.md` (chạy `python scripts/collect_results.py` để cập nhật).
Mọi số liệu dưới đây là trên **fold 0 (validation)**; tập test chưa mở. Metric chính: balanced accuracy (bacc).

---

## E1 — Baseline (Kaggle T4×2, 21/11/2026) · kernel `dermnet-baselines`
- **Cấu hình:** ảnh 384, 256px train, 100 epoch, logit-adjusted CE tau=1, label smoothing 0.1, EMA, Shades of Gray.
- **Kết quả:** SimpleCNN 0.625 · ResNet-18 (từ đầu) 0.637 (đỉnh epoch 60 rồi giảm — overfit).
- **Phân tích:** `docs/baseline-analysis.md` — học tắt theo viền đen (recall NV có viền 0.21–0.31 vs 0.57–0.65),
  tau=1 khiến đoán DF 13–20% số ảnh, ảnh điện thoại yếu (0.38–0.49).
- **Ghi chú:** ~170 s/epoch; sau này phát hiện `channels_last` làm chậm ~6× trên GPU Turing.

## E2 — ResNet-18 + viền tối giả, tau 1 vs 0.75 (Kaggle, 22/11) · kernel `dermnet-fix1`
- **Mục đích:** kiểm chứng 2 bản sửa từ E1 (vignette augmentation; giảm tau).
- **Trạng thái:** đang chạy (ảnh 384, 100 epoch).

## E3 — DermNet v1 vs ResNet-18 cùng công thức (AWS g4dn.2xlarge, 22/11) · lượt `v1`
- **Công thức chung:** ảnh 288, 60 epoch, tau 0.75, vignette 0.4, metadata dropout 0.3, lấy mẫu ảnh điện thoại ×2.
- **r18_ref (ResNet-18):** bacc **0.593**, derm 0.581, điện thoại 0.578, F1 0.522, precision 0.492, DF% 2.7.
  So với E1: bacc thấp hơn nhưng F1/precision/ảnh điện thoại tốt hơn, hết đoán DF tràn lan
  (giảm tau + ít epoch + 288px trộn lẫn → E2 sẽ tách riêng tác động của tau).
- **dermnet_full lần 1:** loss NaN ở epoch 16 (đã đạt 0.522 ở epoch 14).
  Nguyên nhân: FPN của nhánh phân vùng cộng đặc trưng chưa chuẩn hóa → ~36.000, sát giới hạn fp16 (65.504).
  Sửa: BN cho mỗi nhánh vào FPN + chạy decoder ở fp32 (đo lại: 36.032 → 157); bỏ qua batch NaN thay vì dừng.
- **dermnet_full lần 2:** bacc **0.574** (best epoch 51), derm 0.540, điện thoại **0.720**, F1 0.501, AUC 0.894.
  → **Chưa thắng ResNet-18** (0.593): thua 4 điểm ở dermoscopy, thắng 14 điểm ở ảnh điện thoại.
  So sánh chưa công bằng: r18_ref không dùng metadata → phần thắng ở ảnh điện thoại có thể do metadata, không do kiến trúc.
- **Học tắt theo góc đen giảm dần** (recall NV dermoscopy có góc đen / không / chênh):
  E1 baseline 0.31 / 0.65 / 0.34 → r18_ref (+viền tối giả) 0.50 / 0.80 / 0.30 → dermnet_full (+attention theo mask) 0.57 / 0.80 / **0.24**.
- **DermNet học chưa tới (underfit), không phải overfit:** bacc cuối ≈ best (0.565 vs 0.574), train loss còn cao.
- **Kế hoạch E4 (ablation):** DermNet bỏ loss phụ · DermNet bỏ metadata · ResNet-18 + metadata · DermNet giảm điều chuẩn / lr cao hơn.

## Thay đổi quy trình huấn luyện (22/11, theo góp ý của thầy hướng dẫn)
- Thêm **early stopping** (`train.early_stop_patience`) và **huấn luyện nhiều giai đoạn** (`train.stages`):
  giai đoạn sau nạp lại checkpoint tốt nhất (`best.pt`) và train tiếp với lr nhỏ hơn (mặc định ×0.2),
  có thể tăng độ phân giải. Lý do: baseline ResNet-18 đạt đỉnh epoch 60 rồi giảm tới epoch 100 → phí GPU và overfit.
- Lưu ý: chọn "epoch tốt nhất" nhiều lần trên validation làm số validation lạc quan hơn → báo cáo cuối dùng tập test.

## E4 — Ablation DermNet (22/11, AWS + Kaggle)
- **Lần 1 (hỏng):** early stopping patience 10 cắt `e4_dn_noaux` ở epoch 18 (best epoch 8, bacc 0.512) — lịch lr cosine giữ lr cao
  ở nửa đầu nên val đi ngang, trong khi DermNet đạt đỉnh ở epoch 51. Kết quả không so sánh được → loại bỏ (lưu ở `e4_bad_earlystop`).
- **Sửa:** `train.early_stop_start: 0.7` — chỉ xét dừng sớm sau 70% số epoch. Chạy lại: AWS `e4_dn_noaux`, `e4_dn_lessreg`;
  Kaggle `e4_r18_meta`, `e4_dn_nometa` (kernel `e4-r18meta-dnnometa-v2`).

### Kết quả E2 + E4 (22/11 tối)
| Lượt | bacc | derm | điện thoại | F1 | DF% |
|---|---|---|---|---|---|
| E2 r18 + vignette, tau 1 (384, 100ep) | 0.615 | 0.602 | 0.499 | 0.467 | 12.2 |
| E2 r18 + vignette, tau 0.75 (384, 100ep) | 0.626 | 0.619 | 0.509 | **0.558** | 2.6 |
| E4 **ResNet-18 + metadata** (288, 60ep) | **0.623** | 0.597 | **0.730** | 0.535 | 3.7 |
| E3 DermNet đầy đủ | 0.574 | 0.540 | 0.720 | 0.501 | 4.4 |
| E4 DermNet giảm điều chuẩn | 0.554 | 0.515 | 0.707 | 0.485 | 3.9 |
| E4 DermNet bỏ metadata | 0.551 | 0.530 | 0.471 | 0.474 | 4.8 |
| E4 DermNet bỏ loss phụ | 0.542 | 0.509 | 0.618 | 0.458 | 5.1 |

**Kết luận E4:**
1. **Loss phụ (phân vùng + attention theo mask) có ích:** bỏ đi giảm ~3 điểm bacc → giữ.
2. **Metadata là nguồn tăng ở ảnh điện thoại, không phải kiến trúc:** ResNet-18 + metadata cũng đạt 0.730 trên ảnh điện thoại.
3. **Giảm điều chuẩn làm tệ hơn** → giả thuyết "underfit do điều chuẩn" bị loại.
4. **Phần thân (backbone) LesionBlock yếu hơn ResNet-18** khi train từ đầu: không metadata, derm 0.530 vs 0.581.
   → DermNet v2: thay backbone bằng khối residual kiểu ResNet (tự viết) + giữ SE, loss phụ, attention pooling, metadata.
5. **tau 0.75 tốt hơn tau 1:** bacc gần như nhau nhưng F1 +9 điểm, precision +6.5, DF% 12 → 2.6. Chốt tau = 0.75.
6. 384/100 epoch hơn 288/60 epoch ~3 điểm với ResNet-18 → mô hình cuối train dài hơn/độ phân giải cao hơn.

**Đính chính (học tắt viền đen):** trước đây tôi gán việc recall NV có viền đen tăng 0.31 → 0.50 cho augmentation viền tối giả.
E2 cho thấy **riêng viền tối giả (tau 1) không giúp** (0.24 / 0.66, chênh 0.42); mức tăng chủ yếu do **giảm tau** (mô hình đoán NV nhiều hơn).
Chênh lệch còn ~0.30 ở ResNet-18 và ~0.22–0.26 ở DermNet → attention theo mask có giảm nhẹ học tắt, nhưng chưa giải quyết được.

## E5 — DermNet v2 (22/11 đêm)
- v2 = backbone residual 3×3 tự viết (ResNet-C stem, ResNet-D shortcut, Kaiming, BN γ=0) + SE + đa tỉ lệ (dilation)
  + 1 attention block + nhánh phân vùng + attention pooling + metadata. Lần thử đầu: Kaiming áp cả nhánh đầu ra →
  logit phân vùng ~32, attention dồn 1 điểm → sửa: Kaiming chỉ cho thân mạng, lớp cuối nhánh đầu ra = 0.
- Epoch 10 dẫn r18_meta (0.532 vs 0.501) nhưng epoch 48 thua (0.582 vs 0.623) → **các phần thêm vào thân mạng đang hại**.
- Máy Spot bị AWS thu hồi lúc 21:15–21:22 (tự khởi động lại, IP đổi) → thêm `scripts/autoresume.sh` (@reboot).
- Dừng các ablation còn lại của v2 (FiLM, plainblocks) → chuyển sang E6.

## E6 — Xây từng bước (22/11 đêm, AWS On-Demand + Spot)
Phương pháp: dựng **nền = residual tự viết cấu hình giống hệt ResNet-18 + metadata** (`e6_base`, 11.19M tham số, khớp
`e4_r18_meta`), rồi **mỗi thí nghiệm thêm đúng 1 thành phần**: `e6_heads` (phân vùng + attention pooling), `e6_se`,
`e6_ms` (đa tỉ lệ), `e6_attn` (self-attention stage 4), `e6_resnetd` (stem/shortcut/γ=0). Chỉ giữ thành phần làm tăng điểm.

| Thí nghiệm | bacc | derm | điện thoại | F1 | so với nền |
|---|---|---|---|---|---|
| e6_ms (+ đa tỉ lệ) | **0.627** | **0.600** | **0.737** | **0.544** | +0.9 |
| e6_heads (+ phân vùng + attention pooling) | 0.625 | 0.598 | 0.686 | 0.543 | +0.8 |
| e6_resnetd (+ mẹo ResNet-C/D) | 0.621 | 0.590 | 0.727 | 0.527 | +0.3 |
| **e6_base** (≈ ResNet-18 + meta, tự viết) | 0.618 | 0.592 | 0.724 | 0.534 | — |
| e6_se (+ SE) | 0.591 | 0.558 | 0.685 | 0.525 | **−2.7** |
| e6_attn (+ self-attention stage 4) | 0.562 | 0.532 | 0.664 | 0.469 | **−5.6** |
| (đối chứng) ResNet-18 + meta thư viện | 0.623 | 0.597 | 0.730 | 0.535 | |
| (E5) DermNet v2 không metadata | 0.576 | 0.563 | 0.513 | 0.504 | |

**Kết luận E6:** nguyên nhân v1/v2 thua là **self-attention (−5.6) và SE (−2.7)** — cả hai đều cần nhiều dữ liệu/pretrain.
Đa tỉ lệ và nhánh phân vùng + attention pooling có ích nhưng nhỏ (+0.8–0.9) → cần lặp nhiều seed để chắc chắn
(đang chạy `e4_r18_meta_seed2` để đo dao động ngẫu nhiên).

## E7 — Kiểm chứng nhiều seed (đêm 22–23/11, AWS Spot)
DermNet cuối = nền residual + đa tỉ lệ + phân vùng + attention pooling + metadata (11.36M), 3 seed;
đối chứng ResNet-18 + meta (seed 42, seed 3; seed 2 chưa lấy được do upload lượt e6spot lỗi).

| | bacc | derm | điện thoại | F1 | precision | AUC | recall MEL | ác tính bị bỏ sót |
|---|---|---|---|---|---|---|---|---|
| **DermNet cuối** (3 seed) | 0.620±0.009 | 0.592±0.009 | 0.732±0.017 | **0.548±0.003** | **0.521±0.002** | 0.904 | **0.640** | **21.0%** |
| ResNet-18 + meta (2 seed) | 0.616±0.011 | 0.588±0.012 | 0.719±0.014 | 0.532±0.005 | 0.503±0.004 | 0.908 | 0.608 | 22.8% |

- **Dao động giữa các seed ~1 điểm bacc** → chênh bacc +0.4 nằm trong nhiễu, nhưng **F1 (+1.6) và precision (+1.8) tách bạch**
  (seed tệ nhất của DermNet vẫn hơn seed tốt nhất của ResNet-18). Recall melanoma +3.2 điểm, bỏ sót ác tính ít hơn 1.8 điểm.
- Học tắt góc đen **chưa cải thiện** (chênh recall NV 0.28 vs 0.23) → attention pooling chưa giải quyết được vấn đề này.

## Mô hình cuối (23/11, 5 máy AWS song song)
`final_dn_f0..f4`: DermNet cuối, dữ liệu 384, giai đoạn 1 = 60 epoch 256px (early stop sau 70%), giai đoạn 2 = nạp best.pt,
lr ×0.2, 15 epoch 320px. Đánh giá cuối: `scripts/evaluate.py` (ensemble 5 fold + TTA 8 phép) — tập test chỉ mở 1 lần.
Chạy thử evaluate trên validation (3 seed fold 0): TTA/ensemble seed giúp AUC (0.897 → 0.911) nhưng bacc ±0.5.

## E8 — Câu hỏi phụ (23/11, Kaggle)
So với `e7_dn_final` (0.627): `e8_dn_metadrop05` (metadata dropout 0.5), `e8_dn_film` (FiLM vs concat),
`e8_dn_tau05` (tau 0.5), `e8_dn_vig08` (viền tối giả p=0.8).

## Sự cố vận hành & bài học
- `channels_last` chậm ~6× trên T4/RTX 3050 → mặc định tắt (`train.channels_last: false`).
- Script AWS ghi sai exit code (`$?` bị ghi đè bởi `$(date)`) → đã sửa bằng `rc=$?` ngay sau lệnh.
- `pgrep -f` khớp nhầm phiên SSH của chính mình; đóng tmux làm r18_ref bị SIGHUP ở epoch 24 → resume từ checkpoint, không mất dữ liệu.
- Tốc độ: Kaggle T4 (channels_last, 384) ~170 s/epoch · AWS T4 8 vCPU (288) 41 s/epoch ResNet-18, 69–73 s/epoch DermNet.

## E9 — Cải thiện thêm trên công thức cuối (fold 0, 23/11)

**Điểm xuất phát:** final_dn 5 fold (data 384, 60 ep 256px → 15 ep 320px): val bacc 0.638 / 0.638 / 0.652 / 0.665 / 0.668,
OOF gộp **0.652**. *Không so 0.652 với E7 (0.620)*: 0.652 là trung bình 5 fold, E7 chỉ đo fold 0 (fold 3, 4 dễ hơn).
So đúng trên fold 0: final_dn 0.638 vs e7_dn_final 0.627 cùng seed (+1,1 điểm) hoặc vs TB 3 seed 0.620 (+1,8).
Giai đoạn 2 tăng ở cả 5 fold (+0.5..+1.7 điểm), nhưng chưa tách được nguyên nhân: ảnh 320px, khởi động lại lr,
hay chỉ do thêm 15 epoch → e9_s2same (giai đoạn 2 giữ 256px) và e9_hires sẽ trả lời; chưa khẳng định là nhờ độ phân giải.
Mỗi fold chỉ ~1,1 h trên T4. Lớp yếu: SCC 0.36, BKL 0.56, MEL 0.59.

**Đối chứng:** final_dn_fold0 (seed 42) = 0.638; e9_ref_s2 (seed 2) để đo nhiễu. Mỗi biến thể chạy 2 seed (42, 2)
vì độ lệch giữa seed ~0.009 (E7) — chênh dưới ~0.01 coi là nhiễu.

| Thí nghiệm | Thay đổi | Lý do |
|---|---|---|
| e9_mix | CutMix/MixUp p=0.5 (α=1, 50/50), tắt ở giai đoạn 2 | điều chuẩn mạnh, hiệu quả khi train từ đầu với ít dữ liệu; mask & metadata trộn theo |
| e9_mix_long | như trên + 100 epoch giai đoạn 1 | trộn ảnh làm bài toán khó hơn → thường cần train lâu hơn |
| e9_kd | distillation born-again: thầy = final_dn_fold0, kd_w 0.5, T 2 | thầy cùng kiến trúc, train từ đầu trên CÙNG tập train → không rò val/test, không dữ liệu ngoài |
| e9_hires | thêm giai đoạn 3: 10 ep ở 384px | nối tiếp xu hướng 256→320 |
| e9_deep | depths [3,4,6,3] | thêm dung lượng (cỡ ResNet-34) |

Nhãn mềm của thầy: `scripts/make_teacher.py` → `teachers/final_dn_fold0.csv` (acc trên train 0.815, độ tự tin TB 0.55
— đủ "mềm" để mang thông tin lớp nào giống lớp nào). Lưu ý: lấy OOF 5 fold làm thầy sẽ rò rỉ (các fold 1–4 đã thấy
ảnh val fold 0) nên không dùng.

Thêm 2 lượt đối chứng: **e9_s2same** (giai đoạn 2 vẫn 256px) và **e9_r34** (ResNet-34 + metadata, 21,3M — cùng cỡ
với e9_deep 21,5M; e9_deep phải so với ResNet-34, không phải ResNet-18).

Chạy trên 5 máy AWS ngay sau lượt ResNet-18 (switch_queue): e9a = mix_long, mix, kd_s2 · e9b = deep, kd ·
e9c = deep_s2, hires · e9d = hires_s2, ref_s2, s2same · e9e (Spot) = mix_long_s2, mix_s2, r34.

### Luật chọn — chốt TRƯỚC khi có kết quả (23/11, ~11:45, chưa lượt E9/E8 nào xong)

1. **Đối chứng** = {final_dn_fold0 (0.638, seed 42), e9_ref_s2 (seed 2)}.
2. **Một hướng E9 được giữ** khi CẢ HAI: (a) trung bình 2 seed ≥ trung bình đối chứng + 0,015; (b) cả 2 seed đều cao hơn
   cả 2 seed đối chứng. (5 hướng × 2 seed, nhiễu ~1 điểm → riêng may rủi cũng dễ có một hướng "+1".)
3. **E8** (1 seed, công thức E7 288px/60 ep, đối chứng = 3 seed e7_dn_final 0.627/0.610/0.622): chỉ giữ khi
   ≥ TB e7 + 0,015 **và** cao hơn seed tốt nhất (0.627). Chỉ đạt một nửa → ghi là "gợi ý", không đưa vào mô hình cuối.
   Riêng metadata dropout 0.5 có thể giữ vì lý do demo (chịu thiếu metadata) nếu bacc không giảm quá 0,01 — ghi rõ là đánh đổi.
4. **Mạng sâu** chỉ được tính là thắng nếu hơn cả đối chứng **và** DermNet sâu > ResNet-34 (e9_r34) với cùng công thức.
5. **Distillation báo cáo thành một dòng riêng**, tách khỏi phép so kiến trúc (hoặc ResNet-18 cũng được học từ thầy
   ResNet-18 của chính nó).
6. **Chạy lại 5 fold = kiểm chứng tổ hợp**: các hướng thắng ghép lại có thể không cộng dồn. Mô hình mới chỉ thay
   final_dn khi **cao hơn ở ≥ 4/5 fold** (so từng fold); nếu không → giữ final_dn.
7. **Công bằng kiến trúc**: mọi thay đổi công thức train (CutMix, train lâu, ảnh lớn) được giữ thì ResNet-18 cũng chạy
   lại 5 fold với ĐÚNG công thức đó (gấp đôi thời gian: mạng sâu ~×1,5, 100 epoch ~×1,6 → có thể ≥ 3 h/fold/mô hình).
   Không đủ thời gian → phép so chính DermNet vs ResNet-18 giữ ở công thức hiện tại (đã công bằng), E9 trình bày
   thành phần "cải tiến thêm", không dùng để khẳng định kiến trúc tốt hơn.
8. Tập test chỉ mở sau bước 6, một lần, cho đúng các mô hình đã chốt trên validation.

### E9-lit — So với kiến trúc trong các bài báo (Kaggle, fold 0, công thức final)

Số liệu trong bài báo không so thẳng được (họ dùng ImageNet pretrain, khác tập dữ liệu/số lớp/cách chia — thường chia
theo ảnh chứ không theo tổn thương — và thường báo accuracy). Thay vào đó chạy lại các kiến trúc phổ biến **trên đúng
dữ liệu, cách chia, công thức của mình, train từ đầu** (torchvision `weights=None`, cùng nhánh metadata ghép ở head):

| Config | Kiến trúc | Tham số | Ghi chú |
|---|---|---|---|
| final_r18_f0 | ResNet-18 + meta | 11,2M | đối chứng chính (đã có) |
| e9_r34 | ResNet-34 + meta | 21,3M | đối chứng cùng cỡ cho e9_deep (AWS) |
| e9_effb0 | EfficientNet-B0 + meta | 4,0M | hay dùng nhất ở ISIC 2019–2020 (Kaggle) |
| e9_mnv3 | MobileNetV3-Large + meta | 4,2M | hay dùng trong bài ứng dụng di động (Kaggle) |

ConvNeXt-Tiny không chạy: train từ đầu cần lịch rất dài, cùng số epoch dễ bị thiệt → so không công bằng.
Mỗi kiến trúc 1 seed → chỉ để định vị (nhiễu ~1 điểm), không áp luật chọn.

## KẾT QUẢ CHÍNH — DermNet vs ResNet-18, 5 fold, cùng công thức (validation, 23/11)

Công thức chung: data 384, metadata ghép ở head, logit-adjusted CE tau 0.75, 60 ep 256px → 15 ep 320px từ best.pt,
early stop sau 70%. Chỉ khác kiến trúc.

| Fold | DermNet | ResNet-18 | Chênh |
|---|---|---|---|
| 0 | 0.6382 | 0.6376 | +0.0007 |
| 1 | 0.6379 | 0.6168 | +0.0211 |
| 2 | 0.6519 | 0.6379 | +0.0140 |
| 3 | 0.6646 | 0.6494 | +0.0152 |
| 4 | 0.6683 | 0.6558 | +0.0125 |
| **TB ± sd** | **0.652 ± 0.014** | 0.640 ± 0.015 | **+0.013 ± 0.008** |

Các chỉ số khác (TB 5 fold, DermNet vs ResNet-18): F1 macro 0.557 vs 0.532 · precision 0.523 vs 0.501 ·
bacc dermoscopy 0.625 vs 0.614 · bacc ảnh điện thoại 0.658 vs 0.630 · recall MEL 0.588 vs 0.570.

- DermNet hơn ở **5/5 fold**; t-test ghép cặp t=3.81, df=4, p=0.019; sign test một phía p=0.031.
- **Fold 0 là fold đã dùng để thiết kế kiến trúc (E3–E8)**, nên nếu có thiên lệch chọn lựa thì nó nằm ở fold 0 — nhưng
  chênh ở fold 0 lại nhỏ nhất (~0). Bằng chứng chính đến từ fold 1–4, nơi không có quyết định thiết kế nào được đưa ra.
- Mức cải thiện khiêm tốn (~1,3 điểm bacc, ~2,4 điểm F1) — báo cáo đúng mức này, chưa phải kết quả test.

## E8 — kết luận theo luật đã chốt (1 seed, 288px/60 ep; ngưỡng giữ: ≥ 0.635 và > 0.627)

| Config | bacc | clinical | Kết luận |
|---|---|---|---|
| e8_dn_film | 0.625 | 0.747 | không giữ (≈ đối chứng; clinical nhỉnh hơn → "gợi ý") |
| e8_dn_metadrop05 | 0.617 | 0.755 | không giữ — xem dưới |
| e8_dn_vig08 | 0.618 | 0.714 | không giữ |
| e8_dn_tau05 | 0.602 | 0.753 | không giữ (F1 0.582 cao nhất, nhưng bacc giảm — đánh đổi recall lấy precision) |

Metadata dropout 0.5 — kiểm tra lý do demo (đánh giá val fold 0, TTA, xoá metadata của MỌI ảnh):

| | bacc có meta | bacc không meta | clinical không meta |
|---|---|---|---|
| e7_dn_final (dropout 0.3) | 0.625 | **0.598** | **0.490** |
| e8_dn_metadrop05 | 0.613 | 0.577 | 0.456 |

→ Dropout 0.5 **còn kém hơn cả khi thiếu metadata** (1 seed) → không giữ, kể cả với lý do demo. Mất metadata vẫn làm
ảnh điện thoại sụt mạnh (0.72 → 0.49) → demo phải hỏi tuổi/vị trí/triệu chứng.

## E9 — kết luận theo luật đã chốt (fold 0, 2 seed; đối chứng final_dn 0.6382 + e9_ref_s2 0.6393 → ngưỡng TB ≥ 0.654, cả 2 seed > 0.6393)

| Hướng | seed 42 | seed 2 | TB | Kết luận |
|---|---|---|---|---|
| **hires** (+ giai đoạn 3: 10 ep 384px, lr ×0.2) | **0.668** | **0.660** | **0.664** | **GIỮ** |
| kd (distillation từ final_dn) | 0.639 | 0.636 | 0.638 | không giữ (F1 +1) |
| deep (depths 3-4-6-3, 21.5M) | 0.629 | 0.643 | 0.636 | không giữ |
| mix (CutMix/MixUp, 60 ep) | 0.637 | 0.631 | 0.634 | không giữ |
| mix_long (CutMix, 100 ep) | 0.646 | (đang chạy) | | |
| s2same (giai đoạn 2 giữ 256px) | 0.621 | 0.626 | 0.624 | lượt giải thích: thấp hơn đối chứng 2 seed (0.639) |

- **Lợi ích của giai đoạn 2/3 đến từ độ phân giải, không phải từ thêm epoch / khởi động lại lr:** giai đoạn 2 ở 256px
  (s2same) không tăng (0.621 ≈ giai đoạn 1); 256→320 +1.5; 320→384 thêm +2.5 (e9_hires).

## MÔ HÌNH CUỐI MỚI — giai đoạn 3 ở 384px cho CẢ DermNet và ResNet-18 (luật 6 + 7), 5 fold, validation (23/11 17h)

Cách chạy: tiếp từ best.pt của final_dn / final_r18 (scripts/prep_stage3.py + run_stage3.sh), 10 ep 384px lr 8e-5 —
đúng quy trình của e9_hires. Kết quả: experiments/final384/ (Kaggle dermnet-aws-fin384f0..f3; fold 4 nằm ở f1/f3).
**Thiên lệch cần ghi:** chạy tiếp + chọn epoch tốt nhất trên val ⇒ bản mới không thể thấp hơn bản cũ trên val
(fold 2: giai đoạn 3 không cải thiện → giữ nguyên checkpoint cũ). Mức tăng thật lấy theo e9_hires (2 lượt độc lập) và tập test.
Thiên lệch này như nhau cho DermNet và ResNet-18 → so sánh giữa hai kiến trúc vẫn công bằng.

| Fold | DermNet cũ | **DermNet 384** | ResNet-18 cũ | **ResNet-18 384** | Chênh 384 | Ensemble DN+R18 384 |
|---|---|---|---|---|---|---|
| 0 | 0.638 | 0.652 | 0.638 | 0.650 | +0.002 | 0.668 |
| 1 | 0.638 | 0.647 | 0.617 | 0.627 | +0.021 | 0.651 |
| 2 | 0.652 | 0.652 | 0.638 | 0.639 | +0.013 | 0.663 |
| 3 | 0.665 | 0.683 | 0.649 | 0.663 | +0.020 | 0.684 |
| 4 | 0.668 | 0.674 | 0.656 | 0.659 | +0.015 | 0.683 |
| **TB** | 0.652 | **0.662** | 0.640 | **0.648** | **+0.014 ± 0.007 (5/5)** | **0.670** |

- Luật 6: DermNet 384 > DermNet cũ ở 4/5 fold (fold 2 hoà) → **DermNet 384 thay final_dn**. ResNet-18 384 > cũ 5/5.
- DermNet 384 vs ResNet-18 384 (TB 5 fold): derm 0.635 vs 0.624 · ảnh điện thoại 0.668 vs 0.628 · F1 0.560 vs 0.532 ·
  **AUC 0.918 vs 0.924 (ResNet-18 nhỉnh hơn — báo cáo trung thực)**.
- Ensemble "hệ thống" (DermNet 384 + ResNet-18 384, trung bình xác suất, thành viên chốt trước): 0.670, ≥ DermNet 384 ở 5/5 fold
  (+0.8). Báo cáo thành dòng riêng.

## TTA khi đánh giá — chọn trên val fold 0 (e9_hires, e9_hires_s2; dữ liệu bản 512)

TTA không giúp bacc rõ (−0.9..+1.0 tuỳ seed), AUC tăng đều (+0.3..+0.7). Thêm tỉ lệ 320px luôn hại (−1..−2).
TTA 8 phép ở tỉ lệ ×1.0 và ×1.167 (384+448): bacc TB 0.670 vs 0.665 không TTA, AUC 0.922 vs 0.917.
→ **Chốt cho đánh giá test: `--scales 1.0,1.167 --variant 512`** (chọn trước khi mở test).
Lưu ý nhiễu: cùng checkpoint, đọc ảnh từ bản 512 (thu nhỏ) thay vì bản 384 → bacc đổi 0.668 → 0.675 (±0.7 chỉ do resize).

## E10 — giai đoạn 4 ở 448px (dữ liệu bản 512) — ĐẠT LUẬT (sát ngưỡng), 23/11 17:53
data/processed512: cạnh ngắn 512, cách chia lấy nguyên từ bản 384 (đã kiểm tra khớp 100%); 38% ảnh gốc < 512px
(HAM10000 600×450) nên chọn 448. e10_448 / e10_448_s2 chạy tiếp từ e9_hires / e9_hires_s2 (lr 1.6e-5). Luật như E9.

Kết quả (đối chứng = e9_hires 0.6678 / e9_hires_s2 0.6604 → ngưỡng TB ≥ 0.6791, cả 2 seed > 0.6678):

| | seed 42 | seed 2 | TB |
|---|---|---|---|
| e10_448 (epoch tốt nhất — cách tính của luật) | 0.6855 | 0.6761 | **0.6808 → đạt** |
| epoch cuối của giai đoạn 4 (cách chặt hơn) | 0.685 | 0.671 | 0.678 (thiếu 0.001) |
| khoảng bacc của 10 epoch giai đoạn 4 | 0.679–0.685 | 0.666–0.676 | |

- Cả 10/10 epoch giai đoạn 4 của cả 2 seed đều cao hơn điểm xuất phát (+1.0..+1.7) → lợi ích không phải do chọn epoch.
  Derm 0.662 / 0.650 (cao nhất). Báo cáo ghi rõ "đạt sát ngưỡng".
- Thiên lệch "chạy tiếp + chọn epoch tốt nhất" như ở bản 384 — ngưỡng +0.015 bù một phần.
- → Chạy giai đoạn 4 (448px) cho CẢ DermNet và ResNet-18, 5 fold (luật 6, 7): configs final_dn448_f*, final_r18_448_f*,
  lượt fin448f0..f3 (23/11 ~18:00). Lưu ý vận hành: bản prep_stage3.py cũ (chỉ nhận 2 giai đoạn) còn trên f0/f1 làm
  lần chạy đầu ở 2 máy này thoát exit=1 ngay → đã chép bản mới và chạy lại (dataset Kaggle fin448f0/f1 bản đầu là rỗng).

## TTA cho mô hình 448px — CHỌN LẠI trước khi mở test (23/11 ~18:40, val fold 0, e10_448 / e10_448_s2)

| | seed 42 | seed 2 | AUC TB |
|---|---|---|---|
| 448 không TTA | 0.6855 | 0.6761 | 0.920 |
| TTA 448 | 0.6706 | 0.6675 | 0.923 |
| TTA 384+448 | 0.6731 | 0.6648 | 0.922 |
| TTA 448+512 | 0.6748 | 0.6746 | 0.924 |
| TTA 384+448+512 | 0.6758 | 0.6701 | 0.924 |

TTA giảm bacc ở mọi cấu hình, cả 2 seed (−0.1..−1.5); AUC chỉ +0.2..+0.4. (Số "không TTA" lạc quan nhẹ do chọn epoch trên
chính val này, ~0.3 điểm theo dao động 10 epoch cuối — nhỏ hơn mức giảm.)
→ **THAY lựa chọn TTA ở mục trên: thước đo chính trên test = KHÔNG TTA** (từng mô hình + ensemble 5 fold);
TTA chỉ là dòng phụ (để báo AUC), tỉ lệ ×1.0 và ×1.143 (448+512) nếu mô hình cuối là 448px, ×1.0 và ×1.167 nếu là 384px.
Quyết định này đưa ra khi tập test CHƯA mở.

## Huỷ các lượt train dài (23/11 ~18:50, theo quyết định của người dùng)
e9_long150, e9_long150_s2, e9_mix_200, e9_mix_200_s2: không chạy. Lý do: dù thắng cũng không kịp áp vào mô hình cuối
(luật 7 → train lại 5 fold × 2 mô hình với lịch dài + giai đoạn 384/448, >50 giờ GPU). Câu hỏi "train lâu có giúp không"
chỉ trả lời bằng cặp e9_mix (60 ep) vs e9_mix_long (100 ep), 2 seed. Trên máy: config đổi tên *.yaml.disabled
(long150 dừng ở epoch 15, mix_200 ở epoch 64 — bỏ). Giữ e9_mix_long_s2 và e9_r34.

## Chốt kết quả 448px, 5 fold (23/11 ~19:45) — trước khi mở test
| Fold | DN 384 | DN 448 | R18 384 | R18 448 | Ensemble DN+R18 448 |
|---|---|---|---|---|---|
| 0 | 0.652 | 0.667 | 0.650 | 0.652 | 0.668 |
| 1 | 0.647 | 0.647 | 0.627 | 0.618 | 0.645 |
| 2 | 0.652 | 0.653 | 0.639 | 0.654 | 0.657 |
| 3 | 0.683 | 0.695 | 0.663 | 0.669 | 0.694 |
| 4 | 0.674 | 0.677* | 0.659 | 0.662 | 0.684 |
| TB | 0.662 | **0.668** | 0.648 | 0.651 | 0.670 |
- Luật 6: DN 448 > DN 384 ở 4/5 (fold 1 chỉ +0.0002; *fold 4: giai đoạn 4 không cải thiện, best vẫn là checkpoint 384 —
  +0.003 chỉ do đọc ảnh từ bản 512). Thực chất 3 fold tăng rõ, TB ~+0.6 → đạt theo câu chữ, mức tăng nhỏ.
- DN 448 vs R18 448: +0.017 ± 0.012, 4/5 (fold 2 hoà), t-test p=0.03. derm +1.5 · clinical +4.8 · F1 +3.3 · prec +3.0 ·
  recall MEL +1.9 · AUC −0.3 (R18 nhỉnh). Ensemble DN+R18 chỉ +0.15 so với DN 448 → không đáng kể.
- E9 bổ sung: mix_long_s2, r34, s2same_s2 đã xong (xem experiments/final448/e9*).

## E11 — thử thêm kiến trúc/huấn luyện (23/11 ~19:45, người dùng yêu cầu trước khi mở test)
Fold 0, công thức 2 giai đoạn (60@256 → 15@320), 2 seed. **Luật như E9 (chốt trước):** đối chứng final_dn 0.6382 + e9_ref_s2
0.6393 → giữ khi TB ≥ 0.6537 VÀ cả 2 seed > 0.6393. Riêng e11_hr320 (kết thúc ở 384px) so với e9_hires / e9_hires_s2
(0.6678 / 0.6604) → ngưỡng TB ≥ 0.6791, cả 2 seed > 0.6678. Hướng thắng → chạy công thức đầy đủ (384 + 448) 5 fold.
| Config | Thay đổi |
|---|---|
| e11_wide(_s2) | dims 80-160-320-640 (17.7M) |
| e11_dp(_s2) | drop_path 0.1 |
| e11_seg(_s2) | seg_w 1.0, align_w 0.4 (gấp đôi loss phụ) |
| e11_msall(_s2) | đa tỉ lệ (dilation) ở cả 4 stage (mặc định stage 3–4) |
| e11_hr320(_s2) | 60 ep 320px → 15 ep 384px (ảnh lớn ngay từ đầu) |
Máy: f0 e11a (wide, dp) · f1 e11b (wide_s2, dp_s2) · f2 e11c (hr320, seg) · f3 e11d (hr320_s2, seg_s2) · f4 spot e11e (msall ×2).
IP của 3 máy fold đổi sau khi bật lại (đã cập nhật ~/.ssh/config). f4 đã tự chạy lại hàng chờ e9f cũ 17 phút → đã dừng.

## E9-lit — KẾT QUẢ: định vị so với kiến trúc trong các bài báo (fold 0, công thức 2 giai đoạn, 1 seed, 23/11 20h)

Cùng dữ liệu, cách chia, công thức (60 ep 256px → 15 ep 320px), cùng nhánh metadata; tất cả train từ đầu.

| Kiến trúc | Tham số | bacc | F1 | precision | dermoscopy | điện thoại | AUC |
|---|---|---|---|---|---|---|---|
| **DermNet** (final_dn_fold0) | 11,4M | **0.638** | **0.562** | **0.533** | 0.609 | 0.705 | 0.905 |
| ResNet-18 (final_r18_fold0) | 11,2M | 0.638 | 0.533 | 0.507 | **0.610** | 0.705 | **0.916** |
| EfficientNet-B0 (e9_effb0) | 4,0M | 0.629 | 0.541 | 0.519 | 0.603 | 0.659 | 0.899 |
| MobileNetV3-Large (e9_mnv3) | 4,2M | 0.598 | 0.512 | 0.493 | 0.567 | 0.684 | 0.899 |
| ResNet-34 (e9_r34) | 21,3M | 0.620 | 0.531 | 0.502 | 0.595 | 0.728 | 0.895 |
| DermNet sâu (e9_deep, 2 seed) | 21,5M | 0.629 / 0.643 | 0.539 / 0.559 | | | | |

- Chỉ để định vị (1 seed, nhiễu ~1 điểm). Ở fold 0 DermNet và ResNet-18 hoà về bacc — đúng như bảng 5 fold (chênh fold 0 ≈ 0);
  phép so có ý nghĩa thống kê là bảng 5 fold.
- DermNet có F1 và precision cao nhất; AUC thấp hơn ResNet-18 (cùng xu hướng với bảng 5 fold bản 384).
- Mô hình nhẹ (EfficientNet-B0, MobileNetV3) train từ đầu kém hơn — phù hợp với nhận xét chúng phụ thuộc pretrain nhiều.
- To hơn không tự động tốt hơn khi train từ đầu với ~19k ảnh: ResNet-34 (0.620) < ResNet-18 (0.638).
  Cùng cỡ ~21M, DermNet sâu (TB 0.636) > ResNet-34 (0.620), nhưng DermNet sâu không hơn DermNet thường → giữ bản 11M.

### E11 — kết quả từng phần (23/11 ~21:30)
| | seed 42 | seed 2 | Kết luận |
|---|---|---|---|
| e11_wide | 0.644 | (≈0.62, đang chạy xong) | gần như chắc không đạt (seed 2 cần ≥ 0.664) |
| e11_msall | 0.636 | DỪNG ở epoch ~15 | không đạt: seed 2 cần ≥ 0.671 — không khả thi → lấy máy f4 cho E12 |
| e11_hr320, e11_dp, e11_seg | đang chạy | | |

## E12 — THÊM DỮ LIỆU cho lớp yếu từ ISIC Archive (23/11 ~21:35; người dùng cho phép dữ liệu ngoài, chỉ cấm pretrain)
- scripts/fetch_isic_extra.py: SCC (NOS / invasive / in situ), AK, DF, VASC (diagnosis_2 vascular); ảnh dermoscopy +
  "clinical: close-up" (bỏ ảnh TBP). Bỏ ảnh đã có trong ISIC 2019 (1987) và cùng lesion_id với ISIC 2019 (91).
- scripts/preprocess_extra.py: **ISIC Archive chứa lại chính PAD-UFES-20** (attribution "Federal University of Espírito
  Santo (UFES)", 922 ảnh — dHash khoảng cách 0 với ảnh PAT_* của mình, cùng nhãn) → loại toàn bộ theo attribution.
  Lọc trùng gần dHash ≤ 2 với TOÀN BỘ bộ gốc (train/val/test) → bỏ 314. Ngưỡng chọn bằng mắt: 0–2 cùng ảnh; 3–6 khác tổn thương.
- Giữ **3982 ảnh** (SCC 2002, AK 1087, DF 407, VASC 486; dermoscopy 3302, clinical 680), split="extra", fold=-2;
  71% xác nhận mô bệnh học; giấy phép CC-0/CC-BY/CC-BY-NC (data/processed*/extra_sources.csv).
- load_split(..., extra=True) thêm ảnh extra vào TRAIN mọi fold; val/test KHÔNG đổi (đã kiểm tra). Mặc định extra=False.
  metadata gốc giữ nguyên từng dòng (bản sao: metadata.before_extra.csv).
- Thiết kế (luật như E9, chốt trước): e12_extra(_s2) = e9_hires(_s2) + data.extra → chạy tiếp giai đoạn 4 448px
  (e12_448(_s2)) — đúng quy trình của đối chứng e10_448 (0.6855) / e10_448_s2 (0.6761) → ngưỡng TB ≥ 0.6958,
  cả 2 seed > 0.6855. Theo dõi thêm recall SCC/AK/DF/VASC. Máy: f4 (seed 42, e12a), f1 (seed 2, e12b, sau wide_s2).
- Nếu đạt: DermNet VÀ ResNet-18 train lại từ đầu 5 fold với dữ liệu extra (luật 7).

### E12 — seed 42 tới giai đoạn 3 (384px): 0.6908 (derm 0.667, clin 0.748, F1 0.594, AUC 0.928) vs e9_hires 0.6678
Giai đoạn 4 (448px) của seed 42 lỗi ngay (exit=1): bản 512 tải lên f4 thiếu thư mục masks/ (lỗi vận hành) → chạy lại
giai đoạn 4 trên f1 từ best.pt giai đoạn 3 (lấy từ Kaggle dermnet-aws-e12a) — lượt e12c.
Theo lớp (seed 42, 384px, so với e9_hires): DF recall 0.73→0.90 (+0.17; chỉ 41 ảnh val ≈ 7 ảnh — góp ~2.1/2.3 điểm bacc),
VASC +0.05, BCC/BKL +0.03; **SCC recall 0.40→0.34** (precision 0.33→0.38), AK 0.69→0.65. SCC giảm ở ảnh điện thoại
(0.36→0.18, 33 ảnh), dermoscopy ~giữ (0.41→0.39). SCC nhầm chủ yếu thành BCC (46) và AK (29).
Chỉnh ngưỡng riêng SCC (5 fold DN448, nested): không tăng bacc — chỉ đổi recall lấy precision (b=+1.0: recall 0.64, prec 0.15, bacc −1.1).

## E13 (dữ liệu, CHƯA dùng) — MEL/BCC/BKL từ ISIC Archive: 15178 ảnh sạch sau khi bỏ 1132 ảnh PAD-UFES và 1404 trùng gần
(split="extra_e13", data/raw/isic_extra_e13). Train mỗi fold nếu dùng cả E12+E13: 38105 ảnh.

## E14 — head phụ cho nhóm tế bào sừng (BCC/SCC/AK) TRONG CÙNG MỘT MẠNG (23/11 ~23:40, chốt trước khi chạy)
Yêu cầu: chỉ được 1 mô hình → không dùng mạng chuyên gia riêng. DermNet thêm model.kc_head (Linear trên cùng vector đặc
trưng, +3267 tham số). Train: loss = loss cũ + kc_w·CE_LA(3 lớp, prior trong nhóm) chỉ trên ảnh BCC/SCC/AK (kc_w 0.5).
Suy luận: P(BCC/SCC/AK) = P(nhóm, head chính) × P(lớp | nhóm, head phụ); các lớp khác và tổng xác suất nhóm giữ nguyên
(đã kiểm thử). Checkpoint cũ vẫn nạp được (kc_head mặc định tắt).
Config e14_kc(_s2) = e12_extra(_s2) + kc_head → giai đoạn 4 e14_kc_448(_s2). **Đối chứng = E12** (cùng dữ liệu extra).
Luật như E9 (2 seed, TB ≥ TB(E12) + 0.015, cả 2 seed > seed tốt nhất của E12) **VÀ** báo cáo recall SCC; nếu bacc không đạt
luật nhưng SCC tăng ≥ 0.05 ở cả 2 seed mà bacc không giảm → ghi "gợi ý", không đưa vào mô hình cuối.
- Máy cho E14 (23/11 23:45): f0 e14a (seed 42, bắt đầu 23:43) · f1 e14b (seed 2, sau e12c giai đoạn 4 của E12 seed 42),
  rồi e11_dp_s2. Không dùng Kaggle (người dùng dừng giữa chừng; dataset dermnet-data-v2 KHÔNG được tạo).
- Ghi chú báo cáo (phiên b0): nếu mô hình cuối dùng dữ liệu extra thì bảng định vị 5 kiến trúc (E9, dữ liệu gốc) và
  mô hình cuối khác tập train → ghi rõ; so DermNet vs ResNet-18 trên dữ liệu extra phải theo luật 7.

### E12 — KẾT QUẢ CUỐI (448px, 24/11 ~00:35): KHÔNG ĐẠT LUẬT bacc → "gợi ý", mô hình cuối GIỮ công thức không extra
| | seed 42 | seed 2 | TB |
|---|---|---|---|
| E10 (đối chứng, không extra) | 0.6855 | 0.6761 | 0.6808 |
| E12 (+3982 ảnh SCC/AK/DF/VASC) | 0.6949 | 0.6840 | 0.6894 (+0.009; ngưỡng ≥ 0.6958) |
- (a) TB +0.009 < +0.015 ✗; (b) seed 2 0.6840 < 0.6855 ✗.
- Mốc 384px E12 hơn +2.3/+2.0, nhưng giai đoạn 448px chỉ thêm +0.4 cho E12 (đối chứng +1.8/+1.6) → hội tụ lại.
- Chỉ số phụ (TB 2 seed, ổn định ở cả 2 seed): F1 +0.034, precision +0.030, AUC +0.006, derm +0.011, clinical +0.020.
- Theo lớp: MEL recall +0.04, BCC +0.06, BKL +0.03, DF precision 0.15→0.30 (DF recall +0.17 ở 384px biến mất: 0.82 = 0.82
  → nhiễu 41 ảnh như đã nghi). **SCC recall −0.06 ở cả 2 seed** (0.43→0.37), precision +0.07.
- Kết luận: thêm dữ liệu cải thiện chất lượng chung (F1/precision/AUC) nhưng không đủ bacc theo luật, không sửa SCC.
  Đổi sang dùng F1 làm căn cứ lúc này = chọn thước đo sau khi thấy kết quả → không làm (trừ khi người dùng quyết và ghi rõ).

## E14 — KẾT QUẢ (24/11): KHÔNG ĐẠT — head phụ BCC/SCC/AK không giúp
| | seed 42 | seed 2 | TB | recall SCC TB |
|---|---|---|---|---|
| E12 (đối chứng) | 0.6949 | 0.6840 | 0.6894 | 0.369 |
| E14 (+kc_head) | 0.6792 | 0.6954 | 0.6873 | 0.369 |
→ Head phụ dùng chung đặc trưng không tách thêm SCC khỏi BCC/AK → vấn đề nằm ở ĐẶC TRƯNG, không ở bộ phân loại.
E11 dp_s2 = 0.6399 → dp TB 0.6515 < 0.6537 → không đạt.
SCC (5 fold DN448): đúng 38%; vào nhóm ác tính (MEL/BCC/SCC) 66%; ác tính hoặc AK 85%; bị coi lành tính 15%.
Người dùng chốt 24/11: KHÔNG pretrain dưới mọi hình thức (kể cả self-supervised).

## E15 — optimizer SAM (24/11 ~10:30, chốt trước khi chạy)
Lý do: nghiên cứu 2025 trên ảnh y tế (Hassan et al., IEEE Access) — SAM là optimizer kiểu "sharpness" duy nhất cải thiện ổn định.
Cài đặt: engine.train_one_epoch, train.sam_rho (0.05); tương thích AMP (tự chia hệ số GradScaler ở lần 1), kiểm thử: trọng số
trả về đúng (sai lệch 6e-8), gradient khác (cos 0.88). e15_sam(_s2) = e9_hires(_s2) + SAM → giai đoạn 4 e15_sam_448(_s2)
(= e10_448(_s2) + SAM). **Đối chứng E10** (0.6855 / 0.6761, dữ liệu gốc) → giữ khi TB ≥ 0.6958 VÀ cả 2 seed > 0.6855.
Máy: f0 e15a (seed 42), f1 e15b (seed 2). Thử song song trên laptop (miễn phí, chỉ validation): cRT và phóng to vùng tổn thương.

## Thử trên laptop (24/11 sáng, chỉ validation 5 fold, checkpoint DermNet 448 — không train lại thân mạng)
**cRT / tau-normalization** (Kang et al. ICLR 2020; siêu tham số cố định trước: 10 ep, lr 1e-3; tau chọn lồng 4 fold):
| | bacc TB | chênh | SCC | F1 | AUC |
|---|---|---|---|---|---|
| lớp cuối gốc | 0.6679 | — | 0.380 | 0.563 | 0.920 |
| tau-norm | 0.6630 | −0.005 | 0.411 | 0.553 | 0.925 |
| cRT lấy mẫu cân bằng | 0.6440 | −0.024 | 0.412 | 0.597 | 0.932 |
| cRT + logit adjustment | 0.6605 | −0.007 | 0.395 | 0.560 | 0.918 |
**Phóng to vùng tổn thương khi dự đoán** (mask từ nhánh phân vùng, nới khung 25%/50%, giữ ảnh gốc nếu mask <1% hoặc >90%):
crop 25% 0.6603 (−0.008, 0/5) · gốc+crop 25% 0.6703 (+0.002, 4/5) · crop 50% 0.6674 (−0.001) · gốc+crop 50% 0.6712 (+0.003, 4/5).
→ Cả hai KHÔNG dùng: bacc không tăng ngoài nhiễu. Cùng với E14: nút thắt là ĐẶC TRƯNG, không phải bộ phân loại / cách dự đoán.

## E16 — TOÀN BỘ dữ liệu bổ sung (E12 + E13) (24/11 ~11:00, chốt trước khi chạy)
e16_full(_s2) = e9_hires(_s2) + data.extra = [extra, extra_e13] (3982 + 15178 = 19160 ảnh, chỉ vào train → ~38.1k ảnh train/fold)
→ giai đoạn 4 e16_full_448(_s2). **Đối chứng E10** (0.6855 / 0.6761, dữ liệu gốc) → giữ khi TB ≥ 0.6958 VÀ cả 2 seed > 0.6855.
Báo kèm so sánh với E12 (0.6949 / 0.6840) và các chỉ số phụ (F1, precision, AUC, recall từng lớp). Nếu đạt: train lại cả DermNet và
ResNet-18 với dữ liệu này (luật 7) trước khi chốt. Máy: f2 (seed 42), f3 (seed 2), on-demand.

## E15 (SAM) — KHÔNG ĐẠT: 384px 0.6602 / 0.6605 (đối chứng 0.6678 / 0.6604); 448px đang xong (giữa chừng 0.665/0.666 < 0.686/0.676).
## E16 — giữa chừng (13:02): giai đoạn 2, epoch 6: 0.699 / 0.699 (đã ≥ ngưỡng 0.6958, cả 2 seed > 0.6855) — chờ số cuối.
## E16-R18 (luật 7, 24/11 13:10): ResNet-18 + metadata, cùng dữ liệu đầy đủ, cùng 4 giai đoạn (final_r18_384_f0 → final_r18_448_f0
   + data.extra=[extra, extra_e13]), seed 42 / 2, fold 0 → so từng seed với E16. Máy f0 / f1 sau khi E15 xong.

## E16 — KẾT QUẢ CUỐI (24/11 ~15:00): ĐẠT LUẬT
| | seed 42 | seed 2 | TB |
|---|---|---|---|
| E10 (đối chứng, dữ liệu gốc) | 0.6855 | 0.6761 | 0.6808 |
| **E16 (+19160 ảnh E12+E13)** | **0.7121** | **0.7036** | **0.7079 (+0.027)** — ngưỡng 0.6958 ✓, cả 2 seed > 0.6855 ✓ |
- seed 2: checkpoint tốt nhất vẫn ở giai đoạn 3 (384px, 0.7101 khi đọc ảnh bản 384); summary đọc lại ảnh từ bản 512 → 0.7036
  (lệch do nguồn resize, như đã ghi ở mục TTA). Giai đoạn 448px gần như không thêm gì khi dữ liệu đã nhiều.
- seed 42 so với E10: derm 0.662→0.691, clinical 0.715→0.727, F1 0.576→0.639, precision 0.545→0.603, AUC 0.921→0.936,
  acc 0.715→0.756. SCC recall 0.43→0.48 & precision 0.36→0.46 (lần đầu SCC tăng cả hai); DF precision 0.16→0.37.
  MEL không cải thiện: MEL→NV 15%→22%, MEL→BKL 71→42 ảnh; tổng MEL bị coi lành tính 28%→28%.
- Không thêm NV (nguồn còn lại duy nhất ~39k ảnh): ranh giới MEL/NV đã nghiêng về NV; thêm NV có thể làm lỗi MEL→NV nặng hơn.

## E17 — BẢN CUỐI (chốt 24/11 ~15:10, TRƯỚC khi train) + DANH SÁCH TEST
Train trên TOÀN BỘ train (5 fold, 23682) + ảnh bổ sung (19160) = 42842 ảnh; lịch giống E16 (60@256 → 15@320 → 10@384 → 10@448);
KHÔNG có validation → lấy EPOCH CUỐI mỗi giai đoạn (train.select_last; data.train_all; 1000 ảnh fold 0 chỉ để theo dõi, đã nằm
trong train). Mô hình: DermNet seed 42 / 2 (e17_dn, e17_dn_s2 → _448) và ResNet-18+meta seed 42 / 2 (e17_r18, e17_r18_s2 → _448).
**Danh sách test (chạy MỘT lần, khi cả 4 mô hình xong):**
1. CHÍNH: DermNet E17 (TB xác suất 2 seed) vs ResNet-18 E17 (TB 2 seed). Thước đo chính balanced accuracy, KHÔNG TTA.
   Đọc ảnh bản 512 ở 448px (đúng độ phân giải giai đoạn cuối).
2. Phụ: từng seed; F1, precision, AUC, bacc dermoscopy/clinical, recall/precision từng lớp, ma trận nhầm lẫn;
   metric lâm sàng (AUC ác tính, tỉ lệ ác tính bị coi lành tính, độ nhạy/đặc hiệu ở ngưỡng chọn trên validation 5 fold DN448);
   khoảng tin cậy bootstrap 95% (1000 lần) cho bacc và recall từng lớp.
3. Phụ (tác dụng của dữ liệu trên test): ensemble 5 fold DermNet 448 và ResNet-18 448 dữ liệu gốc (đã có).
Không sửa mô hình / ngưỡng / TTA sau khi xem kết quả test.

## CHỐT MÔ HÌNH CUỐI + DANH SÁCH TEST (24/11 ~17:00, TRƯỚC KHI MỞ TEST) — thay mục "E17 ... DANH SÁCH TEST" ở trên
Ràng buộc mới (người dùng): mô hình cuối CHỈ MỘT mô hình (không ensemble). E17 (train toàn bộ, lấy epoch cuối) bị DỪNG:
dữ liệu E10/E16 cho thấy epoch cuối của giai đoạn 2–3 kém epoch tốt nhất 1–3 điểm, và E17 không kiểm chứng được trước test.
Quy tắc chọn (áp như nhau cho 2 kiến trúc): trong 2 seed fold 0 với dữ liệu đầy đủ, chọn seed có bacc VALIDATION cao hơn.
- **Mô hình cuối: DermNet E16 seed 42** (experiments/e16/e16a/experiments/e16_full_448_fold0/best.pt; val 0.7121 vs seed 2 0.7036).
- **Đối chứng: ResNet-18+meta E16-R18 seed 2** (e16r18b/e16_r18_448_s2_fold0/best.pt; val 0.7123 vs seed 42 0.6964).
Test (3947 ảnh, mở MỘT lần): đọc ảnh bản 512 ở độ phân giải của checkpoint, KHÔNG TTA, đủ metadata.
Báo: bacc (chính), acc, F1, precision, AUC, bacc dermoscopy/clinical, recall/precision từng lớp, ma trận nhầm lẫn,
AUC ác tính, tỉ lệ ác tính bị coi lành tính, độ nhạy/đặc hiệu ở ngưỡng chọn trên VAL fold 0 (độ nhạy ác tính 90%/95%),
bootstrap 95% (1000 lần) cho bacc và chênh lệch DermNet − ResNet-18 (bootstrap ghép cặp).
Dòng phụ (không dùng để chọn): seed còn lại của mỗi kiến trúc; DermNet 448 & ResNet-18 448 fold 0 dữ liệu gốc (tác dụng của dữ liệu).

## KẾT QUẢ TEST (24/11 ~17:15) — chạy MỘT lần, scripts/test_final.py → reports/test_final/
| | bacc [KTC 95%] | acc | F1 | prec | AUC | derm | clinical | R MEL | R SCC | ác tính→lành |
|---|---|---|---|---|---|---|---|---|---|---|
| **DermNet E16 s42 (CUỐI)** | **0.701** [0.669, 0.731] | 0.764 | 0.638 | 0.604 | 0.946 | 0.666 | 0.778 | 0.72 | 0.52 | 15.5% |
| **ResNet-18 E16 s2 (ĐỐI CHỨNG)** | **0.706** [0.677, 0.733] | 0.759 | 0.627 | 0.591 | 0.948 | 0.674 | 0.723 | 0.68 | 0.48 | 16.6% |
| DermNet E16 s2 (phụ) | 0.704 | 0.765 | 0.637 | 0.603 | 0.945 | 0.667 | 0.744 | 0.68 | 0.50 | 16.7% |
| ResNet-18 E16 s42 (phụ) | 0.714 | 0.760 | 0.624 | 0.590 | 0.952 | 0.681 | 0.727 | 0.70 | 0.45 | 16.4% |
| DermNet 448 dữ liệu gốc f0 (phụ) | 0.672 | 0.721 | 0.579 | 0.548 | 0.921 | 0.641 | 0.680 | 0.62 | 0.41 | 19.0% |
| ResNet-18 448 dữ liệu gốc f0 (phụ) | 0.659 | 0.700 | 0.554 | 0.520 | 0.927 | 0.628 | 0.677 | 0.64 | 0.45 | 18.2% |
- Chênh bacc DermNet − ResNet-18 (chính): −0.005, bootstrap ghép cặp 95% [−0.029, +0.017], P(chênh > 0) = 0.31 → KHÔNG khác biệt.
- Sàng lọc (ngưỡng chọn trên val fold 0 cho độ nhạy ác tính 95%): DermNet nhạy 0.970 / đặc hiệu 0.598; ResNet-18 0.971 / 0.571.
- Dữ liệu gốc: DermNet > ResNet-18 trên test (+0.013), khớp CV 5 fold. Dữ liệu bổ sung: DermNet +0.029, ResNet-18 +0.047.
- Val → test (DermNet cuối): 0.712 → 0.701.

## E18 — MÔ HÌNH 2: LG-EffNet (Lesion-Guided EfficientNet-B2) (chốt 29/11, TRƯỚC khi train)
Bối cảnh: nhóm đã có ResNet→DermNet (mô hình 1) và DenseNet (bạn cùng nhóm). Mô hình 2 dùng họ thứ ba (EfficientNet) và
hỏi: DermNet dùng mask tổn thương ở CUỐI mạng; đưa mask vào BÊN TRONG backbone (điều khiển SE của từng MBConv) có giúp thêm không?
Code: src/dermnet/models/lgeffnet.py (nền torchvision efficientnet_b2, weights=None; dùng lại SegDecoder, AttentionPool,
MultiTaskLoss, nhánh metadata của DermNet). Mask-guided SE: squeeze = (1−α)·mean(x) + α·mean theo mask, α = sigmoid(a) học được
mỗi khối (11 khối ở stage 5–7), khởi tạo mask 0.5 đều → lúc đầu đúng bằng SE gốc (đã kiểm: C == A tại khởi tạo).
| | cấu hình | tham số |
|---|---|---|
| A | B2 gốc + metadata (đối chứng cùng họ) | 7.72M |
| B | B2 + thành phần DermNet ở cuối (FPN phân vùng cuối mạng + attention pooling theo mask) | 8.30M |
| **C** | **LG-EffNet — MÔ HÌNH CHÍNH: phân vùng sau stage 4 + mask-guided SE stage 5–7** | 7.77M |
| D | C + attention pooling ở cuối | 8.27M |
Công thức: GIỐNG E16 (fold 0, dữ liệu đầy đủ extra + extra_e13, 60@256 → 15@320 → 10@384 [bản 384] → 10@448 [bản 512, prep_stage3]),
cùng loss/augment/EMA/lr. Khác biệt duy nhất ghi rõ: (1) stochastic depth 0.2 = mặc định của kiến trúc EfficientNet trong
torchvision (như e9_effb0); (2) giai đoạn 384/448px dùng tích lũy gradient 2×32 (train.micro_batches) vì B2 cần ~18–20GB ở 448px
batch 64 > T4 16GB — batch hiệu dụng, số bước, lịch lr giữ nguyên (đã kiểm: trọng số trùng khớp với batch nguyên trên mạng không BN);
khác duy nhất là thống kê BN tính trên 32 ảnh. Seed: 42, 2, 3 (DermNet/ResNet-18 E16 chỉ có 42, 2 → so khác họ dùng 2 seed đó).
Thiên lệch đã biết (ghi vào báo cáo): công thức (lr, wd, tau 0.75, lịch độ phân giải) được dò qua E4–E16 trên DermNet/ResNet-18
với val fold 0 → val của DermNet hơi lạc quan, EfficientNet dùng công thức chưa dò riêng → so khác họ trên VAL nghiêng về DermNet;
so trên TEST sạch hơn. Nhóm (E6) từng thấy thêm SE vào ResNet-18 train từ đầu giảm 2.7 điểm → rủi ro cho mô hình dựa trên SE.
**Luật (validation fold 0, bacc; như luật cũ: TB ≥ +0.015 VÀ mọi seed bên này > mọi seed bên kia, mới nói "tốt hơn"):**
1. Thành phần DermNet chuyển sang backbone khác được không: B vs A.
2. Dẫn hướng bên trong backbone có hiệu quả không: C vs A; C có hơn cách của DermNet không: C vs B.
3. Dùng mask ở cả hai chỗ có bổ sung không: D vs C. **Mô hình chính vẫn là C dù D cao hơn** (D chỉ là ablation).
4. Họ kiến trúc khi train từ đầu: A vs ResNet-18 E16-R18 (0.6964 / 0.7123) và DermNet E16 (0.7121 / 0.7036), seed 42 & 2.
   Không đạt luật → viết "ngang nhau", không xếp hạng.
5. Không đạt luật ở mục nào thì báo đúng như vậy (vd "dẫn hướng bên trong backbone không giúp thêm").
**Test (mở MỘT lần cho E18, khi đủ 12 lượt 448px):** checkpoint = seed có bacc validation cao hơn TRONG 2 SEED 42 & 2 của C
(chính) và của A (đối chứng cùng họ) — giống hệt cách chọn DermNet/ResNet-18 E16 (chọn trong 2 seed); seed 3 chỉ dùng cho luật
ablation 1–3, KHÔNG được chọn đem đi test (chọn max trong 3 seed sẽ lạc quan hơn đối thủ). B, D = dòng phụ. Đọc ảnh bản 512 ở độ phân giải của checkpoint, KHÔNG TTA, đủ metadata; cùng bộ chỉ số và
bootstrap ghép cặp như test 24/11. Đây là lần mở test thứ hai của dự án, CHỈ cho mô hình mới — không chọn lại/sửa DermNet,
ResNet-18 hay ngưỡng của lần trước. Báo kèm α sau train của từng khối mask-guided SE.

### E18 — KẾT QUẢ C và A (30/11 sáng; AWS: C/A s2 on-demand, C/A s42 Spot; 4 giai đoạn đủ, val fold 0)
| | seed 42 | seed 2 | TB | (max theo history, đọc ảnh đúng nguồn) |
|---|---|---|---|---|
| **C LG-EffNet** | 0.6897 | 0.6922 | **0.6910** | 0.6897 / 0.6922 (best ở giai đoạn 4) |
| A B2 gốc | 0.6611 | 0.6612 | 0.6612 | 0.6845 / 0.6695 (best ở giai đoạn 3) |
| DermNet E16 | 0.7121 | 0.7036 | 0.7079 | 0.7121 / 0.7101 |
| ResNet-18 E16 | 0.6964 | 0.7123 | 0.7044 | 0.7015 / 0.7081 |
- Luật 2 (C vs A), theo summary.json như mọi lượt trước: +0.030, mọi seed C > mọi seed A → **ĐẠT**.
  Lưu ý: best của A ở giai đoạn 3 (384px) nhưng summary đọc lại ảnh từ bản 512 → A bị thấp đi 1.5–2.3 điểm (DermNet s2 cùng hiện
  tượng, −0.65). Theo max history: +0.014, mọi seed C vẫn > mọi seed A nhưng TB < 0.015 → sát ngưỡng. Báo CẢ HAI cách đo.
- Luật 4 (họ kiến trúc): A thấp hơn ResNet-18 và DermNet ở mọi seed, chênh ≥ 2.7 điểm theo cả hai cách đo → với công thức này
  (dò trên ResNet), EfficientNet-B2 train từ đầu KÉM họ ResNet. Khớp E9 (B0 < ResNet-18) và E6 (SE hại khi train từ đầu).
- C vs DermNet: −0.017 (summary) / −0.020 (history), mọi seed DermNet > mọi seed C → DermNet vẫn tốt nhất trên val.
- α sau train (11 khối S5–S7): 0.32–0.60, quanh 0.5 khởi tạo → mạng dùng cả trung bình toàn ảnh lẫn theo mask, không nghiêng hẳn
  về mask. Vì C khác A ở CẢ nhánh phân vùng phụ LẪN mask-guided SE, chưa tách được phần nào tạo ra +1.4–3.0 điểm → cần B/D.
- Thời gian thật: 6.3–7.8 giờ/lượt (C chậm hơn A ~15%). Chi phí ước tính: on-demand 14.1h × $1.052 ≈ $14.8, Spot 13.75h × ~$0.5 ≈ $6.9.
- Kaggle e18-b-s42, e18-d-s42: vẫn QUEUED sau ~10 giờ.

### E18 đợt 2 (30/11 ~09:40 VN, chốt TRƯỚC khi có kết quả) — B, D, E seed 42 trên AWS (Kaggle bị kẹt hàng đợi → đã xoá 2 phiên)
- B (e18bs42, Spot), D (e18ds42, Spot): như luật đã chốt ở trên (B vs A; D vs C), hiện chỉ seed 42.
- **E (BỔ SUNG, đặt SAU khi xem kết quả C/A):** A + nhánh phân vùng giữa mạng, KHÔNG mask-guided SE (7.77M, = C trừ 11 số α).
  So C vs E tách phần của mask-guided SE; E vs A tách phần của nhánh phân vùng phụ. Báo cáo phải ghi E là thí nghiệm hậu kiểm.
  Luật (1 seed nên chỉ là "gợi ý", không phải kết luận): mask-guided SE "có ích" nếu C s42 − E s42 ≥ 0.015 (ngưỡng như cũ);
  chênh < 0.01 (cỡ nhiễu seed) → "không thấy tác dụng riêng, phần lợi của C đến từ nhánh phân vùng". Nếu kết quả nằm giữa
  (0.01–0.015) hoặc kết luận quan trọng cho báo cáo → chạy thêm E seed 2 trước khi viết.
- So sánh dùng summary.json (như mọi lượt) và báo kèm max theo history (vấn đề đọc lại ảnh bản 512, xem mục kết quả C/A).

### E18 đợt 2 — KẾT QUẢ E (30/11 ~16:40 VN; on-demand, 4 giai đoạn đủ, val fold 0, seed 42)
| | bacc | derm | clin | F1 | AUC | SCC | AK | DF | VASC |
|---|---|---|---|---|---|---|---|---|---|
| C s42 (nhánh tách vùng mid + mask-SE) | 0.6897 | 0.6723 | 0.7024 | 0.626 | 0.9325 | 0.482 | 0.693 | 0.805 | 0.705 |
| **E s42** (nhánh tách vùng mid, KHÔNG mask-SE) | **0.7000** | 0.6851 | 0.6896 | 0.627 | 0.9300 | 0.489 | 0.723 | 0.829 | 0.727 |

- Luật chốt trước: C − E = −0.0103 < 0.01 → **trường hợp 2: mask-SE KHÔNG có tác dụng riêng**. Không chạy E seed 2 (chỉ chạy khi chênh lệch nằm trong 0.01–0.015).
- Mức tăng của C so với A (+3 điểm) đến từ **nhánh tách vùng tổn thương được giám sát (học đa nhiệm)**, không đến từ việc mask điều khiển SE.
- E thua DermNet s42 (0.7121) 1.2 điểm. E kém C trên ảnh lâm sàng (−1.3) nhưng hơn trên ảnh soi da (+1.3). DF/VASC chỉ chênh 1 ảnh mỗi lớp.
- Bước tiếp theo (trường hợp 2): thiết kế lại cách dùng mask (lesion-guided spatial gating) → sàng lọc ở 384px với 2 seed, chốt luật trước khi chạy. Chờ B và D xong để chốt bản gốc.

## E19 — CỔNG KHÔNG GIAN THEO MASK (chốt 30/11 ~17:00 VN, TRƯỚC khi train)
Lý do: E18 trường hợp 2. Mask dùng theo KÊNH (mask-guided SE) không có tác dụng riêng. E19 thử dùng mask theo KHÔNG GIAN.
- **F** = E + `gate_stages [5,6,7]`: sau mỗi stage 5/6/7, x ← x·(1 + β·(2m − 1)), với β = tanh(b) học được, b khởi tạo 0, mỗi stage một số.
  - Lúc khởi tạo, F ≡ E (đã kiểm tra: đầu ra trùng nhau). Hệ số luôn nằm trong (0, 2), nên nền không bao giờ bị xóa hẳn. Số tham số không đổi: 7.77M.
- **Sàng lọc ở 384px** (3 giai đoạn 60@256 → 15@320 → 10@384, công thức E16, fold 0, dữ liệu đầy đủ). Các lượt chạy: F seed 42, F seed 2, và **E seed 2** (đối chứng). E seed 42 ở 384px đã có: 0.6986.
- **Luật giữ F** (như các lần trước): mean(F) − mean(E) ≥ 0.015 **VÀ** mỗi seed của F > mọi seed của E (so bacc của summary 3 giai đoạn).
  - Đạt → chạy giai đoạn 4 (448px) cho F cả 2 seed. Mô hình 2 = F.
  - Không đạt → mô hình 2 = E (đơn giản hơn). Chạy giai đoạn 4 cho E seed 2. Báo cổng không gian là kết quả âm tính.
- Báo kèm β của từng stage sau khi train.
- Tập test vẫn chỉ mở MỘT lần: chọn bản tốt hơn trên val giữa seed 42 và seed 2 của mô hình được chốt.

### E18 đợt 2 — KẾT QUẢ B, D (30/11 ~18:30 VN; Spot, mỗi máy bị thu hồi 2 lần, train tiếp từ last.pt; 4 giai đoạn đủ, seed 42)
| | bacc | derm | clin | F1 | AUC |
|---|---|---|---|---|---|
| A s42 / s2 | 0.6611 / 0.6612 | 0.644 / 0.645 | 0.682 / 0.710 | 0.600 / 0.588 | 0.928 / 0.930 |
| B s42 (nhánh tách vùng "end" + attention pool, kiểu DermNet) | 0.6910 | 0.671 | **0.747** | 0.619 | 0.928 |
| C s42 / s2 | 0.6897 / 0.6922 | 0.672 / 0.677 | 0.702 / 0.686 | 0.626 / 0.642 | 0.933 / 0.931 |
| D s42 (C + attention pool) | 0.6766 | 0.656 | 0.729 | 0.622 | 0.927 |
| E s42 (nhánh tách vùng "mid", không có gì thêm) | **0.7000** | **0.685** | 0.690 | 0.627 | 0.930 |
- B so với A: +3.0, hơn cả 2 seed của A → các thành phần kiểu DermNet có ích trên EfficientNet (chỉ có 1 seed của B → kết luận tạm).
- D so với C: −1.4 so với trung bình của C → attention pooling KHÔNG giúp thêm khi đã có mask-SE (luật: không đạt).
- **Tổng hợp:** mọi cấu hình CÓ nhánh tách vùng được giám sát (B, C, E) đều đạt 0.69–0.70, cao hơn A khoảng +3. Cách DÙNG mask (mask-SE, attention pool, vị trí mid/end) gần như không thêm gì. Phần đóng góp nằm ở việc học tách vùng song song (đa nhiệm).

### E18 — KẾT QUẢ SEED 2 CỦA B, E (01/12 sáng; Spot, 4 giai đoạn đủ)
| | seed 42 | seed 2 | TB | (3 giai đoạn, 384px: s42 / s2) |
|---|---|---|---|---|
| A | 0.6611 | 0.6612 | 0.6612 | |
| B | 0.6910 | 0.6805 | 0.6858 | — / 0.6961 |
| C | 0.6897 | 0.6922 | 0.6910 | 0.6867 / — |
| D | 0.6766 | — | — | |
| E | 0.7000 | 0.6771 | 0.6886 | 0.6986 / 0.6911 |
- **B so với A:** TB +2.5 ≥ 1.5, và mọi seed B > mọi seed A → **ĐẠT** (giờ đã đủ 2 seed).
- **E so với C (2 seed):** TB −0.2 → bằng nhau. Kết luận giữ nguyên: mask-SE không có tác dụng riêng. **E so với A:** TB +2.7, mọi seed E > mọi seed A.
- Seed 2 của cả B lẫn E đều GIẢM ở giai đoạn 448px so với 384px (B −1.6, E −1.4). Seed 42 thì không giảm. Một phần là do đọc lại ảnh từ bản 512 (DermNet trước đây −0.7). Ghi nhận, nhưng không đổi quy trình (đã chốt: mô hình cuối là bản sau giai đoạn 4).
- **Mô hình 2 = E** (theo luật E19 khi không chạy F: bằng C về trung bình nhưng đơn giản hơn). Checkpoint đem test = **E seed 42** (tốt hơn trên val giữa 2 seed, đúng luật chọn như DermNet).

## DANH SÁCH TEST MÔ HÌNH 2 (chốt 01/12 ~10:00 VN, TRƯỚC KHI MỞ TEST) — scripts/test_final.py --set e18 → reports/test_e18/
Không TTA, đủ metadata, ảnh bản 512 ở 448px, cùng cách đánh giá với DermNet ngày 24/11.
1. **LG-EffNet E seed 42 (CHÍNH)**
2. **EfficientNet-B2 A seed 2 (ĐỐI CHỨNG)**: tốt hơn trên val giữa 2 seed của A (0.6612 so với 0.6611).
3. Phụ: E seed 2, A seed 42, C seed 2 (C tốt nhất), B seed 42 (B tốt nhất).
- Bootstrap ghép cặp 95%: E − A (chính), và **E − DermNet** (dùng predictions_1.csv của lần test 24/11, cùng 3.947 ảnh, không chạy lại DermNet).
- Kết quả test chỉ để báo cáo. Không đổi lựa chọn mô hình dựa trên test.

## E19 — KẾT QUẢ F (spatial gating, 384px, 3 giai đoạn) — KHÔNG ĐẠT LUẬT (01/12 ~19:50)

| | seed 42 | seed 2 | TB |
|---|---|---|---|
| E (đối chứng, 384px) | 0.6986 | 0.6911 | 0.6949 |
| **F** (E + gate stage 5–7) | 0.6882 (epoch tốt nhất 63 = giai đoạn 2) | 0.6959 | **0.6921** |
| Ngưỡng luật | > 0.6986 | > 0.6986 | ≥ 0.7099 |

- F − E = −0.003 → **không giữ**. Mô hình 2 = **E** (danh sách test chốt 01/12 giữ nguyên).
- β học được (tanh b): seed 42 → stage5 0.150 · stage6 0.084 · stage7 −0.012; seed 2 → 0.122 · 0.082 · −0.002.
  Mạng có dùng mask một chút ở stage 5–6 (khuếch đại vùng tổn thương ~±8–15%), gần như bỏ ở stage 7, nhưng không cải thiện bacc.
- Kết luận chung C/D/F: dùng mask dự đoán để điều khiển đặc trưng (mask-SE, spatial gating) không thêm lợi ích so với
  chỉ học phân vùng như nhiệm vụ phụ (E). Kết quả âm, báo cáo đầy đủ.
- Vận hành: spot bị thu hồi 3 lần (15:57, ~17:20, ~18:00), autoresume chạy tiếp từ last.pt mỗi lần; kết quả ở
  experiments/e19/ (Kaggle dermnet-aws-e19fs42 / e19fs2).

## E20 — G = E + PSEUDO-MASK (chốt TRƯỚC khi chạy, 01/12 ~20:15; người dùng duyệt chạy trước khi mở test mô hình 2)

- Lý do: E19 + C/D cho thấy lợi ích đến từ HỌC phân vùng, không từ dùng mask → cho nhánh phân vùng học trên nhiều ảnh hơn.
  Mask thật chỉ có ở ~45% ảnh gốc; 19.160 ảnh bổ sung (extra, extra_e13) không có mask.
- Cách làm: scripts/make_pseudo_masks.py — thầy = E s42 bản 384px (e18_e_fold0/best.pt, train trên fold 0, không thấy val/test).
  Tạo pseudo-mask (xác suất, nhị phân hóa > 0.5 lúc đọc) cho ảnh TRAIN chưa có mask; lọc chốt trước: bỏ nếu diện tích
  < 1% hoặc > 90%. Không tạo cho val fold 0 / test. Dice trên val có mask thật chỉ để báo cáo.
- Config e20_g / e20_g_s2 = e18_e / e18_e_s2 + data.pseudo_masks; train TỪ ĐẦU, cùng công thức, 3 giai đoạn (đến 384px).
- Ghi chú trung thực: G nhận thông tin gián tiếp từ một mô hình đã train trên cùng dữ liệu (self-training) — không phải
  pretrain từ dữ liệu/trọng số ngoài.
- **Luật (như E19):** giữ G nếu TB(G) − TB(E) ≥ 0.015 VÀ mỗi seed G > mọi seed E ở 384px (E: 0.6986 / 0.6911)
  → TB(G) ≥ 0.7099 và cả hai > 0.6986. Đạt → chạy 448px cho G cả 2 seed, mô hình 2 = G (cập nhật danh sách test);
  không đạt → mô hình 2 = E, ghi kết quả âm. Chỉ mở test sau khi có kết luận này.

## E20 — KẾT QUẢ G (pseudo-mask, 384px, 3 giai đoạn) — KHÔNG ĐẠT LUẬT (02/12 ~09:30)

| 384px | seed 42 | seed 2 | TB | derm (42/2) | clinical (42/2) | F1 (42/2) |
|---|---|---|---|---|---|---|
| E (đối chứng) | 0.6986 | 0.6911 | 0.6949 | 0.686 / 0.673 | 0.679 / 0.745 | 0.620 / 0.621 |
| **G** (E + pseudo-mask) | **0.7070** | **0.6976** | **0.7023** | 0.693 / 0.679 | **0.649 / 0.648** | 0.631 / 0.623 |
| Ngưỡng luật | > 0.6986 | > 0.6986 | ≥ 0.7099 | | | |

- G − E = +0.0074 (< 0.015) và seed 2 (0.6976) < 0.6986 → **không giữ**. Mô hình 2 = **E**; danh sách test 01/12 giữ nguyên.
- Xu hướng: G hơn E cùng seed ở cả 2 seed (+0.8 / +0.7), dermoscopy +0.7 / +0.6, F1 +1.1 / +0.3 — "cải thiện có xu hướng,
  chưa vượt mức dao động 2 seed". Ghi là gợi ý, không phải kết luận.
- **Đánh đổi cần ghi:** bacc ảnh lâm sàng GIẢM (0.679/0.745 → 0.649/0.648). Giả thuyết (chưa kiểm chứng): mask thật gần như
  chỉ có ở ảnh soi da → thầy phân vùng ảnh lâm sàng kém; pseudo-mask sai ở ảnh lâm sàng kéo nhánh phân vùng lệch.
- Pseudo-mask: Dice 0.930 trên val có mask thật (n=2147, phần lớn ảnh soi da); 28443/29474 ảnh giữ sau lọc diện tích.
- Chuỗi E18–E20 (kết luận mô hình 2): học phân vùng (E) +2.7 so với A; dùng mask điều khiển đặc trưng (C/D/F) không thêm gì;
  mở rộng giám sát phân vùng bằng pseudo-mask (G) +0.7 có xu hướng nhưng chưa đạt luật, đổi lại giảm ở ảnh lâm sàng.

## E20 H — pseudo-mask CHỈ cho ảnh soi da (chốt TRƯỚC khi chạy, 02/12 ~10:00) — BIẾN THỂ CUỐI CỦA MÔ HÌNH 2

- Lý do (từ số liệu G): G hơn E ở ảnh soi da nhưng giảm 3–10 điểm ở ảnh lâm sàng. Kiểm tra: mask thật CHỈ có ở ảnh soi da
  (12608 ảnh, 0 ảnh lâm sàng) → thầy chưa từng học phân vùng ảnh lâm sàng → 5174 pseudo-mask lâm sàng kém tin cậy.
- H = G + data.pseudo_modality: dermoscopy → 23269 pseudo-mask (chỉ soi da); train có mask: soi da 97.4%, lâm sàng 0% (như E).
  Cùng pseudo-mask đã tạo cho G (không tạo lại), cùng công thức, train từ đầu, 3 giai đoạn đến 384px. configs/e20_h(_s2).yaml.
- **Luật (như E19/G, so với E):** giữ H nếu TB(H) ≥ 0.7099 VÀ cả hai seed > 0.6986 (384px). Đạt → 448px cho H, mô hình 2 = H;
  không đạt → mô hình 2 = E. Đây là biến thể CUỐI (thứ 7: B, C, D, E, F, G, H); mở test mô hình 2 ngay sau kết luận này.

## E20 — KẾT QUẢ H (02/12 ~18:00) — KHÔNG ĐẠT LUẬT → MÔ HÌNH 2 = E

- H seed 42 (384px, 3 giai đoạn): **0.6953** (derm 0.683 | clinical 0.675 | F1 0.627 | AUC 0.931) < 0.6986 → vế "cả hai seed
  > 0.6986" đã trượt, H **không giữ** bất kể seed 2. Quyết định chốt tại thời điểm này, TRƯỚC khi mở test.
- H seed 2: đang ở giai đoạn 3 (best 0.6975 lúc ghi); số cuối bổ sung khi có — chỉ để báo cáo ablation, không đổi quyết định.
- So G: ảnh lâm sàng hồi một phần (G 0.649/0.648 → H 0.675 / ~0.70), dermoscopy giảm nhẹ, tổng thể ≈ E.
  Khớp giả thuyết "pseudo-mask lâm sàng hại ảnh lâm sàng", nhưng pseudo-mask soi da cũng không tăng tổng thể rõ.
- **Mô hình 2 chốt = LG-EffNet E (seed 42, 448px)**; danh sách test giữ như 01/12 (SET_E18). Pipeline đã kiểm trên val:
  E s42 qua test_final cho val 0.7001 vs summary 0.7000.

## TEST MÔ HÌNH 2 (02/12 ~18:10) — mở MỘT LẦN, danh sách SET_E18, 3947 ảnh, không TTA → reports/test_e18/

| mô hình | bacc | F1 | AUC | derm | clinical | ác tính→lành |
|---|---|---|---|---|---|---|
| **LG-EffNet E (CHÍNH, s42, 448)** | **0.7096** | 0.649 | 0.949 | 0.683 | 0.754 | 15.1% |
| EffNet-B2 A (ĐỐI CHỨNG, s2) | 0.6949 | 0.613 | 0.947 | 0.672 | 0.681 | 18.8% |
| E s2 (phụ) | 0.7088 | 0.648 | 0.955 | 0.676 | 0.760 | 16.8% |
| A s42 (phụ) | 0.6960 | 0.632 | 0.951 | 0.670 | 0.716 | 17.8% |
| C s2 (phụ) | 0.6988 | 0.640 | 0.940 | 0.667 | 0.752 | 17.6% |
| B s42 (phụ) | 0.7083 | 0.642 | 0.953 | 0.674 | 0.774 | 15.4% |
| DermNet (E16 s42, mở 24/11) | 0.7010 | | | | | |

- E − A (chính): +1.5 điểm, bootstrap 95% [−1.2, +3.6], P(>0) = 0.87 → **chưa có ý nghĩa thống kê** trên 1 cặp mô hình.
- Nhất quán với val: cả 2 seed E (0.710 / 0.709) > cả 2 seed A (0.695 / 0.696) trên test.
- E − DermNet: +0.9, [−1.8, +3.5], P = 0.75 → ngang nhau.
- B (phân vùng cuối + attention pooling) ≈ E trên test (0.708) → trên test không phân biệt được vị trí nhánh phân vùng;
  kết luận vững là "có nhánh phân vùng" (B, E) > "không có" (A), không phải "giữa tốt hơn cuối".
