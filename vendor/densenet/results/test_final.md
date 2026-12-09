# Kết quả TEST (chạy 1 lần duy nhất, 27/11/2026) — ensemble + TTA x8, n = 3.947 ảnh

Ngưỡng sàng lọc chọn trên validation; khoảng tin cậy 95% bằng bootstrap 1000 lần.
Output gốc: runs_kaggle/hmvud-test1/eval/<cấu hình>/test_metrics.json (TEST_DONE.json đánh dấu đã chạy).

| Cấu hình | bacc [CI 95%] | Accuracy | F1 macro | AUC macro [CI 95%] | bacc soi da | bacc chụp thường |
|---|---|---|---|---|---|---|
| DenseNet-121 (gốc), 5 fold | 0.733 [0.705–0.755] | 74.9% | 0.602 | 0.952 [0.944–0.958] | 0.704 | 0.703 |
| CSPDenseNet-121 (cải tiến công bố), 5 fold | 0.730 [0.703–0.754] | 74.8% | 0.600 | 0.952 [0.945–0.958] | 0.705 | 0.713 |
| HMV-DenseNet (nhóm), 5 fold | 0.736 [0.711–0.759] | 75.0% | 0.604 | 0.953 [0.943–0.961] | 0.711 | 0.720 |
| **HMV-DenseNet (nhóm), 10 mô hình (2 seed x 5 fold)** | **0.740 [0.714–0.762]** | **75.0%** | 0.604 | **0.953 [0.943–0.961]** | **0.714** | 0.712 |

Recall từng lớp (test):

| Cấu hình | MEL | BCC | SCC | AK | NV | BKL | DF [CI] | VASC [CI] |
|---|---|---|---|---|---|---|---|---|
| DenseNet-121 | 0.693 | 0.691 | 0.538 | 0.697 | 0.832 | 0.609 | 0.912 [0.80–1.00] | 0.889 [0.77–0.97] |
| CSPDenseNet-121 | 0.673 | 0.659 | 0.556 | 0.711 | 0.845 | 0.601 | 0.882 [0.75–0.97] | 0.917 [0.81–1.00] |
| HMV-DenseNet (5) | 0.683 | 0.677 | 0.573 | 0.711 | 0.837 | 0.609 | 0.912 [0.80–1.00] | 0.889 [0.77–0.98] |
| HMV-DenseNet (10) | 0.693 | 0.679 | 0.556 | 0.724 | 0.834 | 0.604 | 0.941 [0.85–1.00] | 0.889 [0.77–0.98] |

Sàng lọc ác tính (MEL+BCC+SCC vs còn lại), ngưỡng chọn trên validation:

| Cấu hình | AUC ác tính | Sensitivity / Specificity (ngưỡng 90%) | Sensitivity / Specificity (ngưỡng 95%) |
|---|---|---|---|
| DenseNet-121 | 0.927 | 0.937 / 0.715 | 0.971 / 0.558 |
| CSPDenseNet-121 | 0.924 | 0.934 / 0.710 | 0.971 / 0.563 |
| HMV-DenseNet (5) | 0.926 | 0.930 / 0.715 | 0.974 / 0.574 |
| HMV-DenseNet (10) | 0.926 | 0.928 / 0.715 | 0.970 / 0.589 |

Validation OOF (cùng kernel, TTA x8): DenseNet 0.694 · CSP 0.688 · HMV(5) 0.700 · HMV(10, gộp 2 seed) 0.707.
