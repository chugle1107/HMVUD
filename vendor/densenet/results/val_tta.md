# Validation 5-fold (OOF), 80 epoch — trước/sau TTA x8 (26/11/2026)

| Mô hình | TTA | bacc | AUC macro | F1 macro | accuracy | bacc soi da | bacc chụp thường |
|---|---|---|---|---|---|---|---|
| DenseNet-121 (gốc) | không | 0.6934 | 0.9350 | 0.5623 | 0.7148 | 0.6755 | 0.6406 |
| DenseNet-121 (gốc) | x8 | 0.6942 | 0.9377 | 0.5635 | 0.7154 | 0.6763 | 0.6374 |
| CSPDenseNet-121 (4/5 fold) | không | 0.6811 | 0.9351 | 0.5499 | 0.7108 | 0.6623 | 0.6320 |
| CSPDenseNet-121 (4/5 fold) | x8 | 0.6828 | 0.9369 | 0.5516 | 0.7115 | 0.6642 | 0.6355 |
| HMV-DenseNet (nhóm) | không | 0.7001 | 0.9354 | 0.5664 | 0.7166 | 0.6838 | 0.6580 |
| HMV-DenseNet (nhóm) | x8 | 0.6995 | 0.9385 | 0.5673 | 0.7186 | 0.6839 | 0.6516 |

Sàng lọc ác tính (MEL+BCC+SCC vs còn lại), TTA x8:

| Mô hình | AUC ác tính | Specificity @ sensitivity 90% | Specificity @ 95% |
|---|---|---|---|
| DenseNet-121 | 0.897 | 0.706 | 0.561 |
| CSPDenseNet-121 | 0.897 | 0.697 | 0.567 |
| HMV-DenseNet | 0.901 | 0.718 | 0.584 |
