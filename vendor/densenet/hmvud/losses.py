"""Loss phân loại (CE / CE có trọng số / logit-adjusted CE, hỗ trợ nhãn mềm từ MixUp/CutMix) + loss phân vùng."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ClsLoss(nn.Module):
    """type:
    - ce: cross-entropy thường
    - weighted_ce: trọng số lớp ∝ tần suất^-class_weight_power
    - logit_adjusted: CE trên (logits + tau*log prior) (Menon et al. 2021). Lúc dự đoán dùng logits gốc,
      nên mô hình tự bù mất cân bằng mà không cần lấy mẫu lại.
    """

    def __init__(self, type: str, class_counts, tau=1.0, label_smoothing=0.0, class_weight_power=1.0):
        super().__init__()
        counts = np.maximum(np.asarray(class_counts, np.float64), 1)
        self.type, self.tau, self.ls = type, tau, label_smoothing
        self.register_buffer("log_prior", torch.tensor(np.log(counts / counts.sum()), dtype=torch.float32))
        w = counts ** -class_weight_power
        self.register_buffer("weight", torch.tensor(w / w.mean(), dtype=torch.float32))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        k = logits.shape[1]
        t = target * (1 - self.ls) + self.ls / k
        if self.type == "logit_adjusted":
            logits = logits + self.tau * self.log_prior
        nll = -(t * F.log_softmax(logits, 1))
        if self.type == "weighted_ce":
            nll = nll * self.weight
            return nll.sum() / (t * self.weight).sum()
        return nll.sum(1).mean()


def seg_loss(logits: torch.Tensor, mask: torch.Tensor, has_mask: torch.Tensor) -> torch.Tensor:
    """BCE + Dice ở độ phân giải của đầu ra (stride 4), chỉ trên ảnh có mask."""
    if has_mask is None or not bool(has_mask.any()):
        return logits.sum() * 0.0
    lg = logits[has_mask]
    m = F.interpolate(mask[has_mask], size=lg.shape[-2:], mode="area")
    bce = F.binary_cross_entropy_with_logits(lg, m)
    p = torch.sigmoid(lg)
    inter = (p * m).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + m.sum((1, 2, 3)) + 1)
    return bce + dice.mean()
