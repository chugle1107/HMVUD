"""Loss phân loại cho dữ liệu mất cân bằng."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassificationLoss(nn.Module):
    """
    kind = "ce"  : cross-entropy thường
           "wce" : cross-entropy có trọng số nghịch tần suất lớp
           "la"  : logit-adjusted CE (Menon et al. 2021) — cộng tau*log(prior) vào logit khi train,
                   suy luận dùng logit gốc → tương đương tối ưu balanced error.
    """

    def __init__(self, class_counts, kind="la", tau=1.0, label_smoothing=0.0):
        super().__init__()
        counts = torch.as_tensor(class_counts, dtype=torch.float32).clamp(min=1)
        prior = counts / counts.sum()
        self.kind = kind
        self.label_smoothing = label_smoothing
        self.register_buffer("log_prior", tau * prior.log())
        w = 1.0 / counts
        self.register_buffer("weight", w / w.sum() * len(counts))
        if kind not in ("ce", "wce", "la"):
            raise ValueError(kind)

    def forward(self, logits, target):
        logits = logits.float()
        if self.kind == "la":
            logits = logits + self.log_prior
        weight = self.weight if self.kind == "wce" else None
        return F.cross_entropy(logits, target, weight=weight, label_smoothing=self.label_smoothing)


class MultiTaskLoss(nn.Module):
    """Tổng loss = phân loại + seg_w·(BCE + Dice) + align_w·KL(mask ‖ bản đồ chú ý).

    Hai loss phụ chỉ tính trên ảnh có mask (~50% ảnh ISIC); mô hình nào không xuất
    seg_logits / attn_logmap (baseline) thì chỉ còn loss phân loại.
    """

    def __init__(self, cls_loss: ClassificationLoss, seg_w=0.5, align_w=0.2, kd_w=0.0, kd_T=2.0,
                 kc_loss: ClassificationLoss = None, kc_w=0.0, kc_classes=(1, 2, 3)):
        super().__init__()
        self.cls, self.seg_w, self.align_w = cls_loss, seg_w, align_w
        self.kd_w, self.kd_T = kd_w, kd_T
        # head phụ nhóm tế bào sừng (BCC/SCC/AK): CE 3 lớp, chỉ trên ảnh thuộc nhóm (xem DermNet.kc_head)
        self.kc_loss, self.kc_w = kc_loss, kc_w
        remap = torch.full((64,), -1, dtype=torch.long)
        remap[list(kc_classes)] = torch.arange(len(kc_classes))
        self.register_buffer("kc_remap", remap, persistent=False)

    def kc_term(self, kc_logits, target):
        t = self.kc_remap[target]
        sel = t >= 0
        if not sel.any():
            return kc_logits.sum() * 0.0  # giữ đồ thị tính toán khi batch không có ảnh nhóm này
        # chia cho cả batch (không chỉ số ảnh trong nhóm) → độ lớn ổn định giữa các batch
        return self.kc_loss(kc_logits[sel], t[sel]) * sel.float().mean()

    def classification(self, out, batch):
        logits = out["logits"]
        ce = self.cls(logits, batch["label"])
        if "lam" in batch:  # CutMix/MixUp: trộn loss theo tỉ lệ trộn ảnh
            lam = batch["lam"]
            ce = lam * ce + (1 - lam) * self.cls(logits, batch["label_b"])
        if self.kd_w > 0 and "soft" in batch:
            # Distillation (Hinton 2015; "born-again", Furlanello 2018): khớp phân phối của mô hình thầy
            # (cùng kiến trúc, train từ đầu trên cùng tập train — KHÔNG dùng dữ liệu/trọng số ngoài).
            # Thầy đã cho xác suất "cân bằng" (logit gốc của logit-adjusted CE) nên học trò so bằng logit gốc.
            T = self.kd_T
            t = batch["soft"].float().clamp_min(1e-8).pow(1 / T)
            t = t / t.sum(1, keepdim=True)
            logp = F.log_softmax(logits.float() / T, 1)
            kd = (t * (t.log() - logp)).sum(1).mean() * T * T
            ce = (1 - self.kd_w) * ce + self.kd_w * kd
        if self.kc_w > 0 and "kc_logits" in out:
            kc = self.kc_term(out["kc_logits"], batch["label"])
            if "lam" in batch:
                kc = batch["lam"] * kc + (1 - batch["lam"]) * self.kc_term(out["kc_logits"], batch["label_b"])
            ce = ce + self.kc_w * kc
        return ce

    def forward(self, out, batch):
        total = self.classification(out, batch)
        hm = batch["has_mask"].bool()
        if not hm.any():
            return total
        mask = batch["mask"][hm]

        if "seg_logits" in out and self.seg_w > 0:
            s = out["seg_logits"][hm].float()
            m = F.interpolate(mask, size=s.shape[2:], mode="area")
            bce = F.binary_cross_entropy_with_logits(s, m)
            p = torch.sigmoid(s)
            inter = (p * m).sum((1, 2, 3))
            dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + m.sum((1, 2, 3)) + 1)
            total = total + self.seg_w * (bce + dice.mean())

        if "attn_logmap" in out and self.align_w > 0:
            logA = out["attn_logmap"][hm].flatten(1)
            m = F.interpolate(mask, size=out["attn_logmap"].shape[2:], mode="area").flatten(1)
            valid = m.sum(1) > 0  # crop có thể cắt mất tổn thương
            if valid.any():
                t = m[valid] / m[valid].sum(1, keepdim=True)
                t = 0.9 * t + 0.1 / t.shape[1]  # làm mềm, tránh log(0)
                kl = (t * (t.log() - logA[valid])).sum(1).mean()
                total = total + self.align_w * kl
        return total
