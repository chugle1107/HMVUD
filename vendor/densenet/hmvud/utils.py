import copy
import math
import random

import numpy as np
import torch


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def param_groups(model, weight_decay):
    """Không weight decay cho BN và bias."""
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (no_decay if p.ndim <= 1 else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def warmup_cosine(warmup_steps, total_steps, min_ratio):
    def f(step):
        if step < warmup_steps:
            return 0.01 + 0.99 * step / max(1, warmup_steps)
        t = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t))
    return f


def size_at(schedule, epoch, epochs):
    """Progressive resize: schedule = [[tỉ lệ epoch bắt đầu, kích thước], ...]."""
    frac, size = epoch / epochs, schedule[0][1]
    for f, s in schedule:
        if frac >= f:
            size = s
    return int(size)


class ModelEMA:
    """Trung bình động trọng số (kể cả buffer BN). Decay tăng dần ở đầu để EMA không bị kéo về trọng số ngẫu nhiên."""

    def __init__(self, model, decay=0.9995):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay, self.updates = decay, 0
        # state_dict() trả về tensor dùng chung bộ nhớ với tham số -> lấy danh sách 1 lần, cập nhật bằng _foreach
        esd, msd = self.module.state_dict(), model.state_dict()
        keys = list(esd)
        self._ef = [esd[k] for k in keys if esd[k].dtype.is_floating_point]
        self._mf = [msd[k] for k in keys if esd[k].dtype.is_floating_point]
        self._eo = [esd[k] for k in keys if not esd[k].dtype.is_floating_point]
        self._mo = [msd[k] for k in keys if not esd[k].dtype.is_floating_point]

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        torch._foreach_lerp_(self._ef, self._mf, 1 - d)
        for e, m in zip(self._eo, self._mo):
            e.copy_(m)
