"""Vòng lặp huấn luyện / đánh giá, EMA, lịch learning rate, checkpoint."""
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


class EMA:
    """Trung bình trượt mũ của trọng số; decay tăng dần ở đầu để EMA không bị "kẹt" ở trọng số ngẫu nhiên."""

    def __init__(self, model, decay=0.999):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])

    def state_dict(self):
        return {"module": self.module.state_dict(), "updates": self.updates}

    def load_state_dict(self, sd):
        self.module.load_state_dict(sd["module"])
        self.updates = sd["updates"]


def warmup_cosine(total_steps: int, warmup_steps: int, min_ratio: float = 0.0):
    def fn(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
    return fn


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def mix_batch(batch, alpha=1.0, cutmix_ratio=0.5):
    """CutMix / MixUp trên GPU cho cả ảnh, mask phân vùng, metadata và nhãn mềm của thầy.

    Trộn ảnh i với ảnh perm[i] theo tỉ lệ lam ~ Beta(alpha, alpha):
      - CutMix: dán một hình chữ nhật của ảnh kia vào (lam = phần diện tích giữ lại); mask dán cùng vị trí.
      - MixUp : cộng tuyến tính lam·x + (1-lam)·x'.
    Loss phân loại thành lam·L(y) + (1-lam)·L(y'). Loss phụ (seg/align) chỉ giữ cặp mà CẢ HAI ảnh có mask,
    vì ảnh không có mask mang mask rỗng → trộn vào sẽ dạy sai.
    """
    x = batch["image"]
    B, _, H, W = x.shape
    perm = torch.randperm(B, device=x.device)
    lam = float(np.random.beta(alpha, alpha))
    if np.random.rand() < cutmix_ratio:
        rh, rw = int(H * math.sqrt(1 - lam)), int(W * math.sqrt(1 - lam))
        cy, cx = np.random.randint(H), np.random.randint(W)
        y0, y1 = max(cy - rh // 2, 0), min(cy + rh // 2, H)
        x0, x1 = max(cx - rw // 2, 0), min(cx + rw // 2, W)
        for k in ("image", "mask"):
            t = batch[k].clone()
            t[:, :, y0:y1, x0:x1] = batch[k][perm, :, y0:y1, x0:x1]
            batch[k] = t
        lam = 1 - (y1 - y0) * (x1 - x0) / (H * W)  # tỉ lệ thật sau khi bị cắt ở biên
        # metadata giữ của ảnh chính (phần lớn diện tích)
    else:
        for k in ("image", "mask", "meta"):
            batch[k] = lam * batch[k] + (1 - lam) * batch[k][perm]
    batch["has_mask"] = batch["has_mask"] & batch["has_mask"][perm]
    batch["label_b"] = batch["label"][perm]
    if "soft" in batch:
        batch["soft"] = lam * batch["soft"] + (1 - lam) * batch["soft"][perm]
    batch["lam"] = lam
    return batch


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, ema, device, cfg,
                    mem_fmt=torch.contiguous_format):
    model.train()
    total, n, bad = 0.0, 0, 0
    amp = cfg["amp"] and device.type == "cuda"
    mix_p = cfg.get("mix_p", 0.0)
    micro = int(cfg.get("micro_batches", 1))
    assert micro == 1 or cfg.get("sam_rho", 0.0) == 0, "micro_batches > 1 chưa hỗ trợ SAM"
    for batch in loader:
        batch = to_device(batch, device)
        if mix_p > 0 and np.random.rand() < mix_p:
            batch = mix_batch(batch, cfg.get("mix_alpha", 1.0), cfg.get("cutmix_ratio", 0.5))
        x = batch["image"].to(memory_format=mem_fmt)
        optimizer.zero_grad(set_to_none=True)
        if micro > 1:
            # Tích lũy gradient: chia batch thành `micro` phần, forward/backward từng phần với loss/micro, rồi
            # cập nhật MỘT lần → cùng batch hiệu dụng, cùng số bước & lịch lr; chỉ để vừa bộ nhớ GPU (E18,
            # EfficientNet-B2 ở 384–448px). Khác batch nguyên duy nhất: thống kê BN tính trên từng phần.
            loss = 0.0
            for idx in torch.arange(x.size(0), device=device).chunk(micro):
                sub = {k: (v[idx] if torch.is_tensor(v) and v.ndim > 0 and v.size(0) == x.size(0) else v)
                       for k, v in batch.items()}
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    li = criterion(model(x[idx], sub["meta"]), sub) / micro
                if not torch.isfinite(li):
                    loss = li
                    break
                scaler.scale(li).backward()
                loss = loss + li.detach()
        else:
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                out = model(x, batch["meta"])
                loss = criterion(out, batch)
        if not torch.isfinite(loss):
            # bỏ qua batch lỗi thay vì dừng cả lần chạy; quá nhiều lần thì mới coi là hỏng thật
            optimizer.zero_grad(set_to_none=True)
            bad += 1
            scheduler.step()
            if bad > 20:
                raise RuntimeError("Loss NaN/Inf > 20 batch trong 1 epoch — giảm learning rate hoặc kiểm tra mô hình")
            continue
        if micro == 1:
            scaler.scale(loss).backward()
        rho = cfg.get("sam_rho", 0.0)
        if rho > 0:
            # SAM (Foret et al. 2021): đẩy trọng số tới điểm "xấu nhất" trong bán kính rho theo hướng gradient,
            # tính gradient ở đó, rồi trả trọng số về chỗ cũ và cập nhật bằng gradient thứ hai.
            # Gradient lần 1 đang bị nhân hệ số GradScaler → tự chia (KHÔNG gọi scaler.unscale_, vì chỉ được gọi
            # một lần mỗi bước và lần 2 còn phải qua scaler). Gradient lần 1 inf/NaN → bỏ bước đẩy, dùng gradient thường.
            s = scaler.get_scale()
            ps = [p for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
            with torch.no_grad():
                gnorm = torch.norm(torch.stack([(p.grad.float() / s).norm() for p in ps]))
            if torch.isfinite(gnorm) and gnorm > 0:
                eps = []
                with torch.no_grad():
                    for p in ps:
                        e = (p.grad.float() / s) * (rho / (gnorm + 1e-12))
                        p.add_(e.to(p.dtype))
                        eps.append(e)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    loss2 = criterion(model(x, batch["meta"]), batch)
                scaler.scale(loss2).backward()
                with torch.no_grad():
                    for p, e in zip(ps, eps):
                        p.sub_(e.to(p.dtype))
        if cfg.get("grad_clip"):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        if ema is not None:
            ema.update(model)
        total += loss.item() * x.size(0)
        n += x.size(0)
    if bad:
        print(f"  [cảnh báo] bỏ qua {bad} batch có loss NaN/Inf trong epoch này", flush=True)
    return total / max(1, n)


@torch.no_grad()
def predict(model, loader, device, amp=True, mem_fmt=torch.contiguous_format):
    """Trả về (probs, labels, modality, index) theo thứ tự loader."""
    model.eval()
    P, L, M, I = [], [], [], []
    for batch in loader:
        batch = to_device(batch, device)
        x = batch["image"].to(memory_format=mem_fmt)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=amp and device.type == "cuda"):
            logits = model(x, batch["meta"])["logits"]
        P.append(torch.softmax(logits.float(), 1).cpu())
        L.append(batch["label"].cpu())
        M.append(batch["modality"].cpu())
        I.append(batch["index"].cpu())
    return (torch.cat(P).numpy(), torch.cat(L).numpy(),
            torch.cat(M).numpy(), torch.cat(I).numpy())
