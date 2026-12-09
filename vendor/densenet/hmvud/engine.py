"""Chuẩn bị batch (augmentation trên GPU) và dự đoán (có TTA)."""
import numpy as np
import torch
import torch.nn.functional as F

from .augment import GpuAugment, dihedral, normalize, resize


def _to_float(img_u8: torch.Tensor, device) -> torch.Tensor:
    return img_u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)


def prepare_train_batch(batch, aug: GpuAugment, size, mean, std, meta_groups, device, num_classes=8,
                        use_seg=False, channels_last=True):
    x = _to_float(batch["image"], device)
    m = has = None
    if use_seg:
        mk = batch["mask"].to(device, non_blocking=True).unsqueeze(1).float().div_(255)
        xm = aug.geometric(torch.cat([x, mk], 1), size)
        x, m = xm[:, :3], xm[:, 3:]
        has = batch["has_mask"].to(device, non_blocking=True)
    else:
        x = aug.geometric(x, size)
    x = normalize(aug.vignette(aug.color(x)), mean, std)
    y = F.one_hot(batch["label"].to(device, non_blocking=True), num_classes).float()
    meta = aug.meta_dropout(batch["meta"].to(device, non_blocking=True), meta_groups)
    x, y, meta, m, has = aug.mix(x, y, meta, m, has)
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    return x, y, meta, m, has


def prepare_eval_batch(batch, size, mean, std, device, channels_last=True):
    x = normalize(resize(_to_float(batch["image"], device), size), mean, std)
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    return x, batch["meta"].to(device, non_blocking=True)


@torch.no_grad()
def predict(model, loader, size, mean, std, device, amp=True, tta=1, use_meta=True, channels_last=True):
    """Trả về dict numpy: probs [N,8], label, modality, row. tta = số phép dihedral (1 = không TTA, 8 = đủ)."""
    model.eval()
    out = {"probs": [], "label": [], "modality": [], "row": []}
    amp = amp and device.type == "cuda"
    for batch in loader:
        x, meta = prepare_eval_batch(batch, size, mean, std, device, channels_last)
        p = 0
        for k in range(tta):
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(dihedral(x, k), meta if use_meta else None, return_seg=False)["logits"]
            p = p + logits.float().softmax(1)
        out["probs"].append((p / tta).cpu())
        for k in ("label", "modality", "row"):
            out[k].append(batch[k])
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def ensemble_by_row(preds: list[dict]) -> dict:
    """Gộp nhiều lần dự đoán (nhiều fold/seed) theo `row`, lấy trung bình xác suất."""
    rows = np.unique(np.concatenate([p["row"] for p in preds]))
    pos = {r: i for i, r in enumerate(rows)}
    probs = np.zeros((len(rows), preds[0]["probs"].shape[1]))
    cnt = np.zeros(len(rows))
    label = np.zeros(len(rows), np.int64)
    modality = np.zeros(len(rows), np.int64)
    for p in preds:
        idx = np.array([pos[r] for r in p["row"]])
        probs[idx] += p["probs"]
        cnt[idx] += 1
        label[idx], modality[idx] = p["label"], p["modality"]
    return {"probs": probs / cnt[:, None], "label": label, "modality": modality, "row": rows}
