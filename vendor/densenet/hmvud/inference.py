"""Suy luận cho 1 ảnh: tiền xử lý giống lúc tạo cache, ensemble nhiều checkpoint, TTA, Grad-CAM."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from .augment import dihedral, normalize, resize
from .data import CLASSES, NAMES_VI, RISK, encode_metadata
from .models import load_checkpoint_model
from .preprocess import shades_of_gray, square_crop


class Predictor:
    def __init__(self, ckpt_paths, device="cpu", cache_size=256):
        self.device = torch.device(device)
        self.models, self.ckpts = [], []
        for p in ckpt_paths:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            m = load_checkpoint_model(ck, len(ck["meta_names"]))
            self.models.append(m.to(self.device).eval())
            self.ckpts.append(ck)
        if not self.models:
            raise ValueError("không có checkpoint nào")
        ck = self.ckpts[0]
        self.mean = torch.tensor(ck["mean"], device=self.device)
        self.std = torch.tensor(ck["std"], device=self.device)
        self.cache_size = cache_size
        self.sog_p = 6

    @classmethod
    def from_dir(cls, root, device="cpu"):
        return cls(sorted(Path(root).rglob("best.pt")), device)

    def preprocess(self, img: Image.Image) -> tuple[torch.Tensor, np.ndarray]:
        a = shades_of_gray(square_crop(img.convert("RGB"), self.cache_size), self.sog_p)
        x = torch.from_numpy(a).permute(2, 0, 1).float().div(255).unsqueeze(0).to(self.device)
        return x, a

    def encode_meta(self, meta: dict | None) -> torch.Tensor:
        """meta: dict có thể gồm age, sex, site, modality, fitzpatrick, itch, grew, hurt, changed, bleed, elevation.
        Trường thiếu / None = không biết."""
        X, names, _ = encode_metadata(pd.DataFrame([meta or {}]))
        assert names == self.ckpts[0]["meta_names"], "cách mã hóa metadata khác lúc train"
        return torch.from_numpy(X).to(self.device)

    @torch.no_grad()
    def predict(self, img: Image.Image, meta: dict | None = None, tta: int = 8) -> np.ndarray:
        x0, _ = self.preprocess(img)
        mv = self.encode_meta(meta)
        probs = 0
        for m, ck in zip(self.models, self.ckpts):
            x = normalize(resize(x0, ck["eval_size"]), self.mean, self.std)
            xb = torch.cat([dihedral(x, k) for k in range(tta)])
            logits = m(xb, mv.expand(tta, -1), return_seg=False)["logits"]
            probs = probs + logits.softmax(1).mean(0)
        return (probs / len(self.models)).cpu().numpy()

    def gradcam(self, img: Image.Image, meta: dict | None, cls: int) -> np.ndarray:
        """Grad-CAM trên feature map cuối của backbone (model đầu tiên). Trả về heatmap [S,S] trong [0,1]."""
        m, ck = self.models[0], self.ckpts[0]
        x0, _ = self.preprocess(img)
        x = normalize(resize(x0, ck["eval_size"]), self.mean, self.std)
        with torch.enable_grad():
            out = m(x, self.encode_meta(meta), return_seg=False)
            fmap = out["fmap"]
            fmap.retain_grad()
            out["logits"][0, cls].backward()
            m.zero_grad(set_to_none=True)
            w = fmap.grad.mean((2, 3), keepdim=True)
            cam = F.relu((w * fmap).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(self.cache_size, self.cache_size), mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        return cam / (cam.max() + 1e-8)

    @staticmethod
    def summarize(probs: np.ndarray) -> dict:
        groups = {"ác tính": 0.0, "tiền ung thư": 0.0, "lành tính": 0.0}
        for c, p in zip(CLASSES, probs):
            groups[RISK[c]] += float(p)
        top = int(np.argmax(probs))
        return {"top": CLASSES[top], "top_name": NAMES_VI[CLASSES[top]], "top_prob": float(probs[top]),
                "groups": groups, "probs": {c: float(p) for c, p in zip(CLASSES, probs)}}
