"""MobileViT-S (Baseline, Apple ICLR 2022) & Clin-MobileViT-S (Proposed) — Built 100% from Scratch.

No `timm`, `torchvision.models`, `torch.hub`, or pretrained weights are used.

Models & Ablation Variants supported via `build_model(variant=...)`:
- `baseline`: Exact MobileViT-S (Mehta & Rastegari, ICLR 2022) + shared Tabular MLP concat + Aux Mask Head.
- `ablation_1`: MobileViT-S + (1) Asymmetry-Aware Cosine QK-Norm Attention (stabilizes scratch ViT + 2D coords).
- `ablation_2`: MobileViT-S + (1) QK-Norm + (2) Bidirectional Clinical Prompt Token inside Transformer stages.
- `full` (`Clin-MobileViT-S`): MobileViT-S + (1) QK-Norm + (2) Clinical Prompt Token + (3) Multi-Scale Border MV2.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, groups: int = 1):
        super().__init__()
        pad = (kernel_size - 1) // 2
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=pad, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class InvertedResidualMV2(nn.Module):
    """MobileNetV2 Inverted Residual block, with optional Multi-Scale Border Depthwise (3x3 // 5x5)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, expand_ratio: int = 4, use_multiscale: bool = False):
        super().__init__()
        hidden_dim = int(round(in_ch * expand_ratio))
        self.use_res = stride == 1 and in_ch == out_ch
        self.use_multiscale = use_multiscale

        self.pw_expand = ConvBNAct(in_ch, hidden_dim, kernel_size=1) if expand_ratio != 1 else nn.Identity()

        if use_multiscale:
            # Split expanded channels into 3x3 (sharp fine edges) and 5x5 (broader irregular lesion border B)
            half = hidden_dim // 2
            rem = hidden_dim - half
            self.dw3 = nn.Sequential(
                nn.Conv2d(half, half, kernel_size=3, stride=stride, padding=1, groups=half, bias=False),
                nn.BatchNorm2d(half),
                nn.SiLU(inplace=True),
            )
            self.dw5 = nn.Sequential(
                nn.Conv2d(rem, rem, kernel_size=5, stride=stride, padding=2, groups=rem, bias=False),
                nn.BatchNorm2d(rem),
                nn.SiLU(inplace=True),
            )
            self.half = half
        else:
            self.dw = ConvBNAct(hidden_dim, hidden_dim, kernel_size=3, stride=stride, groups=hidden_dim)

        self.pw_proj = nn.Sequential(
            nn.Conv2d(hidden_dim, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pw_expand(x)
        if self.use_multiscale:
            h1, h2 = h[:, : self.half], h[:, self.half :]
            h = torch.cat([self.dw3(h1), self.dw5(h2)], dim=1)
        else:
            h = self.dw(h)
        h = self.pw_proj(h)
        return x + h if self.use_res else h


class MultiHeadSelfAttention(nn.Module):
    """Standard scaled dot-product attention (Baseline) vs Cosine QK-Norm Attention (Clin-MobileViT)."""

    def __init__(self, embed_dim: int, num_heads: int = 4, attn_drop: float = 0.0, proj_drop: float = 0.1, use_qknorm: bool = False):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.use_qknorm = use_qknorm

        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        if use_qknorm:
            # Learnable log-temperature per head, initialized to scale ~ 12.0, clamped safely for fp16
            self.logit_scale = nn.Parameter(torch.full((num_heads, 1, 1), math.log(12.0)))

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [BP, N_tokens, D]
        bp, n, d = x.shape
        qkv = self.qkv(x).reshape(bp, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [BP, H, N, head_dim]

        if self.use_qknorm:
            q = F.normalize(q, dim=-1, eps=1e-6)
            k = F.normalize(k, dim=-1, eps=1e-6)
            scale = self.logit_scale.clamp(min=0.0, max=math.log(30.0)).exp().to(q.dtype)
            attn = (q @ k.transpose(-2, -1)) * scale
        else:
            attn = (q @ k.transpose(-2, -1)) * self.scale

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(bp, n, d)
        return self.proj_drop(self.proj(out))


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, ffn_dim: int, num_heads: int = 4, drop: float = 0.1, use_qknorm: bool = False):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads=num_heads, proj_drop=drop, use_qknorm=use_qknorm)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(drop),
            nn.Linear(ffn_dim, embed_dim),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class MobileViTBlock(nn.Module):
    """MobileViT Block (ICLR 2022) extended with:
    1) Asymmetry 2D Coordinate Encoding + QK-Norm Attention (`use_qknorm`)
    2) Bidirectional `[CLINICAL]` Prompt Token interaction (`use_clin_token`)
    """

    def __init__(
        self,
        in_ch: int,
        transformer_dim: int,
        ffn_dim: int,
        n_layers: int,
        patch_h: int = 2,
        patch_w: int = 2,
        num_heads: int = 4,
        drop: float = 0.1,
        use_qknorm: bool = False,
        use_clin_token: bool = False,
        clin_dim: int = 128,
    ):
        super().__init__()
        self.patch_h = patch_h
        self.patch_w = patch_w
        self.patch_area = patch_h * patch_w
        self.use_qknorm = use_qknorm
        self.use_clin_token = use_clin_token

        # Local representation
        self.local_rep = nn.Sequential(
            ConvBNAct(in_ch, in_ch, kernel_size=3),
            nn.Conv2d(in_ch, transformer_dim, kernel_size=1, bias=False),
        )

        # Optional 2D coordinate projection for explicit spatial Asymmetry (A in ABCD) comparison
        if use_qknorm:
            self.coord_proj = nn.Linear(4, transformer_dim, bias=True)

        # Optional bidirectional Clinical Prompt Token projections
        if use_clin_token:
            self.clin_in = nn.Sequential(
                nn.LayerNorm(clin_dim),
                nn.Linear(clin_dim, transformer_dim),
            )
            self.clin_out = nn.Sequential(
                nn.LayerNorm(transformer_dim),
                nn.Linear(transformer_dim, clin_dim),
            )

        # Global Transformer layers
        self.transformer = nn.ModuleList(
            [
                TransformerBlock(transformer_dim, ffn_dim, num_heads=num_heads, drop=drop, use_qknorm=use_qknorm)
                for _ in range(n_layers)
            ]
        )
        self.norm_post = nn.LayerNorm(transformer_dim)

        # Fusion back to CNN map
        self.conv_proj = ConvBNAct(transformer_dim, in_ch, kernel_size=1)
        self.fusion = ConvBNAct(in_ch * 2, in_ch, kernel_size=3)

    def _build_2d_coords(self, gh: int, gw: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Build [1, gh * gw, 4] normalized 2D coordinates (y, x, |y|, |x|) for symmetry/asymmetry awareness."""
        yy = torch.linspace(-1.0, 1.0, gh, device=device, dtype=dtype)
        xx = torch.linspace(-1.0, 1.0, gw, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(yy, xx, indexing="ij")
        coords = torch.stack([grid_y, grid_x, grid_y.abs(), grid_x.abs()], dim=-1).reshape(1, gh * gw, 4)
        return coords

    def forward(
        self, x: torch.Tensor, clin_state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        res = x
        fm = self.local_rep(x)  # [B, D, H, W]
        b, d, orig_h, orig_w = fm.shape

        # Ensure H, W are multiples of patch_h, patch_w (official MobileViT interpolation for e.g. 5x5 at 160px)
        new_h = int(math.ceil(orig_h / self.patch_h) * self.patch_h)
        new_w = int(math.ceil(orig_w / self.patch_w) * self.patch_w)
        if new_h != orig_h or new_w != orig_w:
            fm = F.interpolate(fm, size=(new_h, new_w), mode="bilinear", align_corners=False)

        gh, gw = new_h // self.patch_h, new_w // self.patch_w
        n_patches = gh * gw

        # Unfold: [B, D, gh, ph, gw, pw] -> [B * ph * pw, gh * gw, D]
        patches = fm.reshape(b, d, gh, self.patch_h, gw, self.patch_w)
        patches = patches.permute(0, 3, 5, 2, 4, 1).reshape(b * self.patch_area, n_patches, d)

        if self.use_qknorm:
            coords = self._build_2d_coords(gh, gw, patches.device, patches.dtype)
            patches = patches + self.coord_proj(coords)

        if self.use_clin_token and clin_state is not None:
            # Project clinical state [B, clin_dim] -> [B * P, 1, D] and prepend to patch tokens
            c_tok = self.clin_in(clin_state).unsqueeze(1).repeat_interleave(self.patch_area, dim=0)
            tokens = torch.cat([c_tok, patches], dim=1)  # [B * P, 1 + N, D]
        else:
            tokens = patches

        for blk in self.transformer:
            tokens = blk(tokens)
        tokens = self.norm_post(tokens)

        if self.use_clin_token and clin_state is not None:
            c_updated = tokens[:, 0, :].reshape(b, self.patch_area, d).mean(dim=1)
            clin_state = clin_state + self.clin_out(c_updated)
            patches = tokens[:, 1:, :]
        else:
            patches = tokens

        # Fold back: [B * ph * pw, gh * gw, D] -> [B, D, new_h, new_w]
        fm = patches.reshape(b, self.patch_h, self.patch_w, gh, gw, d)
        fm = fm.permute(0, 5, 3, 1, 4, 2).reshape(b, d, new_h, new_w)

        if new_h != orig_h or new_w != orig_w:
            fm = F.interpolate(fm, size=(orig_h, orig_w), mode="bilinear", align_corners=False)

        fm = self.conv_proj(fm)
        out = self.fusion(torch.cat([res, fm], dim=1))
        return out, clin_state


class TabularMLP(nn.Module):
    """Shared clinical metadata MLP (41 -> 128), matching group convention."""

    def __init__(self, in_dim: int = 41, out_dim: int = 128, drop: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(drop),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, tab: torch.Tensor) -> torch.Tensor:
        return self.net(tab)


class AuxSegmentationHead(nn.Module):
    """BN-stabilized multi-scale Auxiliary Segmentation Head (fp16-safe, active only during training)."""

    def __init__(self, c2: int = 64, c3: int = 96, c4: int = 128, hidden: int = 64):
        super().__init__()
        # Lateral 1x1 + BatchNorm on every branch prevents fp16 variance explosion (cf. README Section 4.3!)
        self.lat2 = ConvBNAct(c2, hidden, kernel_size=1)
        self.lat3 = ConvBNAct(c3, hidden, kernel_size=1)
        self.lat4 = ConvBNAct(c4, hidden, kernel_size=1)
        self.head = nn.Sequential(
            ConvBNAct(hidden, hidden, kernel_size=3),
            nn.Conv2d(hidden, 1, kernel_size=1, bias=True),
        )

    def forward(self, f2: torch.Tensor, f3: torch.Tensor, f4: torch.Tensor, out_size: Tuple[int, int]) -> torch.Tensor:
        p3 = self.lat3(f3) + F.interpolate(self.lat4(f4), size=f3.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.lat2(f2) + F.interpolate(p3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        logits = self.head(p2)
        if logits.shape[-2:] != out_size:
            logits = F.interpolate(logits, size=out_size, mode="bilinear", align_corners=False)
        return logits


class ClinMobileViTS(nn.Module):
    """Unified MobileViT-S (Baseline) and Clin-MobileViT-S (Proposed) with toggleable Ablation switches."""

    def __init__(
        self,
        num_classes: int = 8,
        tabular_dim: int = 41,
        meta_dim: int = 128,
        use_qknorm: bool = True,
        use_clin_token: bool = True,
        use_ms_mv2: bool = True,
        drop_rate: float = 0.1,
        classifier_drop: float = 0.3,
    ):
        super().__init__()
        self.use_qknorm = use_qknorm
        self.use_clin_token = use_clin_token
        self.use_ms_mv2 = use_ms_mv2

        # Stem: H -> H/2
        self.stem = ConvBNAct(3, 16, kernel_size=3, stride=2)

        # Stage 1 (MV2): H/2
        self.stage1 = InvertedResidualMV2(16, 32, stride=1, expand_ratio=4, use_multiscale=use_ms_mv2)

        # Stage 2 (MV2 x3): H/2 -> H/4
        self.stage2 = nn.Sequential(
            InvertedResidualMV2(32, 64, stride=2, expand_ratio=4, use_multiscale=use_ms_mv2),
            InvertedResidualMV2(64, 64, stride=1, expand_ratio=4, use_multiscale=use_ms_mv2),
            InvertedResidualMV2(64, 64, stride=1, expand_ratio=4, use_multiscale=use_ms_mv2),
        )

        # Stage 3 (MV2 + MobileViT L=2, d=144): H/4 -> H/8
        self.stage3_down = InvertedResidualMV2(64, 96, stride=2, expand_ratio=4, use_multiscale=use_ms_mv2)
        self.stage3_mvit = MobileViTBlock(
            in_ch=96,
            transformer_dim=144,
            ffn_dim=288,
            n_layers=2,
            drop=drop_rate,
            use_qknorm=use_qknorm,
            use_clin_token=use_clin_token,
            clin_dim=meta_dim,
        )

        # Stage 4 (MV2 + MobileViT L=4, d=192): H/8 -> H/16
        self.stage4_down = InvertedResidualMV2(96, 128, stride=2, expand_ratio=4, use_multiscale=use_ms_mv2)
        self.stage4_mvit = MobileViTBlock(
            in_ch=128,
            transformer_dim=192,
            ffn_dim=384,
            n_layers=4,
            drop=drop_rate,
            use_qknorm=use_qknorm,
            use_clin_token=use_clin_token,
            clin_dim=meta_dim,
        )

        # Stage 5 (MV2 + MobileViT L=3, d=240 + Conv1x1 640): H/16 -> H/32
        self.stage5_down = InvertedResidualMV2(128, 160, stride=2, expand_ratio=4, use_multiscale=use_ms_mv2)
        self.stage5_mvit = MobileViTBlock(
            in_ch=160,
            transformer_dim=240,
            ffn_dim=480,
            n_layers=3,
            drop=drop_rate,
            use_qknorm=use_qknorm,
            use_clin_token=use_clin_token,
            clin_dim=meta_dim,
        )
        self.conv_head = ConvBNAct(160, 640, kernel_size=1)

        # Clinical Metadata Encoder & Auxiliary Mask Head
        self.tab_mlp = TabularMLP(tabular_dim, out_dim=meta_dim)
        self.aux_seg = AuxSegmentationHead(c2=64, c3=96, c4=128, hidden=64)

        # Final Classifier (640 visual + 128 clinical -> 8 classes)
        self.classifier = nn.Sequential(
            nn.Dropout(classifier_drop),
            nn.Linear(640 + meta_dim, num_classes),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        image: torch.Tensor,
        tabular: torch.Tensor,
        return_aux_mask: bool = False,
        mask_out_size: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, torch.Tensor]:
        clin_emb = self.tab_mlp(tabular)  # [B, 128]
        clin_state = clin_emb if self.use_clin_token else None

        x = self.stem(image)     # [B, 16, H/2, W/2]
        x = self.stage1(x)       # [B, 32, H/2, W/2]
        f2 = self.stage2(x)      # [B, 64, H/4, W/4]

        f3, clin_state = self.stage3_mvit(self.stage3_down(f2), clin_state)  # [B, 96, H/8, W/8]
        f4, clin_state = self.stage4_mvit(self.stage4_down(f3), clin_state)  # [B, 128, H/16, W/16]
        f5, clin_state = self.stage5_mvit(self.stage5_down(f4), clin_state)  # [B, 160, H/32, W/32]

        vis_feat = self.conv_head(f5).mean(dim=(-2, -1))  # Global Avg Pool -> [B, 640]
        final_clin = clin_state if (self.use_clin_token and clin_state is not None) else clin_emb

        logits = self.classifier(torch.cat([vis_feat, final_clin], dim=1))
        out: Dict[str, torch.Tensor] = {"logits": logits}

        if return_aux_mask:
            target_sz = mask_out_size if mask_out_size is not None else (image.shape[-2] // 8, image.shape[-1] // 8)
            out["mask_logits"] = self.aux_seg(f2, f3, f4, out_size=target_sz)
        return out


VARIANT_CONFIGS = {
    "baseline": {"use_qknorm": False, "use_clin_token": False, "use_ms_mv2": False},
    "ablation_1": {"use_qknorm": True, "use_clin_token": False, "use_ms_mv2": False},
    "ablation_2": {"use_qknorm": True, "use_clin_token": True, "use_ms_mv2": False},
    "full": {"use_qknorm": True, "use_clin_token": True, "use_ms_mv2": True},
}


def build_model(
    variant: str = "full",
    num_classes: int = 8,
    tabular_dim: int = 41,
    override_qknorm: Optional[bool] = None,
    override_clin_token: Optional[bool] = None,
    override_ms_mv2: Optional[bool] = None,
) -> ClinMobileViTS:
    if variant not in VARIANT_CONFIGS:
        raise ValueError(f"Unknown variant '{variant}'. Choose from {list(VARIANT_CONFIGS.keys())}")
    cfg = dict(VARIANT_CONFIGS[variant])
    if override_qknorm is not None:
        cfg["use_qknorm"] = override_qknorm
    if override_clin_token is not None:
        cfg["use_clin_token"] = override_clin_token
    if override_ms_mv2 is not None:
        cfg["use_ms_mv2"] = override_ms_mv2
    return ClinMobileViTS(num_classes=num_classes, tabular_dim=tabular_dim, **cfg)
