"""
Dual-backbone Siamese Change-Detection Network.

Architecture
------------
                   ┌──────────────┐   ┌──────────────┐
  x_t1 ──────────▶│  Prithvi-100M│   │  Prithvi-100M│◀── x_t2
                   │  ViT encoder │   │  ViT encoder │
                   │ (shared wts) │   │ (shared wts) │
                   └──────┬───────┘   └──────┬───────┘
                          │ [B,768,14,14]     │
  x_t1 ──────────▶┌──────┴───────┐   ┌──────┴───────┐◀── x_t2
                   │  ResNet-50   │   │  ResNet-50   │
                   │  CNN encoder │   │  CNN encoder │
                   │ (shared wts) │   │ (shared wts) │
                   └──────┬───────┘   └──────┬───────┘
                          │ [B,1024,14,14]    │
                          └─────── cat ───────┘
                                    │ [B, 3584, 14, 14]
                          + physics_feat [B, 32, 14, 14]
                          + AEF feat    [B,128, 14, 14]
                                    │
                          ┌─────────▼────────┐
                          │ Progressive       │
                          │ Decoder           │
                          │ 14→28→56→112→224  │
                          └─────────┬────────┘
                                    │
                          change_map [B, 1, 224, 224]

Prithvi-100M is loaded from its raw .pt checkpoint (bypassing broken HF path).
ResNet-50 is loaded from torchvision with ImageNet weights, adapted to 6-band
S2 input via a learned 6→3 band projection layer.

ViT captures global context (scene-level change); ResNet captures local edge
and texture patterns (clearing boundaries). Together they outperform either
backbone alone on deforestation detection.
"""
from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eudr.config import settings
from eudr.exceptions import ModelInferenceError

logger = logging.getLogger(__name__)

# Prithvi-100M hidden dimension
HIDDEN_DIM: int = 768

# AlphaEarth Foundation embedding projected dimension.
# AEF embeddings (D-band TIFs) are projected to this size before concatenation.
AEF_PROJ_DIM: int = 128

# Physics prior (spectral_change) projected into this many channels before
# concatenation with Prithvi features. Replaces the hard-coded 90/10 output
# blend — the model now LEARNS how to weight the physics signal.
PHYSICS_PROJ_DIM: int = 32

# Canonical Prithvi input resolution
_PRITHVI_IMG_SIZE: int = 224

# Prithvi config params (from config.json)
_PRITHVI_CFG = dict(
    img_size=224,
    patch_size=(1, 16, 16),
    num_frames=3,
    in_chans=6,
    embed_dim=768,
    depth=12,
    num_heads=12,
    decoder_embed_dim=512,
    decoder_depth=8,
    decoder_num_heads=16,
    mlp_ratio=4.0,
)

# Sentinel-2 band normalisation stats (from Prithvi config.json)
_S2_MEAN = [775.23, 1080.99, 1228.59, 2497.20, 2204.21, 1610.83]
_S2_STD  = [1281.53, 1270.03, 1399.48, 1368.34, 1291.68, 1154.51]


@dataclass
class ChangeDetectionOutput:
    """Raw output from a single forward pass."""

    change_map: torch.Tensor              # [B, 1, H, W] probabilities in [0, 1]
    uncertainty_map: Optional[torch.Tensor] = None  # [B, 1, H, W] std across MC passes, or None


class _AEFEmbeddingFusion(nn.Module):
    """
    Projects AlphaEarth Foundation (AEF) embedding difference to a fixed-size
    feature map that can be concatenated with the Prithvi change features.

    Architecture
    ------------
    aef_t1 [B, D, H, W]  ──┐
                             ├── diff [B, D, H, W] → project → [B, AEF_PROJ_DIM, H, W]
    aef_t2 [B, D, H, W]  ──┘

    The difference (t2 - t1) captures what changed in the embedding space
    between the baseline and current epochs.  A 1×1 Conv reduces D → AEF_PROJ_DIM,
    then a spatial attention gate highlights the most change-informative pixels.
    """

    def __init__(self, embed_dim: int, proj_dim: int = AEF_PROJ_DIM) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(embed_dim, proj_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(proj_dim),
            nn.ReLU(inplace=True),
        )
        # Spatial attention: compress to 1 channel, sigmoid → weight map
        self.attn = nn.Sequential(
            nn.Conv2d(proj_dim, 1, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

    def forward(
        self,
        aef_t1: torch.Tensor,
        aef_t2: torch.Tensor,
        target_size: Optional[tuple[int, int]] = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        aef_t1, aef_t2: [B, D, H, W]  AEF embedding tensors.
        target_size:    (H', W') to resize the output to (Prithvi patch grid size).

        Returns [B, AEF_PROJ_DIM, H', W']
        """
        diff = aef_t2 - aef_t1          # [B, D, H, W]
        feat = self.proj(diff)           # [B, proj_dim, H, W]
        weight = self.attn(feat)         # [B, 1, H, W]
        feat = feat * weight             # attended feature map

        if target_size is not None and feat.shape[-2:] != target_size:
            feat = F.interpolate(feat, size=target_size, mode="bilinear", align_corners=False)
        return feat


class _AEFPixelMLP(nn.Module):
    """
    Per-pixel MLP on AlphaEarth embedding *change* using 1×1 convolutions.

    Operates at the FULL AEF tile resolution (not the 14×14 Prithvi grid) so
    it retains fine-grained spatial detail unavailable to the Prithvi branch.

    Architecture: D → 128 → 64 → 32 → 1 (sigmoid)
    This is equivalent to a per-pixel dense MLP — same as the AlphaEarth
    workshop notebook that achieved F1=0.852 on a held-out tile.

    Parameters
    ----------
    embed_dim:
        AEF embedding dimensionality (64 by default).
    """

    def __init__(self, embed_dim: int = 64) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv2d(embed_dim, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, aef_t1: torch.Tensor, aef_t2: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        aef_t1, aef_t2: [B, D, H, W]

        Returns
        -------
        [B, 1, H, W]  per-pixel deforestation probability from AEF diff.
        """
        return self.mlp(aef_t2 - aef_t1)


class _ProgressiveDecoder(nn.Module):
    """
    Progressive upsampling decoder: 14×14 → 28 → 56 → 112 → 224.

    Replaces the original flat change head that did a single 16× bilinear
    jump (14→224).  Each stage doubles the resolution and halves the channel
    count so the model can learn to refine boundaries at every scale.

    Dropout2d(0.3) in the bottleneck is kept for MC Dropout uncertainty.
    """

    def __init__(self, in_channels: int = HIDDEN_DIM * 2) -> None:
        super().__init__()
        # Channel reduction at 14×14 before spatial expansion (cheap 1×1 conv)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, 512, kernel_size=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.3),  # preserved for MC Dropout uncertainty estimation
        )
        self.up1 = self._up_block(512, 256)   # 14 → 28
        self.up2 = self._up_block(256, 128)   # 28 → 56
        self.up3 = self._up_block(128,  64)   # 56 → 112
        self.up4 = self._up_block( 64,  32)   # 112 → 224
        self.head = nn.Sequential(
            nn.Conv2d(32, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    @staticmethod
    def _up_block(in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.bottleneck(x)   # [B, 512, 14, 14]
        x = self.up1(x)          # [B, 256, 28, 28]
        x = self.up2(x)          # [B, 128, 56, 56]
        x = self.up3(x)          # [B,  64, 112, 112]
        x = self.up4(x)          # [B,  32, 224, 224]
        return self.head(x)      # [B,   1, 224, 224]


class _CNNBackbone(nn.Module):
    """
    ResNet-50 CNN encoder returning [B, 1024, 14, 14] for 224×224 input.

    Complements Prithvi's global attention with local texture / edge features.
    Layer-3 of ResNet-50 naturally produces a 14×14 spatial grid for 224×224
    input — the same grid as Prithvi — so no interpolation is needed before
    concatenation.

    A learned 6→3 band projection adapts the 6-channel Sentinel-2 input to
    the 3-channel RGB space that ResNet was pretrained on.
    """

    CNN_OUT_DIM: int = 1024   # ResNet-50 layer3 output channels

    def __init__(self) -> None:
        super().__init__()
        try:
            import torchvision.models as tvm
            weights = tvm.ResNet50_Weights.IMAGENET1K_V2
            resnet  = tvm.resnet50(weights=weights)
            logger.info("ResNet-50 loaded with ImageNet V2 weights.")
        except Exception:
            import torchvision.models as tvm
            resnet = tvm.resnet50(pretrained=False)
            logger.warning("ResNet-50 loaded without pretrained weights.")

        # Project 6 S2 bands → 3 channels before the ResNet stem
        self.band_proj = nn.Sequential(
            nn.Conv2d(6, 3, kernel_size=1, bias=False),
            nn.BatchNorm2d(3),
        )
        # ResNet up to layer3 — layer4 would give 7×7 which needs interpolation
        self.stem   = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1   # [B, 256,  56, 56]
        self.layer2 = resnet.layer2   # [B, 512,  28, 28]
        self.layer3 = resnet.layer3   # [B, 1024, 14, 14]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Input: [B, 6, 224, 224]  →  Output: [B, 1024, 14, 14]"""
        x = self.band_proj(x)   # [B, 3, 224, 224]
        x = self.stem(x)        # [B, 64,  56, 56]
        x = self.layer1(x)      # [B, 256, 56, 56]
        x = self.layer2(x)      # [B, 512, 28, 28]
        return self.layer3(x)   # [B, 1024, 14, 14]


class PrithviChangeDetector(nn.Module):
    """
    Dual-backbone Siamese change-detection model.

    Prithvi-100M (ViT) + ResNet-50 (CNN) run in parallel on each time step.
    Features are concatenated at the 14×14 patch grid and decoded by a
    progressive upsampling head to a full-resolution change map.

    Parameters
    ----------
    freeze_backbone:
        Freeze all backbone parameters (inference-only mode).
        Set to False only after calling ``apply_lora()``.
    aef_embed_dim:
        Embedding dimensionality of the AlphaEarth Foundation TIFs
        (number of bands in the aef-embeddings/*.tif files).
        Set to 0 (default) to disable AEF fusion — the model then behaves
        identically to the original GEE-only pipeline.
        When >0, the model expects ``aef_t1`` and ``aef_t2`` tensors in ``forward()``.
    """

    # Whether the loaded backbone is the real Prithvi encoder (True)
    # or the ViT-Base fallback (False).
    _is_prithvi: bool = False

    def __init__(
        self,
        freeze_backbone: bool = True,
        aef_embed_dim: int = 0,
    ) -> None:
        super().__init__()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        logger.info("Loading Prithvi-100M backbone …")
        self.backbone, self._is_prithvi = self._load_backbone(device)

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            logger.info("Backbone frozen (inference mode).")

        hidden_dim = _PRITHVI_CFG["embed_dim"] if self._is_prithvi else HIDDEN_DIM

        # ResNet-50 CNN backbone — always trainable (smaller, adapts quickly)
        logger.info("Loading ResNet-50 CNN backbone …")
        self.cnn_backbone = _CNNBackbone().to(device)
        cnn_dim = _CNNBackbone.CNN_OUT_DIM   # 1024

        # Combined per-timestep feature dim: Prithvi + ResNet
        fused_dim = hidden_dim + cnn_dim     # 768 + 1024 = 1792

        # AlphaEarth embedding fusion (optional)
        self._aef_enabled = aef_embed_dim > 0
        if self._aef_enabled:
            self.aef_fusion = _AEFEmbeddingFusion(aef_embed_dim, AEF_PROJ_DIM).to(device)
            # Per-pixel MLP on AEF change at full tile resolution (AlphaEarth notebook F1=0.852)
            self.aef_pixel_mlp = _AEFPixelMLP(aef_embed_dim).to(device)
            # Learned blend gate: sigmoid(gate) ∈ (0,1) controls the mix between
            # the Prithvi progressive-decoder output and the AEF pixel MLP output:
            #   change_map = sigmoid(gate) × prithvi_map + (1−sigmoid(gate)) × aef_mlp_map
            # Init at 1.0 → sigmoid(1.0) ≈ 0.73 → 73% Prithvi decoder, 27% AEF pixel MLP.
            # Prithvi (NASA pre-trained) generalises better to unseen test tiles;
            # AEF pixel MLP provides high-resolution tree-cover change signal.
            # The gate is trainable — gradient descent adjusts the balance.
            self.aef_gate = nn.Parameter(torch.tensor(1.0))
            change_head_in = fused_dim * 2 + AEF_PROJ_DIM
            logger.info(
                "AlphaEarth fusion enabled: embed_dim=%d → proj_dim=%d + pixel MLP",
                aef_embed_dim, AEF_PROJ_DIM,
            )
        else:
            self.aef_fusion = None
            self.aef_pixel_mlp = None
            self.aef_gate = None
            change_head_in = fused_dim * 2   # 3584

        # Physics prior projection: pools spectral_change to patch grid (14×14)
        # and projects 1→PHYSICS_PROJ_DIM channels for the change head.
        # Replaces the hard-coded 90/10 output blend — the model now learns
        # how much to trust the physics signal vs the ViT features.
        self.physics_proj = nn.Sequential(
            nn.Conv2d(1, PHYSICS_PROJ_DIM, kernel_size=1, bias=False),
            nn.BatchNorm2d(PHYSICS_PROJ_DIM),
            nn.ReLU(inplace=True),
        ).to(device)
        change_head_in += PHYSICS_PROJ_DIM

        self.change_head = _ProgressiveDecoder(in_channels=change_head_in).to(device)
        logger.info("Change head input channels: %d (includes %d physics prior channels)",
                    change_head_in, PHYSICS_PROJ_DIM)
        self._device = device
        self._hidden_dim = hidden_dim

    # ── Public methods ─────────────────────────────────────────────────────────

    def forward(
        self,
        x_t1: torch.Tensor,
        x_t2: torch.Tensor,
        ndvi_change: Optional[np.ndarray] = None,
        aef_t1: Optional[torch.Tensor] = None,
        aef_t2: Optional[torch.Tensor] = None,
    ) -> ChangeDetectionOutput:
        """
        Parameters
        ----------
        x_t1, x_t2:
            Sentinel-2 float tensors [B, C, H, W] on the same device as the model.
        ndvi_change:
            Optional [H, W] float32 array of NDVI change (current - baseline).
            When provided, the output is a 10/90 blend of ViT output and an
            NDVI-derived physics prior.
        aef_t1, aef_t2:
            Optional AlphaEarth Foundation embedding tensors [B, D, H, W].
            When provided (and model was built with aef_embed_dim > 0), the
            embedding difference is projected and fused with the Prithvi features
            before the change head, giving the model access to the pre-trained
            AlphaEarth feature space as a third signal alongside Sentinel data.

        Returns
        -------
        ChangeDetectionOutput containing the [B, 1, H, W] probability map.
        """
        try:
            with torch.cuda.amp.autocast(enabled=self._device.type == "cuda"):
                feat_t1 = self._extract_features(x_t1)
                feat_t2 = self._extract_features(x_t2)
                combined = torch.cat([feat_t1, feat_t2], dim=1)  # [B, 2D, 14, 14]

                # ── AlphaEarth patch-grid fusion (optional) ──────────────────
                aef_pixel_prob: Optional[torch.Tensor] = None
                if self._aef_enabled:
                    patch_size = combined.shape[-2:]   # (14, 14) — Prithvi patch grid
                    if aef_t1 is not None and aef_t2 is not None:
                        aef_feat = self.aef_fusion(aef_t1, aef_t2, target_size=patch_size)
                        aef_pixel_prob = self.aef_pixel_mlp(aef_t1, aef_t2)  # [B, 1, H, W]
                    else:
                        # AEF enabled but tensors not supplied — pad zeros to keep
                        # bottleneck channel count consistent (3744 always)
                        aef_feat = torch.zeros(
                            combined.shape[0], AEF_PROJ_DIM, *patch_size,
                            device=combined.device, dtype=combined.dtype,
                        )
                    combined = torch.cat([combined, aef_feat], dim=1)  # [B, 2D+128, 14, 14]

                # ── Physics prior as INPUT feature (not output blend) ─────────
                patch_grid = combined.shape[-2:]   # (14, 14)
                if ndvi_change is not None:
                    ndvi_prior = self._ndvi_to_prior(ndvi_change, self._device)
                    physics_pooled = F.adaptive_avg_pool2d(ndvi_prior, patch_grid)
                else:
                    physics_pooled = torch.zeros(
                        combined.shape[0], 1, *patch_grid, device=self._device
                    )
                physics_feat = self.physics_proj(physics_pooled)   # [B, 32, 14, 14]
                combined = torch.cat([combined, physics_feat], dim=1)

                change_map = self.change_head(combined)            # [B, 1, 224, 224]

                # ── AEF pixel MLP blend (learned gate) ────────────────────────
                if aef_pixel_prob is not None:
                    if aef_pixel_prob.shape[-2:] != change_map.shape[-2:]:
                        aef_pixel_prob = F.interpolate(
                            aef_pixel_prob, size=change_map.shape[-2:],
                            mode="bilinear", align_corners=False,
                        )
                    gate = torch.sigmoid(self.aef_gate)   # scalar ∈ (0, 1)
                    change_map = gate * change_map + (1.0 - gate) * aef_pixel_prob

            return ChangeDetectionOutput(change_map=change_map)
        except Exception as exc:
            raise ModelInferenceError(f"Change detection forward pass failed: {exc}") from exc

    @staticmethod
    def _ndvi_to_prior(
        ndvi_change,   # np.ndarray [H,W] (inference) OR torch.Tensor [B,H,W] (training)
        device: torch.device,
    ) -> torch.Tensor:
        """
        Map spectral change to a pixel-wise forest-loss probability prior.

        Sigmoid formula: sigmoid(-ndvi_change * 10 - 1.5)
          ndvi_change = -0.5  →  prob ≈ 0.98   (strong loss signal)
          ndvi_change = -0.10 →  prob ≈ 0.39   (loss onset)
          ndvi_change =  0.0  →  prob ≈ 0.18   (neutral / no change)
          ndvi_change = +0.3  →  prob ≈ 0.01   (regrowth / vegetation gain)

        Accepts either:
          np.ndarray [H, W]      → returns [1, 1, H, W]  (inference single tile)
          torch.Tensor [B, H, W] → returns [B, 1, H, W]  (training batch)
        """
        if isinstance(ndvi_change, np.ndarray):
            t = torch.from_numpy(ndvi_change.astype(np.float32)).to(device)
            prior = torch.sigmoid(-t * 10.0 - 1.5)
            return prior.unsqueeze(0).unsqueeze(0).clamp(0.0, 1.0)  # [1, 1, H, W]
        else:
            t = ndvi_change.to(device, dtype=torch.float32)
            if t.dim() == 2:
                t = t.unsqueeze(0)   # [1, H, W]
            prior = torch.sigmoid(-t * 10.0 - 1.5).unsqueeze(1)     # [B, 1, H, W]
            return prior.clamp(0.0, 1.0)

    def predict_with_uncertainty(
        self,
        x_t1: torch.Tensor,
        x_t2: torch.Tensor,
        n_passes: int = 20,
        ndvi_change: Optional[np.ndarray] = None,
        aef_t1: Optional[torch.Tensor] = None,
        aef_t2: Optional[torch.Tensor] = None,
    ) -> ChangeDetectionOutput:
        """
        Monte Carlo Dropout inference: run N stochastic forward passes with
        dropout active, then return the mean probability map and pixel-wise
        standard deviation as an epistemic uncertainty estimate.

        High std (~0.2+) means the model is uncertain about that pixel —
        useful for flagging borderline deforestation detections and for
        generating a richer confidence score than a raw probability mean.

        Parameters
        ----------
        n_passes:
            Number of stochastic forward passes (20 is a good balance of
            accuracy vs speed; 10 is fast, 50 is more precise).

        Returns
        -------
        ChangeDetectionOutput with both change_map (mean) and uncertainty_map (std).
        """
        # Enable dropout layers while keeping backbone frozen
        self.change_head.train()
        if self._aef_enabled and self.aef_fusion is not None:
            self.aef_fusion.train()

        samples: list[torch.Tensor] = []
        with torch.no_grad():
            for _ in range(n_passes):
                out = self.forward(x_t1, x_t2, ndvi_change=ndvi_change,
                                   aef_t1=aef_t1, aef_t2=aef_t2)
                samples.append(out.change_map)

        # Restore eval mode
        self.change_head.eval()
        if self._aef_enabled and self.aef_fusion is not None:
            self.aef_fusion.eval()

        stacked = torch.stack(samples, dim=0)      # [N, B, 1, H, W]
        mean_map = stacked.mean(dim=0)             # [B, 1, H, W]
        std_map  = stacked.std(dim=0)              # [B, 1, H, W]

        logger.debug(
            "MC Dropout (%d passes): mean=%.3f  std=%.3f",
            n_passes, float(mean_map.mean()), float(std_map.mean()),
        )
        return ChangeDetectionOutput(change_map=mean_map, uncertainty_map=std_map)

    def apply_lora(self) -> None:
        """
        Apply LoRA adapters to the backbone for parameter-efficient fine-tuning.
        Only ~1-2% of parameters become trainable (use unfreeze_last_blocks to add more).
        """
        try:
            from peft import LoraConfig, get_peft_model  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "peft is required for LoRA fine-tuning. "
                "Install it with: pip install peft"
            ) from exc

        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["qkv", "proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="FEATURE_EXTRACTION",
        )
        self.backbone = get_peft_model(self.backbone, lora_config)
        for name, param in self.backbone.named_parameters():
            param.requires_grad = "lora_" in name

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        logger.info(
            "LoRA applied: %d / %d parameters trainable (%.2f%%)",
            trainable, total, 100 * trainable / total,
        )

    def unfreeze_last_blocks(self, n: int) -> None:
        """
        Fully unfreeze the last n transformer blocks of the backbone so their
        original weights are updated alongside the LoRA adapters.

        Call this AFTER apply_lora().  The FineTuner will automatically use a
        10× lower learning rate for these backbone params to avoid overwriting
        NASA pre-training knowledge (catastrophic forgetting).

        Parameters
        ----------
        n:
            Number of transformer blocks to unfreeze from the end.
            Prithvi has 12 blocks total; n=6 gives ~50% trainable params.
        """
        if n <= 0:
            return

        import re

        # Discover all block indices present in the backbone
        block_indices: set[int] = set()
        for name, _ in self.backbone.named_parameters():
            m = re.search(r"blocks\.(\d+)\.", name)
            if m:
                block_indices.add(int(m.group(1)))

        if not block_indices:
            logger.warning("unfreeze_last_blocks: no transformer blocks found — skipping.")
            return

        total_blocks  = max(block_indices) + 1
        unfreeze_from = max(0, total_blocks - n)

        unfrozen = 0
        for name, param in self.backbone.named_parameters():
            m = re.search(r"blocks\.(\d+)\.", name)
            if m and int(m.group(1)) >= unfreeze_from:
                param.requires_grad = True
                unfrozen += param.numel()

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in self.parameters())
        logger.info(
            "Unfrozen last %d / %d blocks: +%s backbone params  "
            "→ total trainable %s / %s (%.1f%%)",
            n, total_blocks, f"{unfrozen:,}",
            f"{trainable:,}", f"{total:,}", 100 * trainable / total,
        )

    # ── Private ────────────────────────────────────────────────────────────────

    @staticmethod
    def _load_backbone(device: torch.device) -> tuple[nn.Module, bool]:
        """
        Load the geospatial backbone.

        Strategy 1: Prithvi-100M from raw .pt checkpoint (our custom loader,
                     bypasses the broken HF AutoModel / config.json path).
        Strategy 2: ViT-Base/16 fallback (same 768-dim space, public HF model).

        Returns
        -------
        (backbone_module, is_prithvi)
        """
        # ── Strategy 1: direct .pt checkpoint load ─────────────────────────────
        try:
            backbone, ok = PrithviChangeDetector._load_prithvi_direct(device)
            if ok:
                return backbone, True
        except Exception as exc:
            logger.warning("Prithvi direct load failed: %s", exc)

        # ── Strategy 2: HF AutoModel (may work on newer transformers) ──────────
        try:
            backbone = PrithviChangeDetector._load_prithvi_hf(device)
            return backbone, True
        except Exception as exc:
            logger.warning("Prithvi HF AutoModel load failed: %s", exc)

        # ── Strategy 3: ViT-Base/16 fallback ───────────────────────────────────
        logger.warning("Prithvi-100M unavailable — falling back to ViT-Base/16.")
        try:
            from transformers import AutoModel  # noqa: PLC0415
            backbone = AutoModel.from_pretrained(
                "google/vit-base-patch16-224-in21k",
                dtype=torch.float32,
            ).to(device)
            logger.info("Fallback ViT-Base/16 loaded.")
            return backbone, False
        except Exception as exc:
            raise ModelInferenceError(
                f"All backbone loading strategies failed. Last error: {exc}"
            ) from exc

    @staticmethod
    def _load_prithvi_direct(device: torch.device) -> tuple[nn.Module, bool]:
        """
        Load Prithvi-100M encoder directly from the cached .pt checkpoint,
        bypassing the broken HF AutoModel / config.json path.

        The model file ships as a PrithviMAE full state-dict (encoder + decoder).
        We load PrithviMAE, load the weights, then return only the encoder
        (PrithviViT) to save memory and avoid the decoder at inference time.
        """
        # Locate the .pt file in the HF cache
        ckpt_path = _find_prithvi_checkpoint()
        if ckpt_path is None:
            raise FileNotFoundError("Prithvi_EO_V1_100M.pt not found in HF cache.")

        mae_module_path = Path(__file__).parent / "prithvi_mae.py"
        if not mae_module_path.exists():
            # Also look in the HF snapshot alongside the .pt file
            mae_module_path = Path(ckpt_path).parent / "prithvi_mae.py"
        if not mae_module_path.exists():
            raise FileNotFoundError("prithvi_mae.py not found alongside checkpoint.")

        # Dynamically import the prithvi_mae module
        import importlib.util
        spec = importlib.util.spec_from_file_location("prithvi_mae", str(mae_module_path))
        prithvi_mae_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prithvi_mae_mod)

        # Instantiate PrithviMAE with the known config params
        mae = prithvi_mae_mod.PrithviMAE(**_PRITHVI_CFG).to(device)

        # Load the checkpoint — map_location ensures CPU weights for CPU devices
        state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)

        # The .pt contains full PrithviMAE weights (encoder.* + decoder.*)
        missing, unexpected = mae.load_state_dict(state_dict, strict=False)
        if missing:
            logger.debug("Prithvi .pt missing keys (expected pos_embed buffers): %s", missing[:5])
        if unexpected:
            logger.debug("Prithvi .pt unexpected keys: %s", unexpected[:5])

        # Return only the encoder (PrithviViT) — we never need the MAE decoder
        encoder = mae.encoder
        logger.info(
            "Prithvi-100M encoder loaded directly from %s  "
            "(embed_dim=%d, depth=%d, num_frames=%d, in_chans=%d)",
            ckpt_path, _PRITHVI_CFG["embed_dim"], _PRITHVI_CFG["depth"],
            _PRITHVI_CFG["num_frames"], _PRITHVI_CFG["in_chans"],
        )
        return encoder, True

    @staticmethod
    def _load_prithvi_hf(device: torch.device) -> nn.Module:
        """
        Attempt to load Prithvi via HF AutoModel with the num_labels=None
        monkey-patch applied.
        """
        from transformers import AutoModel, PretrainedConfig  # noqa: PLC0415

        # Patch: _create_id_label_maps crashes when num_labels is None
        _orig = PretrainedConfig._create_id_label_maps

        def _patched(self_cfg):
            if getattr(self_cfg, "num_labels", None) is None:
                self_cfg.num_labels = 0
            return _orig(self_cfg)

        PretrainedConfig._create_id_label_maps = _patched
        try:
            backbone = AutoModel.from_pretrained(
                settings.prithvi_model_id,
                trust_remote_code=True,
                ignore_mismatched_sizes=True,
                dtype=torch.float32,
            ).to(device)
            logger.info("Prithvi-100M loaded via HF AutoModel (monkey-patch).")
            return backbone
        finally:
            PretrainedConfig._create_id_label_maps = _orig

    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Run x through BOTH backbones and return concatenated feature map.

        Prithvi-100M → [B, 768,  14, 14]   global attention features
        ResNet-50    → [B, 1024, 14, 14]   local texture / edge features
        Concatenated → [B, 1792, 14, 14]
        """
        vit_feat = (
            self._extract_prithvi_features(x) if self._is_prithvi
            else self._extract_vit_features(x)
        )
        # Resize x to 224×224 for ResNet if needed (same resize Prithvi uses)
        x_cnn = x
        if x_cnn.shape[-2:] != (_PRITHVI_IMG_SIZE, _PRITHVI_IMG_SIZE):
            x_cnn = F.interpolate(x_cnn, size=(_PRITHVI_IMG_SIZE, _PRITHVI_IMG_SIZE),
                                  mode="bilinear", align_corners=False)
        # Pad/trim to 6 channels for band_proj
        if x_cnn.shape[1] < 6:
            pad = torch.zeros(*x_cnn.shape[:1], 6 - x_cnn.shape[1], *x_cnn.shape[2:],
                              device=x_cnn.device)
            x_cnn = torch.cat([x_cnn, pad], dim=1)
        elif x_cnn.shape[1] > 6:
            x_cnn = x_cnn[:, :6]

        cnn_feat = self.cnn_backbone(x_cnn)                      # [B, 1024, 14, 14]

        # Align spatial sizes in case of minor rounding differences
        if cnn_feat.shape[-2:] != vit_feat.shape[-2:]:
            cnn_feat = F.interpolate(cnn_feat, size=vit_feat.shape[-2:],
                                     mode="bilinear", align_corners=False)

        return torch.cat([vit_feat, cnn_feat], dim=1)             # [B, 1792, 14, 14]

    def _extract_prithvi_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from the Prithvi encoder.

        Input:  [B, C, H, W]  (C may be 6 or ≤6 depending on acquisition)
        Output: [B, 768, 14, 14]
        """
        B = x.shape[0]
        device = x.device

        # ── 1. Normalise bands to Prithvi's training statistics ────────────────
        mean = torch.tensor(_S2_MEAN, dtype=torch.float32, device=device).view(1, 6, 1, 1)
        std  = torch.tensor(_S2_STD,  dtype=torch.float32, device=device).view(1, 6, 1, 1)

        # Pad or trim to exactly 6 channels
        if x.shape[1] < 6:
            pad = torch.zeros(B, 6 - x.shape[1], x.shape[2], x.shape[3], device=device)
            x = torch.cat([x, pad], dim=1)
        elif x.shape[1] > 6:
            x = x[:, :6, :, :]

        x = (x - mean) / (std + 1e-6)

        # ── 2. Resize to 224×224 (Prithvi training resolution) ─────────────────
        if x.shape[-2:] != (_PRITHVI_IMG_SIZE, _PRITHVI_IMG_SIZE):
            x = F.interpolate(
                x,
                size=(_PRITHVI_IMG_SIZE, _PRITHVI_IMG_SIZE),
                mode="bilinear",
                align_corners=False,
            )

        # ── 3. Tile single frame to 3 temporal frames: [B,6,H,W]→[B,6,3,H,W] ──
        x_3t = x.unsqueeze(2).expand(-1, -1, 3, -1, -1).contiguous()

        # ── 4. Run encoder (forward_features returns list of block outputs) ─────
        block_outputs = self.backbone.forward_features(x_3t)
        last = block_outputs[-1]  # [B, 1+T*H*W/patches, D] = [B, 589, 768]

        # ── 5. Drop CLS, mean-pool over temporal tokens → [B, 768, 14, 14] ─────
        seq = last[:, 1:, :]          # [B, 588, 768]  (3 frames × 14×14 patches)
        n_patches_per_frame = seq.shape[1] // _PRITHVI_CFG["num_frames"]  # 196
        h = w = int(n_patches_per_frame ** 0.5)                            # 14

        # Reshape: [B, 3, 196, 768] → mean over time → [B, 196, 768]
        seq = seq.view(B, _PRITHVI_CFG["num_frames"], n_patches_per_frame, seq.shape[-1])
        seq = seq.mean(dim=1)          # [B, 196, 768]

        # [B, 196, 768] → [B, 768, 14, 14]
        feat = seq.permute(0, 2, 1).reshape(B, _PRITHVI_CFG["embed_dim"], h, w)
        return feat

    def _extract_vit_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from the ViT-Base fallback backbone.

        Input:  [B, C, H, W]
        Output: [B, 768, 14, 14]
        """
        # ViT-Base expects exactly 3 channels (RGB)
        num_backbone_channels = getattr(
            self.backbone.config, "num_channels",
            getattr(self.backbone.config, "in_chans", 3),
        )
        if x.shape[1] != num_backbone_channels:
            x = x[:, :num_backbone_channels, :, :]

        # ViT-Base expects 224×224
        if x.shape[-2:] != (_PRITHVI_IMG_SIZE, _PRITHVI_IMG_SIZE):
            x = F.interpolate(
                x,
                size=(_PRITHVI_IMG_SIZE, _PRITHVI_IMG_SIZE),
                mode="bilinear",
                align_corners=False,
            )

        out = self.backbone(x)

        if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
            seq = out.last_hidden_state          # [B, N+1, D]
            n_patches = int((x.shape[-1] // 16) ** 2)
            if seq.shape[1] == n_patches + 1:
                seq = seq[:, 1:, :]              # drop CLS → [B, N, D]
        elif hasattr(out, "pooler_output") and out.pooler_output is not None:
            seq = out.pooler_output.unsqueeze(1)  # [B, 1, D]
        else:
            raise ModelInferenceError("ViT backbone returned unrecognised output format.")

        b, n, d = seq.shape
        h = w = int(n ** 0.5)
        if h * w != n:
            h = w = int(n ** 0.5)
            seq = seq[:, : h * w, :]
        return seq.permute(0, 2, 1).reshape(b, d, h, w)


# ── Helper ─────────────────────────────────────────────────────────────────────

def _find_prithvi_checkpoint() -> Optional[str]:
    """
    Locate Prithvi_EO_V1_100M.pt in the HuggingFace cache.
    Returns the path string, or None if not found.
    """
    import os

    cache_root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    hub_root = cache_root / "hub"

    # Walk through model snapshots
    for candidate in hub_root.rglob("Prithvi_EO_V1_100M.pt"):
        return str(candidate)

    # Check the configured model_id path directly
    model_id_slug = settings.prithvi_model_id.replace("/", "--")
    alt_root = hub_root / f"models--{model_id_slug}"
    if alt_root.exists():
        for candidate in alt_root.rglob("Prithvi_EO_V1_100M.pt"):
            return str(candidate)

    return None
