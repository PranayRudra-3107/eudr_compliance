"""
LoRA fine-tuning of PrithviChangeDetector.

Two training paths are supported:

1. Local tiles (recommended) — uses the downloaded S3 challenge data with
   GLAD-L / RADD weak labels:

       from eudr.models.fine_tuning import FineTuner
       from eudr.models.change_detector import PrithviChangeDetector

       model = PrithviChangeDetector(freeze_backbone=False)
       model.apply_lora()

       tuner = FineTuner(model)
       tuner.run_local(
           data_dir="./data/makeathon-challenge",
           epochs=10,
           output_path="checkpoints/prithvi_eudr_local.pt",
       )

2. GEE / Hansen labels (requires earthengine-api + auth):

       tuner.run(
           polygons=[polygon1, polygon2, ...],
           epochs=5,
           output_path="checkpoints/prithvi_eudr.pt",
       )
"""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from eudr.acquisition.satellite import SatelliteDataAcquisition
from eudr.exceptions import ModelInferenceError
from eudr.models.change_detector import PrithviChangeDetector
from eudr.preprocessing.pipeline import GeospatialPreprocessor
from eudr.schemas import GeoJSONPolygon

logger = logging.getLogger(__name__)

# Hansen collection on GEE
HANSEN_ASSET = "UMD/hansen/global_forest_change_2023_v1_11"
POST_EUDR_YEARS = list(range(21, 24))  # 2021, 2022, 2023 (Hansen stores 2-digit years)


class HansenPatchDataset(Dataset):
    """
    In-memory dataset of (t1, t2, label) patch triples.

    Each label is a binary [1, 1, H, W] tensor:
      1 = forest loss (post-EUDR cutoff, i.e. lossyear 21-23)
      0 = stable / no loss

    Parameters
    ----------
    patches:
        List of (baseline_array, current_array, loss_mask) triples as numpy arrays.
    preprocessor:
        GeospatialPreprocessor instance for tensor conversion.
    """

    def __init__(
        self,
        patches: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        preprocessor: GeospatialPreprocessor,
    ) -> None:
        self.patches = patches
        self.preprocessor = preprocessor

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        baseline, current, mask = self.patches[idx]
        proc = self.preprocessor.prepare(baseline, current)
        label = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)  # [1, H, W]
        # Provide spectral_change so _train_epoch gets a consistent 4-tuple
        spec = torch.from_numpy(proc.spectral_change).float()            # [H, W]
        return proc.t1_tensor.squeeze(0), proc.t2_tensor.squeeze(0), label, spec


class FineTuner:
    """
    Wraps the training loop for LoRA fine-tuning of PrithviChangeDetector.

    Parameters
    ----------
    model:
        PrithviChangeDetector with LoRA already applied (call model.apply_lora() first).
    learning_rate:
        AdamW learning rate for the LoRA + change-head parameters.
    """

    def __init__(
        self,
        model: PrithviChangeDetector,
        learning_rate: float = 1e-4,
        backbone_lr_scale: float = 0.1,
    ) -> None:
        self.model = model
        self.device = model._device

        # Split trainable parameters into three learning-rate groups:
        #   1. remaining_head — LoRA adapters + AEF modules + change head  → full lr
        #   2. cnn_backbone   — ResNet-50 layer3 (ImageNet pretrained)     → 0.3× lr
        #   3. backbone_params — unfrozen Prithvi ViT blocks (NASA pretrained) → 0.1× lr
        import re
        cnn_params, backbone_params, remaining_head = [], [], []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if "cnn_backbone" in name and "lora_" not in name:
                cnn_params.append(param)
            elif re.search(r"backbone.*blocks\.\d+\.", name) and "lora_" not in name:
                backbone_params.append(param)
            else:
                remaining_head.append(param)

        if not remaining_head and not cnn_params and not backbone_params:
            raise ValueError(
                "No trainable parameters found. Call model.apply_lora() before FineTuner."
            )

        param_groups = [{"params": remaining_head, "lr": learning_rate}]
        if cnn_params:
            cnn_lr = learning_rate * 0.3   # CNN adapts faster than frozen ViT blocks
            param_groups.append({"params": cnn_params, "lr": cnn_lr})
            logger.info(
                "CNN backbone: %d params @ lr=%.2e", len(cnn_params), cnn_lr,
            )
        if backbone_params:
            backbone_lr = learning_rate * backbone_lr_scale
            param_groups.append({"params": backbone_params, "lr": backbone_lr})
            logger.info(
                "Unfrozen ViT blocks: %d params @ lr=%.2e", len(backbone_params), backbone_lr,
            )
        logger.info("Change head / LoRA: %d params @ lr=%.2e", len(remaining_head), learning_rate)
        self.optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
        # Noise-robust loss for weak/noisy labels (RADD+GLAD weak labels can be wrong):
        # - Forward CE (fCE): standard weighted BCE with pos_weight=5 (reduced from 10 to
        #   avoid over-penalising FN from possibly-wrong positive labels)
        # - Reverse CE (rCE): treats pred as the "label" — robust to label noise because
        #   it does not fully trust the target. Uses detached pred to avoid gradient conflicts.
        # - Dice: directly optimises IoU on smoothed targets
        # - Label smoothing (eps=0.05): prevents overconfidence on noisy 1-labels
        _pos_weight = torch.tensor([2.0]).to(self.device)   # reduced from 10 → 2 (precision-focused)
        _smooth_eps = 0.05

        def _dice_loss(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
            p = pred.view(-1)
            t = target.view(-1)
            intersection = (p * t).sum()
            return 1.0 - (2.0 * intersection + smooth) / (p.sum() + t.sum() + smooth)

        def _combined_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            # Apply label smoothing: {0,1} → {eps, 1-eps}
            smooth = target * (1.0 - _smooth_eps) + (1.0 - target) * _smooth_eps
            # Forward CE with pos_weight
            fce = -(
                _pos_weight * smooth * torch.log(pred + 1e-6)
                + (1.0 - smooth) * torch.log(1.0 - pred + 1e-6)
            ).mean()
            # Reverse CE: treats pred as pseudo-label — robust to wrong GT labels
            pred_d = pred.detach().clamp(1e-6, 1.0 - 1e-6)
            rce = -(
                pred_d * torch.log(smooth + 1e-6)
                + (1.0 - pred_d) * torch.log(1.0 - smooth + 1e-6)
            ).mean()
            dice = _dice_loss(pred, smooth)
            return 0.15 * fce + 0.1 * rce + 0.75 * dice

        self.criterion = _combined_loss

    # ── Public API ─────────────────────────────────────────────────────────────

    def run(
        self,
        polygons: list[GeoJSONPolygon],
        epochs: int = 5,
        batch_size: int = 4,
        output_path: Optional[Path] = None,
    ) -> Path:
        """
        Full fine-tuning pipeline:
        1. Fetch Sentinel-2 + Hansen labels for each polygon via GEE
        2. Build HansenPatchDataset
        3. Train for `epochs` epochs
        4. Save checkpoint

        Parameters
        ----------
        polygons:
            Production polygons to train on (fetches surrounding area for diversity).
        epochs:
            Number of training epochs (5 is sufficient for MVP adaptation).
        batch_size:
            Number of patches per gradient step.
        output_path:
            Where to save the model checkpoint.  Defaults to ``checkpoints/`` folder.

        Returns
        -------
        Path to the saved checkpoint.
        """
        logger.info("Collecting Hansen training patches for %d polygons …", len(polygons))
        patches = self._collect_patches(polygons)

        if not patches:
            raise ValueError("No training patches collected. Check GEE connectivity.")

        logger.info("Building dataset from %d patches …", len(patches))
        preprocessor = GeospatialPreprocessor(device=self.device)
        dataset = HansenPatchDataset(patches, preprocessor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

        logger.info("Starting fine-tuning for %d epochs …", epochs)
        self.model.train()
        for epoch in range(1, epochs + 1):
            epoch_loss = self._train_epoch(loader, epoch)
            logger.info("  Epoch %d/%d — loss: %.4f", epoch, epochs, epoch_loss)

        checkpoint_path = self._save(output_path)
        logger.info("Fine-tuning complete. Checkpoint: %s", checkpoint_path)
        return checkpoint_path

    @classmethod
    def load_checkpoint(
        cls,
        model: PrithviChangeDetector,
        checkpoint_path: Path,
    ) -> None:
        """Load a saved fine-tuned checkpoint into an existing model."""
        state = torch.load(checkpoint_path, map_location=model._device)
        model.load_state_dict(state["model_state_dict"], strict=False)
        logger.info("Loaded checkpoint from %s", checkpoint_path)

    def run_local(
        self,
        data_dir: str | Path = "./data/makeathon-challenge",
        label_sources: tuple[str, ...] = ("radd", "gladl", "glads2"),
        baseline_year: int = 2020,
        current_year: int = 2023,
        patch_size: int = 256,
        patches_per_tile: int = 16,
        epochs: int = 10,
        batch_size: int = 4,
        output_path: Optional[Path] = None,
    ) -> Path:
        """
        Fine-tune using the locally downloaded S3 challenge data.

        Builds a LocalTileDataset from the 16 train tiles and their
        GLAD-L / RADD weak labels, then runs the standard training loop.

        Parameters
        ----------
        data_dir:
            Root of the downloaded dataset (contains sentinel-2/, labels/, …).
        label_sources:
            Alert sources to union into the binary label ("radd", "gladl", "glads2").
        baseline_year / current_year:
            Years to use as the pre/post-EUDR S2 composites.
        patch_size:
            Native-resolution crop size before resizing to 224.  512 gives
            each patch ~5 km of real-world context.
        patches_per_tile:
            Number of random crops per tile per epoch.
        epochs:
            Training epochs.
        batch_size:
            Patches per gradient step.
        output_path:
            Checkpoint destination.  Defaults to checkpoints/prithvi_eudr_local.pt.
        """
        from eudr.training.dataset import LocalTileDataset

        logger.info("Building LocalTileDataset from %s …", data_dir)
        dataset = LocalTileDataset(
            data_dir=data_dir,
            label_sources=label_sources,
            baseline_year=baseline_year,
            current_year=current_year,
            patch_size=patch_size,
            patches_per_tile=patches_per_tile,
            augment=True,
        )

        stats = dataset.label_stats()
        logger.info("Label stats (deforestation %% per tile):")
        for tid, pct in sorted(stats.items(), key=lambda x: -x[1]):
            logger.info("  %s: %.2f%%", tid, pct)

        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

        logger.info("Fine-tuning for %d epochs on %d samples …", epochs, len(dataset))
        self.model.train()
        for epoch in range(1, epochs + 1):
            epoch_loss = self._train_epoch(loader, epoch)
            logger.info("  Epoch %d/%d — loss: %.4f", epoch, epochs, epoch_loss)

        checkpoint_path = self._save(output_path or Path("checkpoints/prithvi_eudr_local.pt"))
        logger.info("Fine-tuning complete. Checkpoint: %s", checkpoint_path)
        return checkpoint_path

    # ── Private helpers ────────────────────────────────────────────────────────

    def _train_epoch(self, loader: DataLoader, epoch: int) -> float:
        import torch.nn.functional as F  # noqa: PLC0415
        total_loss = 0.0
        for batch in loader:
            t1, t2, labels = batch[0], batch[1], batch[2]
            spec_change = batch[3] if len(batch) > 3 else None
            # AEF tensors: 5th and 6th items from LocalTileDataset (may be None per sample)
            aef_t1_raw = batch[4] if len(batch) > 4 else None
            aef_t2_raw = batch[5] if len(batch) > 5 else None

            t1     = (t1.unsqueeze(0) if t1.ndim == 3 else t1).to(self.device)
            t2     = (t2.unsqueeze(0) if t2.ndim == 3 else t2).to(self.device)
            labels = labels.to(self.device)
            if spec_change is not None:
                spec_change = spec_change.to(self.device)

            # AEF tensors are None when not available for a tile; DataLoader
            # collates them as a list of None — skip the whole batch in that case
            aef_t1 = aef_t2 = None
            if aef_t1_raw is not None and not isinstance(aef_t1_raw, list):
                try:
                    aef_t1 = aef_t1_raw.to(self.device)   # [B, D, 224, 224]
                    aef_t2 = aef_t2_raw.to(self.device)
                except Exception:
                    aef_t1 = aef_t2 = None

            self.optimizer.zero_grad()
            with torch.amp.autocast(device_type=self.device.type,
                                    enabled=self.device.type == "cuda"):
                output = self.model(t1, t2, ndvi_change=spec_change,
                                    aef_t1=aef_t1, aef_t2=aef_t2)
                pred = output.change_map
                if pred.shape[-2:] != labels.shape[-2:]:
                    pred = F.interpolate(pred, size=labels.shape[-2:],
                                        mode="bilinear", align_corners=False)
                loss = self.criterion(pred, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            total_loss += loss.item()

        return total_loss / max(len(loader), 1)

    def _collect_patches(
        self,
        polygons: list[GeoJSONPolygon],
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        For each polygon, fetch Sentinel-2 imagery and the Hansen loss mask from GEE.
        Returns a list of (baseline, current, mask) numpy triples.
        """
        try:
            import ee  # type: ignore[import]
        except ImportError as exc:
            raise ImportError("earthengine-api required for fine-tuning data collection.") from exc

        acquirer = SatelliteDataAcquisition()
        patches: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

        for i, polygon in enumerate(polygons):
            logger.info("  Fetching patch %d/%d …", i + 1, len(polygons))
            try:
                raw = acquirer.fetch_baseline_and_current(polygon)
                mask = self._fetch_hansen_mask(polygon)
                if mask is not None:
                    patches.append((raw["baseline_2020"], raw["current"], mask))
            except Exception as exc:
                logger.warning("  Skipping polygon %d: %s", i, exc)

        return patches

    @staticmethod
    def _fetch_hansen_mask(polygon: GeoJSONPolygon) -> Optional[np.ndarray]:
        """
        Download the Hansen forest-loss mask for a polygon from GEE.
        Returns binary [H, W] float32 array: 1 = post-EUDR loss, 0 = stable.
        """
        try:
            import ee
            import io
            import urllib.request

            geometry = ee.Geometry.Polygon(polygon.coordinates)
            hansen = ee.Image(HANSEN_ASSET)

            # lossyear band: integer year offset from 2000 (21 = 2021)
            loss_year = hansen.select("lossyear")
            post_eudr_mask = loss_year.gte(21).And(loss_year.lte(23))

            url = post_eudr_mask.getDownloadURL({
                "scale": 10,
                "region": geometry,
                "format": "NPY",
            })
            with urllib.request.urlopen(url) as resp:  # noqa: S310
                data = np.load(io.BytesIO(resp.read()))

            # Structured → plain array
            if data.dtype.names:
                return data[data.dtype.names[0]].astype(np.float32)
            return data.astype(np.float32)

        except Exception as exc:
            logger.warning("Hansen mask fetch failed: %s", exc)
            return None

    def _save(self, output_path: Optional[Path]) -> Path:
        if output_path is None:
            Path("checkpoints").mkdir(exist_ok=True)
            output_path = Path("checkpoints/prithvi_eudr_lora.pt")
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }, output_path)
        return output_path
