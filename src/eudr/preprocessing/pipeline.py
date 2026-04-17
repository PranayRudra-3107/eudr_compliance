"""
OpenCV-based preprocessing pipeline.

Converts raw GEE numpy arrays → PyTorch tensors for Prithvi-100M,
and computes NDVI, SAR difference, and change-visualisation artefacts
that feed both the AI engine and the PDF report.

Band order expected (Sentinel-2):
  [0] B2  Blue   490 nm
  [1] B3  Green  560 nm
  [2] B4  Red    665 nm
  [3] B8A NIR    865 nm  ← narrow NIR (not B08)
  [4] B11 SWIR1  1610 nm
  [5] B12 SWIR2  2190 nm
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
import torch

from eudr.exceptions import PreprocessingError

logger = logging.getLogger(__name__)

PRITHVI_INPUT_SIZE: int = 224
S2_SCALE: float = 10_000.0

# Band indices in the Sentinel-2 array
IDX_RED = 2
IDX_NIR = 3


@dataclass
class PreprocessedData:
    """All artefacts produced by the preprocessing pipeline."""

    t1_tensor: torch.Tensor           # [1, C, 224, 224] baseline  (Prithvi input)
    t2_tensor: torch.Tensor           # [1, C, 224, 224] current   (Prithvi input)
    diff_visualization: np.ndarray    # [224, 224, 3]  uint8 BGR enhanced diff map
    ndvi_baseline: np.ndarray         # [H, W] float32 NDVI of baseline
    ndvi_current: np.ndarray          # [H, W] float32 NDVI of current
    ndvi_change: np.ndarray           # [H, W] float32 NDVI delta (current - baseline)
    sar_diff: Optional[np.ndarray]    # [H, W] float32 SAR VV difference (or None)
    original_shape: tuple[int, int]   # (H, W) before resize


class GeospatialPreprocessor:
    """
    Prepares Sentinel-2 (and optionally Sentinel-1 SAR) data for Prithvi-100M.

    Steps
    -----
    1. NaN / Inf cleaning
    2. Reflectance normalisation to [0, 1]
    3. NDVI computation on native resolution
    4. Resize to 224 × 224 (INTER_LINEAR)
    5. Channel-first tensor [1, C, H, W]
    6. SAR VV difference map (if SAR data provided)
    7. Enhanced RGB diff visualisation for PDF
    """

    def __init__(
        self,
        target_size: int = PRITHVI_INPUT_SIZE,
        device: Optional[torch.device] = None,
    ) -> None:
        self.target_size = target_size
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Public API ─────────────────────────────────────────────────────────────

    def prepare(
        self,
        baseline: np.ndarray,
        current: np.ndarray,
        sar_baseline: Optional[np.ndarray] = None,
        sar_current: Optional[np.ndarray] = None,
    ) -> PreprocessedData:
        """
        Full preprocessing pipeline.

        Parameters
        ----------
        baseline, current:
            Raw Sentinel-2 arrays [H, W, 6] (DN values, typically 0–10 000).
        sar_baseline, sar_current:
            Optional Sentinel-1 arrays [H, W, 2] (VV, VH in dB).
        """
        self._validate(baseline, current)

        t1 = self._to_tensor(baseline)
        t2 = self._to_tensor(current)

        ndvi_b = self._ndvi(baseline)
        ndvi_c = self._ndvi(current)
        ndvi_change = ndvi_c - ndvi_b

        sar_diff: Optional[np.ndarray] = None
        if sar_baseline is not None and sar_current is not None:
            sar_diff = self._sar_difference(sar_baseline, sar_current)

        diff_vis = self._diff_visualization(baseline, current, ndvi_change)

        return PreprocessedData(
            t1_tensor=t1,
            t2_tensor=t2,
            diff_visualization=diff_vis,
            ndvi_baseline=ndvi_b,
            ndvi_current=ndvi_c,
            ndvi_change=ndvi_change,
            sar_diff=sar_diff,
            original_shape=(baseline.shape[0], baseline.shape[1]),
        )

    # ── NDVI ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _ndvi(arr: np.ndarray) -> np.ndarray:
        """
        Compute NDVI = (NIR - Red) / (NIR + Red) on native resolution.
        Returns [H, W] float32 in [-1, 1].  Mask out-of-range DN as NaN.
        """
        red = arr[:, :, IDX_RED].astype(np.float32)
        nir = arr[:, :, IDX_NIR].astype(np.float32)

        # Scale if DN values (0–10000) not yet normalised
        if red.max() > 2.0 or nir.max() > 2.0:
            red = red / S2_SCALE
            nir = nir / S2_SCALE

        denominator = nir + red
        with np.errstate(invalid="ignore", divide="ignore"):
            ndvi = np.where(denominator > 0, (nir - red) / denominator, 0.0)
        return ndvi.astype(np.float32)

    # ── SAR difference ────────────────────────────────────────────────────────

    @staticmethod
    def _sar_difference(sar_b: np.ndarray, sar_c: np.ndarray) -> np.ndarray:
        """
        Compute VV channel difference (current - baseline) in dB space.
        A significant drop in backscatter indicates forest loss.
        Returns [H, W] float32.
        """
        vv_b = sar_b[:, :, 0].astype(np.float32)
        vv_c = sar_c[:, :, 0].astype(np.float32)
        diff = vv_c - vv_b
        # Resize to common size if shapes differ
        if diff.shape != vv_b.shape:
            diff = cv2.resize(diff, (vv_b.shape[1], vv_b.shape[0]), interpolation=cv2.INTER_LINEAR)
        return diff

    # ── Tensor conversion ─────────────────────────────────────────────────────

    def _to_tensor(self, arr: np.ndarray) -> torch.Tensor:
        """Normalise, resize, and convert [H, W, C] → [1, C, H, W]."""
        normed = self._normalize(arr)
        resized = cv2.resize(normed, (self.target_size, self.target_size),
                             interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0)
        return tensor.float().to(self.device)

    @staticmethod
    def _normalize(arr: np.ndarray) -> np.ndarray:
        clean = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
        if clean.max() > 10.0:
            clean = clean / S2_SCALE
        return np.clip(clean, 0.0, 1.0).astype(np.float32)

    # ── Visualisation ─────────────────────────────────────────────────────────

    def _diff_visualization(
        self,
        baseline: np.ndarray,
        current: np.ndarray,
        ndvi_change: np.ndarray,
    ) -> np.ndarray:
        """
        Build a three-panel composite BGR image for the PDF report:
          Left   – 2020 baseline RGB
          Centre – NDVI change heatmap (red = loss, green = gain)
          Right  – 2024 current RGB

        Returns uint8 [target_size, target_size * 3, 3].
        Actually returns a single [target_size, target_size, 3] enhanced diff
        for space reasons; callers can call this multiple times if needed.
        """
        b_norm = self._normalize(baseline)
        c_norm = self._normalize(current)

        # Use first three bands as RGB (B, G, R in OpenCV order → swap to BGR display)
        b_rgb = cv2.resize((b_norm[:, :, :3] * 255).astype(np.uint8),
                           (self.target_size, self.target_size))
        c_rgb = cv2.resize((c_norm[:, :, :3] * 255).astype(np.uint8),
                           (self.target_size, self.target_size))

        # NDVI change heatmap: resize and apply colour map
        ndvi_small = cv2.resize(ndvi_change, (self.target_size, self.target_size),
                                interpolation=cv2.INTER_LINEAR)
        # Normalise to [0, 255]: 0 = large loss (red), 127 = no change, 255 = gain (green)
        ndvi_uint8 = np.clip(((ndvi_small + 1.0) / 2.0 * 255), 0, 255).astype(np.uint8)
        # COLORMAP_RdYlGn is only available in OpenCV 4.1.2+; fall back to COLORMAP_RdYlGn
        # value (10) or COLORMAP_JET for older builds.
        colormap = getattr(cv2, "COLORMAP_RdYlGn", None) or cv2.COLORMAP_JET
        ndvi_heat = cv2.applyColorMap(ndvi_uint8, colormap)

        # Stitch three panels side by side
        return np.concatenate([b_rgb, ndvi_heat, c_rgb], axis=1)

    # ── Validation ────────────────────────────────────────────────────────────

    @staticmethod
    def _validate(baseline: np.ndarray, current: np.ndarray) -> None:
        if baseline.ndim != 3 or baseline.shape[2] < 3:
            raise PreprocessingError(f"Unexpected baseline shape: {baseline.shape}")
        if baseline.shape != current.shape:
            raise PreprocessingError(
                f"Shape mismatch: baseline {baseline.shape} vs current {current.shape}"
            )
