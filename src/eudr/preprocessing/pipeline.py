"""
OpenCV-based preprocessing pipeline.

Converts raw GEE numpy arrays → PyTorch tensors for Prithvi-100M,
and computes spectral indices (NDVI, NBR, EVI, NDMI) at native resolution.
The weighted combination of all four index changes is used as the physics
prior signal in the change detector.

Band order expected (Sentinel-2):
  [0] B2  Blue   490 nm
  [1] B3  Green  560 nm
  [2] B4  Red    665 nm
  [3] B8A NIR    865 nm  ← narrow NIR (not B08)
  [4] B11 SWIR1  1610 nm
  [5] B12 SWIR2  2190 nm

Spectral indices
----------------
  NDVI = (NIR - Red)   / (NIR + Red)          vegetation greenness
  NBR  = (NIR - SWIR2) / (NIR + SWIR2)        burn / canopy loss sensitivity
  EVI  = 2.5 × (NIR-Red) / (NIR+6Red-7.5Blue+1)  dense canopy, reduced saturation
  NDMI = (NIR - SWIR1) / (NIR + SWIR1)        canopy moisture stress

Combined change score (passed to model as physics prior):
  spectral_change = 0.35×NDVI_Δ + 0.35×NBR_Δ + 0.15×NDMI_Δ + 0.15×EVI_Δ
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

# Band indices in the 6-band Sentinel-2 array
IDX_BLUE  = 0   # B2  490 nm
IDX_RED   = 2   # B4  665 nm
IDX_NIR   = 3   # B8A 865 nm
IDX_SWIR1 = 4   # B11 1610 nm
IDX_SWIR2 = 5   # B12 2190 nm

# Weights for the combined spectral-change physics prior
# NDVI + NBR are highest — most sensitive to forest canopy loss
_W_NDVI = 0.35
_W_NBR  = 0.35
_W_NDMI = 0.15
_W_EVI  = 0.15


@dataclass
class PreprocessedData:
    """All artefacts produced by the preprocessing pipeline."""

    t1_tensor: torch.Tensor           # [1, C, 224, 224] baseline  (Prithvi input)
    t2_tensor: torch.Tensor           # [1, C, 224, 224] current   (Prithvi input)
    diff_visualization: np.ndarray    # [224, 672, 3]  uint8 BGR 3-panel diff map
    # Individual spectral index changes (current − baseline) at native resolution
    ndvi_change: np.ndarray           # [H, W] float32 — vegetation greenness
    nbr_change:  np.ndarray           # [H, W] float32 — burn / canopy loss
    evi_change:  np.ndarray           # [H, W] float32 — dense canopy EVI
    ndmi_change: np.ndarray           # [H, W] float32 — canopy moisture
    # Weighted combination — this is what the model uses as the physics prior
    spectral_change: np.ndarray       # [H, W] float32 — 0.35×NDVI+0.35×NBR+0.15×NDMI+0.15×EVI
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
        # Different-year TIF files for the same tile can have different native
        # pixel dimensions after reprojection. Resize current to baseline before
        # any band operations so spectral-index subtractions never broadcast-fail.
        if current.shape[:2] != baseline.shape[:2]:
            h, w = baseline.shape[:2]
            current = cv2.resize(
                current.astype(np.float32),
                (w, h),
                interpolation=cv2.INTER_LINEAR,
            )
            logger.debug(
                "Resized current %s → %s to match baseline spatial dims",
                current.shape[:2], (h, w),
            )

        self._validate(baseline, current)

        t1 = self._to_tensor(baseline)
        t2 = self._to_tensor(current)

        # ── Spectral indices at native resolution ─────────────────────────────
        ndvi_change = self._ndvi(current)  - self._ndvi(baseline)
        nbr_change  = self._nbr(current)   - self._nbr(baseline)
        evi_change  = self._evi(current)   - self._evi(baseline)
        ndmi_change = self._ndmi(current)  - self._ndmi(baseline)

        # Weighted combination — used as the physics prior in the change detector
        spectral_change = (
            _W_NDVI * ndvi_change +
            _W_NBR  * nbr_change  +
            _W_NDMI * ndmi_change +
            _W_EVI  * evi_change
        ).astype(np.float32)

        # Water mask: pixels with persistently negative NDVI in BOTH baseline
        # and current are permanent water / bare soil — suppress them so the
        # model never flags rivers or ocean as deforested.
        ndvi_b = self._ndvi(baseline)
        ndvi_c = self._ndvi(current)
        water_mask = (ndvi_b < -0.1) & (ndvi_c < -0.1)
        spectral_change[water_mask] = 0.0

        sar_diff: Optional[np.ndarray] = None
        if sar_baseline is not None and sar_current is not None:
            if sar_current.shape[:2] != sar_baseline.shape[:2]:
                h, w = sar_baseline.shape[:2]
                sar_current = cv2.resize(
                    sar_current.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR
                )
            sar_baseline = self._denoise_sar(sar_baseline)
            sar_current  = self._denoise_sar(sar_current)
            sar_diff = self._sar_difference(sar_baseline, sar_current)

            # Blend SAR VV change into the physics prior (70% optical, 30% SAR).
            # VV backscatter drops when forest is cleared — same negative sign as
            # spectral indices, so we can add them directly after normalisation.
            sar_norm = np.clip(sar_diff / 10.0, -1.0, 1.0).astype(np.float32)
            if sar_norm.shape != spectral_change.shape:
                sar_norm = cv2.resize(
                    sar_norm,
                    (spectral_change.shape[1], spectral_change.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
            spectral_change = (0.70 * spectral_change + 0.30 * sar_norm).astype(np.float32)
            logger.debug("SAR VV blended into spectral_change (70%% optical + 30%% SAR)")

        diff_vis = self._diff_visualization(baseline, current, ndvi_change)

        return PreprocessedData(
            t1_tensor=t1,
            t2_tensor=t2,
            diff_visualization=diff_vis,
            ndvi_change=ndvi_change,
            nbr_change=nbr_change,
            evi_change=evi_change,
            ndmi_change=ndmi_change,
            spectral_change=spectral_change,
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

    @staticmethod
    def _nbr(arr: np.ndarray) -> np.ndarray:
        """NBR = (NIR - SWIR2) / (NIR + SWIR2)  ∈ [-1, 1].
        Highly sensitive to canopy loss and burn scars."""
        nir  = arr[:, :, IDX_NIR].astype(np.float32)
        swir2 = arr[:, :, IDX_SWIR2].astype(np.float32)
        if nir.max() > 2.0 or swir2.max() > 2.0:
            nir /= S2_SCALE; swir2 /= S2_SCALE
        denom = nir + swir2
        with np.errstate(invalid="ignore", divide="ignore"):
            nbr = np.where(denom > 0, (nir - swir2) / denom, 0.0)
        return nbr.astype(np.float32)

    @staticmethod
    def _evi(arr: np.ndarray) -> np.ndarray:
        """EVI = 2.5 × (NIR-Red) / (NIR + 6×Red - 7.5×Blue + 1)  ∈ [-1, ~2].
        Reduces saturation in dense canopy; more sensitive than NDVI in high-biomass areas."""
        blue = arr[:, :, IDX_BLUE].astype(np.float32)
        red  = arr[:, :, IDX_RED].astype(np.float32)
        nir  = arr[:, :, IDX_NIR].astype(np.float32)
        if nir.max() > 2.0:
            blue /= S2_SCALE; red /= S2_SCALE; nir /= S2_SCALE
        denom = nir + 6.0 * red - 7.5 * blue + 1.0
        with np.errstate(invalid="ignore", divide="ignore"):
            evi = np.where(np.abs(denom) > 1e-6, 2.5 * (nir - red) / denom, 0.0)
        return np.clip(evi, -1.0, 2.0).astype(np.float32)

    @staticmethod
    def _ndmi(arr: np.ndarray) -> np.ndarray:
        """NDMI = (NIR - SWIR1) / (NIR + SWIR1)  ∈ [-1, 1].
        Canopy moisture content — drops when trees are stressed or removed."""
        nir   = arr[:, :, IDX_NIR].astype(np.float32)
        swir1 = arr[:, :, IDX_SWIR1].astype(np.float32)
        if nir.max() > 2.0 or swir1.max() > 2.0:
            nir /= S2_SCALE; swir1 /= S2_SCALE
        denom = nir + swir1
        with np.errstate(invalid="ignore", divide="ignore"):
            ndmi = np.where(denom > 0, (nir - swir1) / denom, 0.0)
        return ndmi.astype(np.float32)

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
        """Normalise, denoise, resize, and convert [H, W, C] → [1, C, H, W]."""
        normed = self._normalize(arr)
        denoised = self._denoise_s2(normed)
        resized = cv2.resize(denoised, (self.target_size, self.target_size),
                             interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0)
        return tensor.float().to(self.device)

    @staticmethod
    def _normalize(arr: np.ndarray) -> np.ndarray:
        clean = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
        if clean.max() > 10.0:
            clean = clean / S2_SCALE
        return np.clip(clean, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _denoise_s2(arr: np.ndarray) -> np.ndarray:
        """
        Remove sensor and atmospheric noise from a normalised S2 image [H, W, C].

        Uses a bilateral filter per band:
          - Smooths flat regions (noise removal)
          - Preserves sharp edges (forest boundaries stay crisp)

        Parameters: d=5 (neighbourhood diameter), sigmaColor=0.05, sigmaSpace=5
        These are conservative — enough to suppress noise without blurring
        real deforestation boundaries.
        """
        out = np.empty_like(arr)
        for c in range(arr.shape[2]):
            band = arr[:, :, c]
            # bilateralFilter requires float32 in [0,1]
            out[:, :, c] = cv2.bilateralFilter(
                band.astype(np.float32),
                d=5,             # pixel neighbourhood diameter
                sigmaColor=0.05, # how much colour difference is smoothed (0.05 = tight)
                sigmaSpace=5,    # spatial extent of smoothing (pixels)
            )
        return out

    @staticmethod
    def _denoise_sar(arr: np.ndarray) -> np.ndarray:
        """
        Remove SAR speckle noise from a [H, W, C] SAR array.

        Median filter is the standard for SAR speckle — it eliminates
        salt-and-pepper speckle while preserving forest/non-forest boundaries.
        Kernel size 3×3 is a conservative choice that avoids over-smoothing.
        """
        out = np.empty_like(arr)
        for c in range(arr.shape[2]):
            out[:, :, c] = cv2.medianBlur(
                arr[:, :, c].astype(np.float32), ksize=3
            )
        return out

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
