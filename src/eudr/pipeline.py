"""
EUDRComplianceSystem – end-to-end orchestrator.

Full analysis pipeline:
  1. Satellite acquisition  (GEE live OR local S3 tiles — auto-detected)
  2. Preprocessing          (normalise, NDVI, SAR diff, 224×224 tensors)
  3. Change detection       (Prithvi-100M Siamese + optional AlphaEarth fusion)
  4. Buffer-zone analysis   (5 km leakage risk)
  5. Compliance engine      (RED / YELLOW / GREEN)
  6. Council deliberation   (Gemma 3-agent: technical + legal + report)
  7. PDF generation         (Due Diligence Statement)

Data source selection
---------------------
The system automatically selects the acquisition backend:

  1. **Local tiles** — if ``local_data_dir`` is provided AND the polygon is
     covered by a downloaded challenge tile, data is read from disk.
     AlphaEarth Foundation embeddings are available in this mode.

  2. **GEE live** — for all other polygons (or when no local data dir is given),
     a live Google Earth Engine query is made.  Hansen GFC 2024, WRI Drivers,
     and JRC EUCROPMAP are available in this mode.

Usage
-----
    from eudr.pipeline import EUDRComplianceSystem
    from eudr.schemas import GeoJSONPolygon

    # GEE mode (default, works for any polygon globally)
    system = EUDRComplianceSystem()

    # Local tile mode (challenge dataset, enables AlphaEarth fusion)
    system = EUDRComplianceSystem(local_data_dir="./data/makeathon-challenge")

    polygon = GeoJSONPolygon(coordinates=[[[-5.567,7.234], ...]])
    result = system.analyze(polygon, generate_pdf=True)
    print(result.compliance.status)
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from eudr.acquisition import LocalTileDataAcquisition, SatelliteDataAcquisition
from eudr.compliance import EUDRComplianceEngine, ReportGenerator
from eudr.models import ComplianceCouncil, PrithviChangeDetector
from eudr.preprocessing import GeospatialPreprocessor
from eudr.schemas import AnalysisResult, GeoJSONPolygon

logger = logging.getLogger(__name__)


class EUDRComplianceSystem:
    """
    Façade that coordinates all layers for a single farm-polygon analysis.

    Models are instantiated lazily on the first call to ``analyze()``
    to avoid GPU allocation at import time (important for test environments).

    Parameters
    ----------
    lazy_load:
        Defer heavy model loading until the first analysis call.
        Set to False to pre-warm at startup (long-running API).
    lora_checkpoint:
        Optional path to a LoRA fine-tuned checkpoint.  When supplied, the
        change-detector is loaded with the fine-tuned weights for higher
        accuracy on domain-specific data.
    local_data_dir:
        Path to the downloaded osapiens challenge dataset
        (the directory that contains sentinel-1/, sentinel-2/, aef-embeddings/, …).
        When provided, the system tries local tile acquisition first and enables
        AlphaEarth Foundation embedding fusion in the change detector.
        Falls back to GEE for polygons not covered by any local tile.
    aef_embed_dim:
        Dimensionality of AlphaEarth embeddings (number of bands in the TIF).
        Only used when local_data_dir is set.  Set to 0 to disable AEF fusion
        even when local data is available.
    """

    def __init__(
        self,
        lazy_load: bool = True,
        lora_checkpoint: Optional[str] = None,
        local_data_dir: Optional[str | Path] = None,
        aef_embed_dim: int = 64,
    ) -> None:
        self._lazy = lazy_load
        self._lora_checkpoint = lora_checkpoint
        self._local_data_dir = Path(local_data_dir) if local_data_dir else None
        # Default 64 matches the challenge AEF TIFs; 0 disables fusion entirely
        self._aef_embed_dim = aef_embed_dim

        # Stateless helpers — always ready
        self._engine = EUDRComplianceEngine()
        self._reporter = ReportGenerator()
        self._preprocessor = GeospatialPreprocessor()

        # Lazy-loaded heavy components
        self._gee_acquirer: Optional[SatelliteDataAcquisition] = None
        self._local_acquirer: Optional[LocalTileDataAcquisition] = None
        self._detector: Optional[PrithviChangeDetector] = None
        self._council: Optional[ComplianceCouncil] = None

        if not lazy_load:
            self._load_models()

    # ── Public API ─────────────────────────────────────────────────────────────

    def analyze(
        self,
        polygon: GeoJSONPolygon,
        generate_pdf: bool = True,
        analyze_buffer: bool = True,
    ) -> AnalysisResult:
        """
        Run the complete EUDR compliance pipeline on a single polygon.

        Parameters
        ----------
        polygon:
            GeoJSON polygon for the production plot.
        generate_pdf:
            Generate a PDF Due Diligence Statement.
        analyze_buffer:
            Also run change detection on the 5 km buffer zone.

        Returns
        -------
        AnalysisResult with compliance determination, council analysis, and optional PDF path.
        """
        self._ensure_loaded()

        # ── 1. Satellite data ──────────────────────────────────────────────────
        logger.info("[1/6] Fetching satellite data …")
        raw = self._fetch_data(polygon)
        baseline = raw["baseline_2020"]
        current = raw["current"]
        sar_current = raw.get("sar_current")
        wri_driver  = raw.get("wri_driver")   # full driver dict
        tree_cover  = raw.get("tree_cover")   # forest baseline dict
        crop_map    = raw.get("crop_map")     # JRC EUCROPMAP V1 crop type dict
        aef_baseline = raw.get("aef_baseline")   # AlphaEarth embeddings — only from local tiles
        aef_current  = raw.get("aef_current")
        metadata = raw["metadata"]

        # ── 2. Preprocessing ───────────────────────────────────────────────────
        logger.info("[2/6] Preprocessing imagery (NDVI + SAR fusion) …")
        processed = self._preprocessor.prepare(
            baseline,
            current,
            sar_current=sar_current,
        )
        _log_ndvi_summary(processed.ndvi_change)

        # ── 3. Change detection ────────────────────────────────────────────────
        aef_available = (
            self._aef_embed_dim > 0
            and aef_baseline is not None
            and aef_current is not None
        )
        logger.info(
            "[3/6] Running Prithvi-100M change detection (AEF fusion=%s) …",
            aef_available,
        )

        # Convert AlphaEarth numpy arrays to tensors if available
        aef_t1: Optional[torch.Tensor] = None
        aef_t2: Optional[torch.Tensor] = None
        if aef_available:
            device = self._detector._device
            # [H, W, D] → [1, D, H, W]
            aef_t1 = torch.from_numpy(aef_baseline.astype(np.float32)).permute(2, 0, 1).unsqueeze(0).to(device)
            aef_t2 = torch.from_numpy(aef_current.astype(np.float32)).permute(2, 0, 1).unsqueeze(0).to(device)
            logger.info("AlphaEarth embeddings: shape=%s → tensor %s", aef_baseline.shape, tuple(aef_t1.shape))

        self._detector.eval()
        with torch.no_grad():
            output = self._detector(
                processed.t1_tensor,
                processed.t2_tensor,
                ndvi_change=processed.spectral_change,
                aef_t1=aef_t1,
                aef_t2=aef_t2,
            )
        metrics = self._engine.compute_metrics(output.change_map)
        logger.info(
            "  Change: %.2f%%  (%.2f ha, confidence=%.3f)",
            metrics.change_percentage,
            metrics.loss_area_hectares,
            metrics.change_probability,
        )

        # ── 4. Buffer analysis ─────────────────────────────────────────────────
        buffer_metrics = None
        if analyze_buffer:
            logger.info("[4/6] Analysing 5 km buffer zone …")
            buffer_metrics = self._analyze_buffer(polygon)

        # ── 5. Compliance engine ───────────────────────────────────────────────
        logger.info("[5/6] Computing EUDR compliance …")
        compliance = self._engine.classify(
            metrics,
            buffer_metrics,
            wri_driver=wri_driver,
            tree_cover=tree_cover,
            crop_map=crop_map,
        )
        evidence_hash = self._engine.generate_evidence_hash(polygon, metadata)
        logger.info("  Result: %s (%s)", compliance.status.value, compliance.color.value)

        # ── 6. Council deliberation ────────────────────────────────────────────
        logger.info("[6/6] Council deliberation (Gemma) …")
        council = self._council.deliberate(
            metrics=metrics,
            coordinates=polygon.coordinates[0][0],
            wri_driver=wri_driver,
            tree_cover=tree_cover,
        )

        result = AnalysisResult(
            polygon=polygon,
            metrics=metrics,
            buffer_metrics=buffer_metrics,
            compliance=compliance,
            council=council,
            metadata=metadata,
            evidence_hash=evidence_hash,
        )

        # ── PDF generation ─────────────────────────────────────────────────────
        if generate_pdf:
            logger.info("Generating PDF Due Diligence Statement …")
            pdf_path = self._reporter.generate(result, processed.diff_visualization)
            result.pdf_path = str(pdf_path)

        return result

    def _ensure_loaded(self) -> None:
        if self._detector is None:
            self._load_models()

    def _load_models(self) -> None:
        logger.info("Loading models …")

        # Local tile acquirer (only if a data dir was provided)
        if self._local_data_dir is not None:
            try:
                self._local_acquirer = LocalTileDataAcquisition(self._local_data_dir)
                logger.info("Local tile acquisition ready: %s", self._local_data_dir)
            except Exception as exc:
                logger.warning("Local tile data unavailable (%s) — GEE only", exc)

        # GEE acquirer — always initialised as fallback
        self._gee_acquirer = SatelliteDataAcquisition()

        # Change detector — with or without AlphaEarth fusion
        self._detector = PrithviChangeDetector(
            freeze_backbone=True,
            aef_embed_dim=self._aef_embed_dim,
        )

        # Apply LoRA fine-tuning checkpoint if provided
        if self._lora_checkpoint:
            from eudr.models.fine_tuning import FineTuner
            self._detector.apply_lora()
            FineTuner.load_checkpoint(self._detector, self._lora_checkpoint)
            logger.info("Fine-tuned LoRA checkpoint loaded: %s", self._lora_checkpoint)

        self._council = ComplianceCouncil()
        logger.info("All models ready.")

    def _fetch_data(self, polygon: GeoJSONPolygon) -> dict:
        """
        Fetch satellite data using local tiles when available, otherwise GEE.

        Priority:
          1. Local tile acquisition (faster, offline, includes AlphaEarth embeddings)
          2. GEE live acquisition   (global coverage, includes Hansen/WRI/EUCROPMAP)
        """
        if self._local_acquirer is not None:
            try:
                raw = self._local_acquirer.fetch_baseline_and_current(polygon)
                logger.info("Data source: local tiles (tile_id=%s)", raw["metadata"].get("tile_id"))
                return raw
            except Exception as exc:
                logger.info(
                    "Local tile lookup failed (%s) — falling back to GEE live acquisition", exc
                )

        logger.info("Data source: GEE live acquisition")
        return self._gee_acquirer.fetch_baseline_and_current(polygon)

    def _analyze_buffer(self, polygon: GeoJSONPolygon):
        """Run the change-detection pipeline on the 5 km buffer zone."""
        try:
            buffer_poly = self._engine.build_buffer_polygon(polygon)
            raw_buf = self._fetch_data(buffer_poly)
            proc_buf = self._preprocessor.prepare(
                raw_buf["baseline_2020"],
                raw_buf["current"],
                sar_current=raw_buf.get("sar_current"),
            )
            with torch.no_grad():
                out_buf = self._detector(
                    proc_buf.t1_tensor,
                    proc_buf.t2_tensor,
                    ndvi_change=proc_buf.ndvi_change,
                )
            return self._engine.compute_metrics(out_buf.change_map)
        except Exception as exc:
            logger.warning("Buffer analysis skipped: %s", exc)
            return None


# ── Helper ────────────────────────────────────────────────────────────────────

def _log_ndvi_summary(ndvi_change: "np.ndarray") -> None:  # type: ignore[name-defined]
    """Log NDVI change statistics for diagnostics."""
    try:
        import numpy as np  # noqa: PLC0415
        loss_pct = float(np.mean(ndvi_change < -0.1) * 100)
        gain_pct = float(np.mean(ndvi_change > 0.1) * 100)
        logger.info(
            "  NDVI summary — loss pixels: %.1f%%  gain pixels: %.1f%%",
            loss_pct, gain_pct,
        )
    except Exception:
        pass
