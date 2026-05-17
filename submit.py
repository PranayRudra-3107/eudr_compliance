"""
Makeathon submission generator — runs change-detection on all test tiles
and writes one GeoJSON per tile to ./submission/.

Usage
-----
  # Always pass --checkpoint to use your trained model (required for good results)
  python submit.py --checkpoint checkpoints/aef_v3.pt

  python submit.py --checkpoint checkpoints/aef_v3.pt --threshold 0.45
  python submit.py --checkpoint checkpoints/aef_v3.pt --split train   # self-evaluate
  python submit.py --checkpoint checkpoints/aef_v3.pt --no-temporal   # faster
  python submit.py --checkpoint checkpoints/aef_v3.pt --min-area-ha 2.0
  python submit.py --no-aef                                            # disable AEF fusion

Output
------
  submission/
  ├── pred_{tile_id}.geojson        one file per tile (EPSG:4326 polygon FeatureCollection)
  └── submission_summary.geojson    combined FeatureCollection across all tiles

Each polygon feature has:
  "time_step": 2207              YYMM integer (e.g. July 2022)
  "confidence": 0.847            mean model probability inside polygon
  "uncertainty": 0.031           mean MC Dropout std (if mc_passes > 0)
  "tile_id": "18NWG_6_6"
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# Default paths
DEFAULT_DATA_DIR  = "./data/makeathon-challenge"
DEFAULT_OUT_DIR   = "./submission"
DEFAULT_THRESHOLD   = 0.45
DEFAULT_AEF_DIM     = 64    # AEF embedding bands in the challenge TIFs
DEFAULT_MIN_AREA_HA = 0.5   # polygons smaller than this are discarded (ha)


def _load_tile_geometries(data_dir: Path, split: str) -> list[dict]:
    """Load tile features from the metadata GeoJSON."""
    meta_path = data_dir / "metadata" / f"{split}_tiles.geojson"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Tile metadata not found: {meta_path}\n"
            "Run: python download_data.py --sensors metadata"
        )
    with open(meta_path) as f:
        geo = json.load(f)
    features = geo.get("features", [])
    log.info("Loaded %d %s tile(s) from %s", len(features), split, meta_path)
    return features


def _tile_id(feature: dict) -> str:
    p = feature.get("properties", {})
    return str(p.get("tile_id") or p.get("name") or p.get("id") or feature.get("id", "unknown"))


def _tile_polygon_coords(feature: dict) -> list:
    """Return the outer ring coordinates of the tile geometry."""
    geom = feature["geometry"]
    if geom["type"] == "Polygon":
        return geom["coordinates"]
    elif geom["type"] == "MultiPolygon":
        # Use the largest ring
        return max(geom["coordinates"], key=lambda r: len(r[0]))
    raise ValueError(f"Unsupported geometry type: {geom['type']}")


TEMPORAL_YEARS = [2021, 2022, 2023, 2024]  # years to scan for temporal prediction


def _run_inference(
    detector,
    preprocessor,
    s2_baseline: "np.ndarray",
    s2_current: "np.ndarray",
    sar_baseline: "Optional[np.ndarray]",
    sar_current: "Optional[np.ndarray]",
    aef_baseline: "Optional[np.ndarray]",
    aef_current: "Optional[np.ndarray]",
    aef_embed_dim: int,
    device,
    mc_passes: int = 0,
) -> "tuple[np.ndarray, Optional[np.ndarray]]":
    """
    Run inference. Returns (change_map, uncertainty_map) both [H,W] float32.

    When mc_passes > 0, uses Monte Carlo Dropout (N stochastic passes) to
    produce an epistemic uncertainty estimate alongside the mean probability map.
    When mc_passes == 0, runs a single deterministic forward pass and returns
    uncertainty_map=None.
    """
    processed = preprocessor.prepare(
        s2_baseline, s2_current,
        sar_baseline=sar_baseline,
        sar_current=sar_current,
    )

    aef_t1 = aef_t2 = None
    if aef_embed_dim > 0 and aef_baseline is not None and aef_current is not None:
        aef_t1 = torch.from_numpy(aef_baseline.astype(np.float32)).permute(2, 0, 1).unsqueeze(0).to(device)
        aef_t2 = torch.from_numpy(aef_current.astype(np.float32)).permute(2, 0, 1).unsqueeze(0).to(device)

    if mc_passes > 0:
        output = detector.predict_with_uncertainty(
            processed.t1_tensor,
            processed.t2_tensor,
            n_passes=mc_passes,
            ndvi_change=processed.spectral_change,
            aef_t1=aef_t1,
            aef_t2=aef_t2,
        )
        change_map = output.change_map.squeeze().cpu().numpy()
        uncertainty_map = output.uncertainty_map.squeeze().cpu().numpy() if output.uncertainty_map is not None else None
    else:
        with torch.no_grad():
            output = detector(
                processed.t1_tensor,
                processed.t2_tensor,
                ndvi_change=processed.spectral_change,
                aef_t1=aef_t1,
                aef_t2=aef_t2,
            )
        change_map = output.change_map.squeeze().cpu().numpy()
        uncertainty_map = None

    return change_map, uncertainty_map


def _clean_prediction(change_map: "np.ndarray", threshold: float) -> "np.ndarray":
    """
    Post-process a raw probability map to remove noise before vectorisation.

    Steps
    -----
    1. Threshold → binary mask
    2. OPEN  (erosion→dilation, 5×5) — removes isolated speckle / thin false-positive patches
    3. CLOSE (dilation→erosion, 7×7) — fills small holes inside real deforested patches
    4. Second OPEN (3×3) — removes any residual 1-2 pixel noise reintroduced by CLOSE
    """
    import cv2
    binary = (change_map >= threshold).astype(np.uint8)

    k3 = np.ones((3, 3), np.uint8)
    k5 = np.ones((5, 5), np.uint8)

    # Fill small holes inside real deforestation patches (recovers FN inside patches)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k5, iterations=1)
    # Remove only single-pixel salt noise (3×3 is conservative — keeps real patches)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  k3, iterations=1)

    return binary.astype(np.float32)


def _to_yymm(time_step) -> int:
    """Convert time_step string to YYMM integer (e.g. '2024-01' → 2401, '2024' → 2400)."""
    if time_step is None:
        return 0
    s = str(time_step).strip()
    if len(s) >= 7 and s[4] == "-":          # "YYYY-MM"
        yy = int(s[2:4])
        mm = int(s[5:7])
        return yy * 100 + mm
    if len(s) == 4 and s.isdigit():           # "YYYY"
        return int(s[2:4]) * 100
    try:
        return int(s)
    except ValueError:
        return 0


def run_submission(
    data_dir: str = DEFAULT_DATA_DIR,
    out_dir:  str = DEFAULT_OUT_DIR,
    split:    str = "test",
    threshold: float = DEFAULT_THRESHOLD,
    aef_embed_dim: int = DEFAULT_AEF_DIM,
    baseline_year: int = 2020,
    current_year:  int = 2023,
    temporal: bool = True,
    min_area_ha: float = DEFAULT_MIN_AREA_HA,
    mc_passes: int = 20,
    checkpoint: str | None = None,
) -> dict:
    """
    Run inference on all tiles in the given split and write submission GeoJSONs.

    Returns a summary dict with per-tile statistics.
    """
    sys.path.insert(0, str(Path(__file__).parent / "src"))

    from eudr.acquisition.local_tiles import LocalTileDataAcquisition
    from eudr.models.change_detector import PrithviChangeDetector
    from eudr.preprocessing.pipeline import GeospatialPreprocessor
    from eudr.schemas import GeoJSONPolygon
    from submission_utils import (
        prediction_to_raster, raster_to_geojson, submission_stats,
        estimate_deforestation_year, estimate_deforestation_month,
    )

    data_dir_path = Path(data_dir)
    out_dir_path  = Path(out_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)

    # ── Load tile index ────────────────────────────────────────────────────────
    features = _load_tile_geometries(data_dir_path, split)
    if not features:
        raise RuntimeError(f"No {split} tiles found in {data_dir_path}/metadata/")

    # ── Check AEF availability ─────────────────────────────────────────────────
    aef_dir = data_dir_path / "aef-embeddings" / split
    aef_available = aef_dir.exists() and any(aef_dir.glob("*.tiff"))
    if not aef_available:
        log.warning(
            "AEF embeddings not found in %s — running without AlphaEarth fusion.\n"
            "Download with: python download_data.py --sensors aef-embeddings --split %s",
            aef_dir, split,
        )
        aef_embed_dim = 0

    # ── Initialise models (once, shared across all tiles) ─────────────────────
    log.info("Loading models (aef_embed_dim=%d) …", aef_embed_dim)
    detector = PrithviChangeDetector(freeze_backbone=True, aef_embed_dim=aef_embed_dim)
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu")
        detector.load_state_dict(state["model_state_dict"], strict=False)
        log.info("Loaded checkpoint: %s", checkpoint)
    else:
        log.warning("No --checkpoint provided — using untrained base model weights")
    detector.eval()
    device = detector._device
    MC_PASSES = mc_passes  # 0 = no MC Dropout (faster); 20 = reliable uncertainty

    preprocessor = GeospatialPreprocessor()
    acquirer     = LocalTileDataAcquisition(data_dir_path, split=split)

    summary: dict[str, dict] = {}
    all_features: list[dict] = []   # accumulates features for combined GeoJSON

    for feat in features:
        tile_id = _tile_id(feat)
        log.info("=" * 60)
        log.info("Processing tile: %s", tile_id)

        try:
            coords = _tile_polygon_coords(feat)
            polygon = GeoJSONPolygon(coordinates=coords)

            # ── 1. Load baseline S2 + AEF (shared across all years) ───────────
            raw_base = acquirer.fetch_baseline_and_current(
                polygon,
                baseline_year=baseline_year,
                current_year=current_year,
            )
            tile_meta = raw_base["tile_rasterio_meta"]
            tile_h    = tile_meta["height"]
            tile_w    = tile_meta["width"]
            s2_base   = raw_base["baseline_2020"]
            aef_base  = raw_base.get("aef_baseline")

            # ── 2. Main inference (baseline → current_year) with MC Dropout ──
            log.info("Inference: %d → %d  (MC passes=%d)", baseline_year, current_year, MC_PASSES)
            main_map, main_uncertainty = _run_inference(
                detector, preprocessor,
                s2_base, raw_base["current"],
                raw_base.get("sar_baseline"),
                raw_base.get("sar_current"),
                aef_base, raw_base.get("aef_current"),
                aef_embed_dim, device,
                mc_passes=MC_PASSES,
            )
            if main_uncertainty is not None:
                log.info(
                    "  change_map shape=%s  mean=%.3f  uncertainty_mean=%.3f  pixels>thr=%.1f%%",
                    main_map.shape, float(main_map.mean()), float(main_uncertainty.mean()),
                    float((main_map >= threshold).mean()) * 100,
                )
            else:
                log.info(
                    "  change_map shape=%s  mean=%.3f  pixels>thr=%.1f%%",
                    main_map.shape, float(main_map.mean()),
                    float((main_map >= threshold).mean()) * 100,
                )

            # ── 3. Temporal scan (bonus: per-year change maps) ─────────────────
            year_map: np.ndarray | None = None
            month_map: np.ndarray | None = None
            # Accumulate uncertainty across temporal passes (average)
            uncertainty_maps: list[np.ndarray] = []
            if main_uncertainty is not None:
                uncertainty_maps.append(main_uncertainty)

            if temporal:
                scan_years = [y for y in TEMPORAL_YEARS if y != current_year]
                change_maps_by_year: dict[int, np.ndarray] = {current_year: main_map}

                for yr in scan_years:
                    try:
                        raw_yr = acquirer.fetch_baseline_and_current(
                            polygon,
                            baseline_year=baseline_year,
                            current_year=yr,
                        )
                        # Temporal scan uses single pass for speed (uncertainty from main pass)
                        cm, _ = _run_inference(
                            detector, preprocessor,
                            s2_base, raw_yr["current"],
                            raw_yr.get("sar_baseline"),
                            raw_yr.get("sar_current"),
                            aef_base, raw_yr.get("aef_current"),
                            aef_embed_dim, device,
                            mc_passes=0,
                        )
                        if cm.shape != (tile_h, tile_w):
                            import cv2 as _cv2
                            cm = _cv2.resize(cm, (tile_w, tile_h), interpolation=_cv2.INTER_LINEAR)
                        change_maps_by_year[yr] = cm
                        log.info(
                            "  Year %d — pixels>thr=%.1f%%", yr,
                            float((cm >= threshold).mean()) * 100,
                        )
                    except Exception as exc:
                        log.warning("  Skipping year %d: %s", yr, exc)

                year_map = estimate_deforestation_year(
                    change_maps_by_year, threshold, tile_h, tile_w
                )
                # Use union of all years as the binary deforestation mask
                combined_map = (year_map > 0).astype(np.float32)

                # ── Bonus: refine year → month using per-month NDVI ───────────
                try:
                    import cv2 as _cv2
                    # Baseline NDVI at tile resolution for month comparison
                    red_b = s2_base[:, :, 2].astype(np.float32) / 10_000.0
                    nir_b = s2_base[:, :, 3].astype(np.float32) / 10_000.0
                    denom = nir_b + red_b
                    with np.errstate(invalid="ignore", divide="ignore"):
                        baseline_ndvi = np.where(denom > 0, (nir_b - red_b) / denom, 0.0).astype(np.float32)
                    month_map = estimate_deforestation_month(
                        acquirer, tile_id, year_map, baseline_ndvi
                    )
                    log.info("  Month-level dating complete.")
                except Exception as exc:
                    log.warning("  Month dating failed (year-level used): %s", exc)
            else:
                combined_map = main_map

            # Keep raw probabilities for confidence scoring before cleaning
            prob_map = combined_map.copy()
            # Average uncertainty across all MC passes collected
            uncertainty_map: np.ndarray | None = (
                np.mean(np.stack(uncertainty_maps, axis=0), axis=0)
                if uncertainty_maps else None
            )

            # ── 4. Post-process: remove noise, fill holes ──────────────────────
            thr = 0.5 if temporal else threshold
            combined_map = _clean_prediction(combined_map, threshold=thr)
            log.info(
                "  After cleaning: deforested=%.1f%%",
                float(combined_map.mean()) * 100,
            )

            # ── 5. Write binary GeoTIFF ────────────────────────────────────────
            with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tmp:
                tmp_raster = tmp.name

            prediction_to_raster(combined_map, tile_meta, tmp_raster, threshold=0.5,
                                 min_area_ha=min_area_ha)

            # ── 6. Convert to per-tile GeoJSON (kept for UI tile viewer) ──────
            geojson_path = out_dir_path / f"pred_{tile_id}.geojson"
            geojson = raster_to_geojson(
                tmp_raster,
                output_path=geojson_path,
                year_map=year_map,
                month_map=month_map,
                prob_map=prob_map,
                uncertainty_map=uncertainty_map,
            )

            Path(tmp_raster).unlink(missing_ok=True)

            # ── 7. Rewrite time_step as YYMM integer and accumulate ───────────
            for f in geojson.get("features", []):
                props = f.get("properties") or {}
                ts = props.get("time_step")
                props["time_step"] = _to_yymm(ts)
                props["tile_id"]   = tile_id
                f["properties"]    = props
            all_features.extend(geojson.get("features", []))

            stats = submission_stats(geojson)
            summary[tile_id] = {**stats, "geojson_path": str(geojson_path)}
            log.info("Written: %s  (%d polygons)", geojson_path, stats["n_polygons"])

        except Exception as exc:
            log.error("Tile %s failed: %s", tile_id, exc, exc_info=True)
            summary[tile_id] = {"error": str(exc)}

    # ── Write combined submission GeoJSON (all tiles, YYMM time_step) ─────────
    combined_geojson = {"type": "FeatureCollection", "features": all_features}
    summary_path = out_dir_path / "submission_summary.geojson"
    with open(summary_path, "w") as f:
        json.dump(combined_geojson, f, indent=2)
    log.info("Combined submission written: %s  (%d total features)", summary_path, len(all_features))

    total_poly = sum(v.get("n_polygons", 0) for v in summary.values())
    total_ha   = sum(v.get("total_area_ha", 0.0) for v in summary.values())
    log.info("=" * 60)
    log.info("DONE — %d tiles  |  %d total polygons  |  %.1f ha total", len(features), total_poly, total_ha)

    return summary


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate makeathon submission GeoJSONs from test tiles.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-dir",  default=DEFAULT_DATA_DIR,  help="Local challenge dataset root")
    p.add_argument("--out-dir",   default=DEFAULT_OUT_DIR,   help="Output directory for GeoJSONs")
    p.add_argument("--split",     default="test", choices=["train", "test"], help="Dataset split")
    p.add_argument("--threshold", default=DEFAULT_THRESHOLD, type=float, help="Change probability threshold")
    p.add_argument("--no-aef",      action="store_true", help="Disable AlphaEarth embedding fusion")
    p.add_argument("--no-temporal", action="store_true", help="Disable multi-year temporal scan (faster)")
    p.add_argument("--baseline-year", default=2020, type=int, help="Baseline satellite year")
    p.add_argument("--current-year",  default=2023, type=int, help="Current satellite year")
    p.add_argument("--min-area-ha", default=DEFAULT_MIN_AREA_HA, type=float,
                   help="Remove predicted polygons smaller than this area (hectares)")
    p.add_argument("--checkpoint", default=None,
                   help="Path to trained model checkpoint (.pt). REQUIRED for good results.")
    p.add_argument("--no-mc-dropout", action="store_true",
                   help="Disable MC Dropout uncertainty estimation (faster, no uncertainty field)")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_submission(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        split=args.split,
        threshold=args.threshold,
        aef_embed_dim=0 if args.no_aef else DEFAULT_AEF_DIM,
        baseline_year=args.baseline_year,
        current_year=args.current_year,
        temporal=not args.no_temporal,
        min_area_ha=args.min_area_ha,
        mc_passes=0 if args.no_mc_dropout else 20,
        checkpoint=args.checkpoint,
    )
