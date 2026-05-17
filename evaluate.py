"""
Quantitative accuracy evaluation against the challenge weak labels.

Runs inference on all 16 train tiles, compares the predicted binary
deforestation mask against the unioned RADD + GLAD-L + GLAD-S2 labels,
and reports pixel-level metrics.

Pixel metrics  (at tile native 10 m resolution):
    IoU       = TP / (TP + FP + FN)          Jaccard index — primary metric
    F1        = 2×TP / (2×TP + FP + FN)      harmonic mean of P and R
    Precision = TP / (TP + FP)
    Recall    = TP / (TP + FN)

NOTE: Always pass --checkpoint to evaluate your trained model.
      Without it, the untrained base Prithvi weights are used (IoU ~0.17).

Usage
-----
    # Evaluate trained model (fast, single-pass)
    python evaluate.py --checkpoint checkpoints/aef_v3.pt --no-temporal

    # With temporal scan (slower, higher IoU)
    python evaluate.py --checkpoint checkpoints/aef_v3.pt

    # Tune threshold without retraining
    python evaluate.py --checkpoint checkpoints/aef_v3.pt --threshold 0.45 --no-temporal

    # Evaluate against a single label source
    python evaluate.py --checkpoint checkpoints/aef_v3.pt --label-source radd --no-temporal

    # Save metrics to JSON
    python evaluate.py --checkpoint checkpoints/aef_v3.pt --no-temporal --out results.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).parent / "src"))

DEFAULT_DATA_DIR  = "./data/makeathon-challenge"
DEFAULT_THRESHOLD = 0.45
DEFAULT_AEF_DIM   = 64


# ── Metrics ───────────────────────────────────────────────────────────────────

def pixel_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """
    Compute pixel-level binary classification metrics.

    Parameters
    ----------
    pred, gt : [H, W] bool/uint8 arrays (1=deforested, 0=background)
    """
    pred = pred.astype(bool).ravel()
    gt   = gt.astype(bool).ravel()

    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    tn = int((~pred & ~gt).sum())

    iou       = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    f1        = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    accuracy  = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else 0.0

    return {
        "iou": round(iou, 4),
        "f1": round(f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "accuracy": round(accuracy, 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "pred_positive_pct": round(100 * pred.mean(), 2),
        "gt_positive_pct":   round(100 * gt.mean(), 2),
    }


def aggregate_metrics(per_tile: list[dict]) -> dict[str, float]:
    """Macro-average metrics across tiles (ignores tiles with errors)."""
    valid = [m for m in per_tile if "iou" in m]
    if not valid:
        return {}
    keys = ["iou", "f1", "precision", "recall", "accuracy"]
    return {k: round(float(np.mean([m[k] for m in valid])), 4) for k in keys}


# ── Label loading ─────────────────────────────────────────────────────────────

def load_ground_truth(
    acq,
    tile_id: str,
    label_sources: tuple[str, ...],
    target_shape: tuple[int, int],
) -> np.ndarray:
    """
    Load and align the weak-label masks to the S2 tile grid.
    Returns binary [H, W] uint8 (union of all requested sources).
    """
    try:
        import rasterio
        from rasterio.warp import reproject, Resampling
        from rasterio.transform import Affine
    except ImportError as exc:
        raise ImportError("rasterio required: pip install rasterio") from exc

    meta = acq.get_tile_rasterio_meta(tile_id)
    target_crs = meta["crs"]
    target_transform = meta["transform"]
    H, W = target_shape

    union = np.zeros((H, W), dtype=np.float32)

    for source in label_sources:
        paths = _find_label_paths(acq._root, tile_id, source)
        for path in paths:
            with rasterio.open(path) as src:
                data = src.read(1).astype(np.float32)
                nodata = src.nodata or 0.0
                data = np.where(data == nodata, 0.0, data)
                data = np.nan_to_num(data, nan=0.0)
                dst = np.zeros((H, W), dtype=np.float32)
                reproject(
                    source=data,
                    destination=dst,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=target_transform if not isinstance(target_transform, Affine)
                                  else target_transform,
                    dst_crs=target_crs,
                    resampling=Resampling.nearest,
                )
                union = np.maximum(union, dst)

    return (union > 0).astype(np.uint8)


def _find_label_paths(root: Path, tile_id: str, source: str) -> list[Path]:
    label_dir = root / "labels" / "train" / source
    if not label_dir.exists():
        return []
    if source == "radd":
        p = label_dir / f"radd_{tile_id}_labels.tif"
        return [p] if p.exists() else []
    if source == "gladl":
        return [label_dir / f"gladl_{tile_id}_alert{yr}.tif"
                for yr in (21, 22, 23, 24)
                if (label_dir / f"gladl_{tile_id}_alert{yr}.tif").exists()]
    if source == "glads2":
        p = label_dir / f"glads2_{tile_id}_alert.tif"
        return [p] if p.exists() else []
    return []


# ── Inference ─────────────────────────────────────────────────────────────────

def run_tile_inference(
    tile_id: str,
    feat: dict,
    acq,
    detector,
    preprocessor,
    device,
    aef_embed_dim: int,
    threshold: float,
    temporal: bool,
    baseline_year: int = 2020,
    current_year: int = 2023,
) -> tuple[np.ndarray, dict]:
    """
    Run inference on one tile and return (binary_pred [H,W], tile_meta).
    """
    import torch
    from submit import _run_inference, TEMPORAL_YEARS
    from submission_utils import estimate_deforestation_year, prediction_to_raster
    from eudr.schemas import GeoJSONPolygon

    geom = feat["geometry"]
    if geom["type"] == "MultiPolygon":
        coords = max(geom["coordinates"], key=lambda r: len(r[0]))
    else:
        coords = geom["coordinates"]
    polygon = GeoJSONPolygon(coordinates=coords)

    raw = acq.fetch_baseline_and_current(
        polygon, baseline_year=baseline_year, current_year=current_year
    )
    tile_meta = raw["tile_rasterio_meta"]
    tile_h, tile_w = tile_meta["height"], tile_meta["width"]

    s2_base   = raw["baseline_2020"]
    aef_base  = raw.get("aef_baseline")

    if temporal:
        import cv2
        change_maps: dict[int, np.ndarray] = {}
        for yr in TEMPORAL_YEARS:
            try:
                r = acq.fetch_baseline_and_current(
                    polygon, baseline_year=baseline_year, current_year=yr
                )
                cm, _ = _run_inference(
                    detector, preprocessor,
                    s2_base, r["current"],
                    r.get("sar_baseline"),
                    r.get("sar_current"),
                    aef_base, r.get("aef_current"), aef_embed_dim, device,
                    mc_passes=0,
                )
                # Normalise every year's map to the canonical tile resolution
                # before stacking — different years can return different array shapes
                if cm.shape != (tile_h, tile_w):
                    cm = cv2.resize(cm, (tile_w, tile_h), interpolation=cv2.INTER_LINEAR)
                change_maps[yr] = cm
            except Exception as exc:
                log.warning("  Year %d failed: %s", yr, exc)
        if not change_maps:
            raise RuntimeError("All temporal years failed")
        year_map = estimate_deforestation_year(change_maps, threshold, tile_h, tile_w)
        pred = (year_map > 0).astype(np.uint8)
    else:
        main_map, _ = _run_inference(
            detector, preprocessor,
            s2_base, raw["current"],
            raw.get("sar_baseline"),
            raw.get("sar_current"),
            aef_base, raw.get("aef_current"), aef_embed_dim, device,
            mc_passes=0,
        )
        import cv2
        if main_map.shape != (tile_h, tile_w):
            main_map = cv2.resize(main_map, (tile_w, tile_h), interpolation=cv2.INTER_LINEAR)
        pred = (main_map >= threshold).astype(np.uint8)

    return pred, tile_meta


# ── Main ──────────────────────────────────────────────────────────────────────

def run_evaluation(
    data_dir: str = DEFAULT_DATA_DIR,
    threshold: float = DEFAULT_THRESHOLD,
    aef_embed_dim: int = DEFAULT_AEF_DIM,
    label_sources: tuple[str, ...] = ("radd", "gladl", "glads2"),
    temporal: bool = True,
    baseline_year: int = 2020,
    current_year: int = 2023,
    out_path: str | None = None,
    checkpoint: str | None = None,
) -> dict:
    import torch
    from eudr.acquisition.local_tiles import LocalTileDataAcquisition
    from eudr.models.change_detector import PrithviChangeDetector
    from eudr.preprocessing.pipeline import GeospatialPreprocessor

    data_dir_path = Path(data_dir)
    label_dir = data_dir_path / "labels" / "train"
    if not label_dir.exists():
        log.error(
            "Labels not found at %s\n"
            "Run: python download_data.py --sensors labels --split train",
            label_dir,
        )
        sys.exit(1)

    # ── Load tile index ────────────────────────────────────────────────────────
    meta_path = data_dir_path / "metadata" / "train_tiles.geojson"
    with open(meta_path) as f:
        features = json.load(f)["features"]
    log.info("Evaluating on %d train tiles", len(features))

    # ── Init models ────────────────────────────────────────────────────────────
    aef_dir = data_dir_path / "aef-embeddings" / "train"
    if not (aef_dir.exists() and any(aef_dir.glob("*.tiff"))):
        log.warning("AEF embeddings not found — disabling fusion")
        aef_embed_dim = 0

    log.info("Loading models (aef_embed_dim=%d) …", aef_embed_dim)
    detector = PrithviChangeDetector(freeze_backbone=True, aef_embed_dim=aef_embed_dim)
    if checkpoint:
        import torch
        state = torch.load(checkpoint, map_location="cpu")
        detector.load_state_dict(state["model_state_dict"], strict=False)
        log.info("Loaded checkpoint: %s", checkpoint)
    else:
        log.warning("No checkpoint specified — evaluating untrained base model")
    detector.eval()
    device      = detector._device
    preprocessor = GeospatialPreprocessor()
    acq          = LocalTileDataAcquisition(data_dir_path, split="train")

    # ── Per-tile evaluation ────────────────────────────────────────────────────
    results: dict[str, dict] = {}

    for feat in features:
        props = feat["properties"]
        tile_id = str(
            props.get("tile_id") or props.get("name") or props.get("id") or "unknown"
        )
        log.info("=" * 55)
        log.info("Tile: %s", tile_id)

        try:
            # Run inference
            pred, tile_meta = run_tile_inference(
                tile_id, feat, acq, detector, preprocessor, device,
                aef_embed_dim, threshold, temporal, baseline_year, current_year,
            )
            H, W = pred.shape

            # Load ground truth (aligned to S2 grid)
            gt = load_ground_truth(acq, tile_id, label_sources, (H, W))

            # Compute metrics
            m = pixel_metrics(pred, gt)
            log.info(
                "  IoU=%.3f  F1=%.3f  P=%.3f  R=%.3f  "
                "pred=%.1f%%  gt=%.1f%%",
                m["iou"], m["f1"], m["precision"], m["recall"],
                m["pred_positive_pct"], m["gt_positive_pct"],
            )
            results[tile_id] = m

        except Exception as exc:
            log.error("  Tile %s failed: %s", tile_id, exc, exc_info=True)
            results[tile_id] = {"error": str(exc)}

    # ── Aggregate ──────────────────────────────────────────────────────────────
    valid = {k: v for k, v in results.items() if "iou" in v}
    agg   = aggregate_metrics(list(valid.values()))

    log.info("=" * 55)
    log.info("AGGREGATE (%d/%d tiles):", len(valid), len(features))
    log.info(
        "  IoU=%.3f  F1=%.3f  Precision=%.3f  Recall=%.3f",
        agg.get("iou", 0), agg.get("f1", 0),
        agg.get("precision", 0), agg.get("recall", 0),
    )

    output = {"per_tile": results, "aggregate": agg, "config": {
        "threshold": threshold,
        "label_sources": list(label_sources),
        "temporal": temporal,
        "aef_embed_dim": aef_embed_dim,
        "baseline_year": baseline_year,
        "current_year": current_year,
    }}

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(output, f, indent=2)
        log.info("Results saved to %s", out_path)

    return output


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate deforestation detection accuracy on train tiles",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-dir",  default=DEFAULT_DATA_DIR)
    p.add_argument("--threshold", default=DEFAULT_THRESHOLD, type=float)
    p.add_argument("--label-source", nargs="+",
                   default=["radd", "gladl", "glads2"],
                   choices=["radd", "gladl", "glads2"],
                   help="Ground-truth sources to union")
    p.add_argument("--checkpoint", default=None, help="Path to trained .pt checkpoint")
    p.add_argument("--no-aef",      action="store_true")
    p.add_argument("--no-temporal", action="store_true")
    p.add_argument("--baseline-year", default=2020, type=int)
    p.add_argument("--current-year",  default=2023, type=int)
    p.add_argument("--out", default=None, help="Save JSON results to this path")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_evaluation(
        data_dir=args.data_dir,
        threshold=args.threshold,
        aef_embed_dim=0 if args.no_aef else DEFAULT_AEF_DIM,
        label_sources=tuple(args.label_source),
        temporal=not args.no_temporal,
        baseline_year=args.baseline_year,
        current_year=args.current_year,
        out_path=args.out,
        checkpoint=args.checkpoint,
    )
