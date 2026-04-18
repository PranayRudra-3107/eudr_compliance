"""
Visualization tool — renders satellite imagery, spectral change, model
predictions, and (when available) ground-truth labels as PNG panels.

Usage
-----
  # Visualise all test tiles (saves to ./visualizations/)
  python visualize.py

  # Specific tile
  python visualize.py --tile-id 18NWG_6_6 --split test

  # Compare against ground-truth labels (train split only)
  python visualize.py --split train --show-labels

  # Custom output dir or threshold
  python visualize.py --out-dir ./my_viz --threshold 0.35

Output
------
  visualizations/
  ├── {tile_id}_overview.png   4-panel: RGB before | RGB after | NDVI change | prediction
  └── {tile_id}_labels.png     2-panel: prediction | ground truth   (train only)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

DEFAULT_DATA_DIR  = "./data/makeathon-challenge"
DEFAULT_OUT_DIR   = "./visualizations"
DEFAULT_THRESHOLD = 0.35


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Visualize deforestation predictions on satellite tiles.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-dir",   default=DEFAULT_DATA_DIR)
    p.add_argument("--out-dir",    default=DEFAULT_OUT_DIR)
    p.add_argument("--split",      default="test", choices=["train", "test"])
    p.add_argument("--tile-id",    default=None,   help="Process only this tile")
    p.add_argument("--threshold",  default=DEFAULT_THRESHOLD, type=float)
    p.add_argument("--show-labels",action="store_true",
                   help="Overlay ground-truth labels (train split only)")
    p.add_argument("--submission-dir", default="./submission",
                   help="Load pre-computed predictions from this directory")
    return p.parse_args()


def _s2_to_rgb(arr: np.ndarray) -> np.ndarray:
    """
    Convert a [H, W, 6] S2 array (DN) to a gamma-corrected uint8 RGB image.
    Bands are ordered [B2, B3, B4, B8A, B11, B12] — R=B4(idx2), G=B3(idx1), B=B2(idx0).
    """
    r = arr[:, :, 2].astype(np.float32)
    g = arr[:, :, 1].astype(np.float32)
    b = arr[:, :, 0].astype(np.float32)
    rgb = np.stack([r, g, b], axis=2)
    # Stretch to 2nd–98th percentile for natural colour rendering
    lo, hi = np.percentile(rgb[rgb > 0], [2, 98]) if rgb.any() else (0, 1)
    rgb = np.clip((rgb - lo) / max(hi - lo, 1e-6), 0, 1)
    # Gamma correction (0.5) brightens the image
    rgb = np.power(rgb, 0.5)
    return (rgb * 255).astype(np.uint8)


def _ndvi_colormap(ndvi_change: np.ndarray) -> np.ndarray:
    """Map NDVI change [H, W] to a red–white–green uint8 RGB image."""
    normed = np.clip((ndvi_change + 0.5) / 1.0, 0.0, 1.0)  # center at 0
    # Red channel: high when loss (low normed), low when gain
    r = np.clip((1.0 - normed) * 2, 0, 1)
    # Green channel: high when gain
    g = np.clip(normed * 2 - 1.0, 0, 1)
    b = np.zeros_like(r)
    rgb = np.stack([r, g, b], axis=2)
    return (rgb * 255).astype(np.uint8)


def _overlay_prediction(rgb: np.ndarray, pred_binary: np.ndarray,
                         color=(255, 50, 50), alpha=0.5) -> np.ndarray:
    """Overlay a binary prediction mask on an RGB image in the given color."""
    import cv2
    out = rgb.copy().astype(np.float32)
    mask = cv2.resize(pred_binary.astype(np.float32),
                      (rgb.shape[1], rgb.shape[0]),
                      interpolation=cv2.INTER_NEAREST) > 0
    overlay = np.array(color, dtype=np.float32)
    out[mask] = (1 - alpha) * out[mask] + alpha * overlay
    return out.clip(0, 255).astype(np.uint8)


def _label_to_rgb(label: np.ndarray) -> np.ndarray:
    """Convert binary [H, W] label to RGB: deforested=red, background=dark green."""
    h, w = label.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :, 1] = 40   # dark green background
    rgb[label > 0, 0] = 220
    rgb[label > 0, 1] = 50
    rgb[label > 0, 2] = 50
    return rgb


def visualize_tile(
    tile_id: str,
    acquirer,
    preprocessor,
    detector,
    out_dir: Path,
    threshold: float,
    show_labels: bool,
    submission_dir: Path,
) -> None:
    """Render and save visualizations for one tile."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        log.error("matplotlib required: pip install matplotlib")
        return

    import torch
    from eudr.schemas import GeoJSONPolygon

    log.info("Visualising tile: %s", tile_id)
    tile_ids = acquirer.list_tile_ids()
    if tile_id not in tile_ids:
        log.warning("Tile %s not found in split. Available: %s", tile_id, tile_ids[:5])
        return

    # ── Load imagery ──────────────────────────────────────────────────────────
    try:
        tile_meta_path = (
            Path(acquirer._root) / "metadata" / f"{acquirer._split}_tiles.geojson"
        )
        with open(tile_meta_path) as f:
            geo = json.load(f)
        feat = next(
            (ft for ft in geo["features"]
             if str((ft.get("properties") or {}).get("tile_id") or ft.get("id", "")) == tile_id),
            None,
        )
        if feat is None:
            log.warning("Tile %s not in metadata GeoJSON — skipping.", tile_id)
            return
        polygon = GeoJSONPolygon(coordinates=feat["geometry"]["coordinates"])
        raw = acquirer.fetch_baseline_and_current(polygon, baseline_year=2020, current_year=2023)
        s2_base = raw["baseline_2020"]
        s2_curr = raw["current"]
    except Exception as exc:
        log.error("Failed to load imagery for %s: %s", tile_id, exc)
        return

    # ── Compute spectral change ───────────────────────────────────────────────
    processed = preprocessor.prepare(
        s2_base, s2_curr,
        sar_baseline=raw.get("sar_baseline"),
        sar_current=raw.get("sar_current"),
    )

    # ── Model prediction ──────────────────────────────────────────────────────
    pred_map: np.ndarray | None = None

    # 1. Try loading pre-computed submission GeoJSON
    pred_geojson = submission_dir / f"pred_{tile_id}.geojson"
    if pred_geojson.exists():
        try:
            import geopandas as gpd
            import rasterio
            import rasterio.features
            from rasterio.transform import Affine
            gdf = gpd.read_file(pred_geojson)
            meta = acquirer.get_tile_rasterio_meta(tile_id)
            h, w = meta["height"], meta["width"]
            transform = meta["transform"]
            if not isinstance(transform, Affine):
                transform = Affine(*transform[:6])
            binary = np.zeros((h, w), dtype=np.uint8)
            if not gdf.empty:
                gdf_utm = gdf.to_crs(meta["crs"])
                shapes = [(geom, 1) for geom in gdf_utm.geometry if geom is not None]
                if shapes:
                    binary = rasterio.features.rasterize(
                        shapes, out_shape=(h, w), transform=transform,
                        dtype=np.uint8, fill=0,
                    )
            pred_map = binary.astype(np.float32)
            log.info("  Loaded pre-computed prediction from %s", pred_geojson.name)
        except Exception as exc:
            log.warning("  Failed to load submission GeoJSON: %s", exc)

    # 2. Run inference if no pre-computed prediction
    if pred_map is None:
        try:
            aef_embed_dim = 64
            aef_base = raw.get("aef_baseline")
            aef_curr = raw.get("aef_current")
            aef_t1 = aef_t2 = None
            if aef_base is not None and aef_curr is not None:
                device = detector._device
                aef_t1 = torch.from_numpy(aef_base.astype(np.float32)).permute(2, 0, 1).unsqueeze(0).to(device)
                aef_t2 = torch.from_numpy(aef_curr.astype(np.float32)).permute(2, 0, 1).unsqueeze(0).to(device)
            with torch.no_grad():
                output = detector(
                    processed.t1_tensor,
                    processed.t2_tensor,
                    ndvi_change=processed.spectral_change,
                    aef_t1=aef_t1,
                    aef_t2=aef_t2,
                )
            pred_map = output.change_map.squeeze().cpu().numpy()
        except Exception as exc:
            log.warning("  Inference failed: %s", exc)

    # ── Build RGB images ──────────────────────────────────────────────────────
    rgb_base = _s2_to_rgb(s2_base)
    rgb_curr = _s2_to_rgb(s2_curr)
    ndvi_rgb  = _ndvi_colormap(processed.ndvi_change)

    import cv2

    # ── 4-panel overview ──────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(f"Tile: {tile_id}", fontsize=13, fontweight="bold")

    axes[0].imshow(rgb_base)
    axes[0].set_title("2020 Baseline (RGB)")
    axes[0].axis("off")

    axes[1].imshow(rgb_curr)
    axes[1].set_title("2023 Current (RGB)")
    axes[1].axis("off")

    axes[2].imshow(ndvi_rgb)
    axes[2].set_title("NDVI Change\n(red=loss, green=gain)")
    axes[2].axis("off")

    if pred_map is not None:
        pred_binary = (pred_map >= threshold).astype(np.uint8)
        pred_overlay = _overlay_prediction(rgb_curr, pred_binary)
        axes[3].imshow(pred_overlay)
        pct = float(pred_binary.mean()) * 100
        axes[3].set_title(f"Prediction (thr={threshold})\n{pct:.1f}% flagged")
    else:
        axes[3].text(0.5, 0.5, "No prediction\navailable",
                     ha="center", va="center", transform=axes[3].transAxes)
        axes[3].set_title("Prediction")
    axes[3].axis("off")

    fig.tight_layout()
    overview_path = out_dir / f"{tile_id}_overview.png"
    fig.savefig(overview_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    log.info("  Saved: %s", overview_path)

    # ── Label comparison (train only) ─────────────────────────────────────────
    if show_labels:
        try:
            label = acquirer.load_weak_labels(tile_id, source="radd")
            label_rgb = _label_to_rgb(label)

            fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))
            fig2.suptitle(f"Tile: {tile_id} — Prediction vs. Ground Truth", fontsize=13)

            if pred_map is not None:
                pred_binary = (cv2.resize(pred_map, (label.shape[1], label.shape[0]),
                                          interpolation=cv2.INTER_LINEAR) >= threshold).astype(np.uint8)
                pred_rgb = _label_to_rgb(pred_binary)
                axes2[0].imshow(pred_rgb)
                # Quick IoU
                intersection = int((pred_binary & label).sum())
                union = int((pred_binary | label).sum())
                iou = intersection / union if union > 0 else 0.0
                axes2[0].set_title(f"Prediction  (IoU={iou:.3f})")
            else:
                axes2[0].text(0.5, 0.5, "No prediction", ha="center", va="center",
                              transform=axes2[0].transAxes)
                axes2[0].set_title("Prediction")
            axes2[0].axis("off")

            axes2[1].imshow(label_rgb)
            axes2[1].set_title(f"RADD Ground Truth  ({float(label.mean())*100:.1f}% deforested)")
            axes2[1].axis("off")

            red_patch = mpatches.Patch(color=(220/255, 50/255, 50/255), label="Deforested")
            green_patch = mpatches.Patch(color=(0, 40/255, 0), label="Non-deforested")
            fig2.legend(handles=[red_patch, green_patch], loc="lower center",
                        ncol=2, fontsize=10)

            fig2.tight_layout()
            labels_path = out_dir / f"{tile_id}_labels.png"
            fig2.savefig(labels_path, dpi=120, bbox_inches="tight")
            plt.close(fig2)
            log.info("  Saved: %s", labels_path)
        except Exception as exc:
            log.warning("  Label comparison failed for %s: %s", tile_id, exc)


def main() -> None:
    args = _parse_args()

    sys.path.insert(0, str(Path(__file__).parent / "src"))
    try:
        from eudr.acquisition.local_tiles import LocalTileDataAcquisition
        from eudr.models.change_detector import PrithviChangeDetector
        from eudr.preprocessing.pipeline import GeospatialPreprocessor
    except ImportError as exc:
        log.error("Import failed: %s", exc)
        sys.exit(1)

    data_dir   = Path(args.data_dir)
    out_dir    = Path(args.out_dir)
    sub_dir    = Path(args.submission_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    acquirer    = LocalTileDataAcquisition(data_dir, split=args.split)
    preprocessor = GeospatialPreprocessor()

    log.info("Loading model …")
    aef_embed_dim = 64
    detector = PrithviChangeDetector(freeze_backbone=True, aef_embed_dim=aef_embed_dim)
    detector.eval()

    tile_ids = [args.tile_id] if args.tile_id else acquirer.list_tile_ids()
    log.info("Visualising %d tile(s) → %s", len(tile_ids), out_dir)

    for tile_id in tile_ids:
        try:
            visualize_tile(
                tile_id=tile_id,
                acquirer=acquirer,
                preprocessor=preprocessor,
                detector=detector,
                out_dir=out_dir,
                threshold=args.threshold,
                show_labels=args.show_labels and args.split == "train",
                submission_dir=sub_dir,
            )
        except Exception as exc:
            log.error("Tile %s failed: %s", tile_id, exc)

    log.info("Done. PNGs saved to: %s", out_dir)


if __name__ == "__main__":
    main()
