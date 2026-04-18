"""
Submission utilities for the osapiens Makeathon 2026 challenge.

Public functions:

  prediction_to_raster(change_map, rasterio_meta, output_path, threshold)
      Converts a numpy change-probability map → binary GeoTIFF in the tile's
      native UTM CRS.

  estimate_deforestation_year(change_maps_by_year, threshold, tile_h, tile_w)
      Given per-year change probability maps (2021-2024), returns a [H,W]
      int16 raster where each pixel holds the FIRST year it crossed the
      deforestation threshold (0 = never).  Used for the bonus time_step field.

  raster_to_geojson(raster_path, output_path, min_area_ha, time_step, year_map,
                    month_map, prob_map)
      Vectorises a binary deforestation GeoTIFF → EPSG:4326 GeoJSON.
      When month_map is provided, sets time_step = "YYYY-MM" per polygon.
      When year_map is provided, sets time_step = year (fallback).
      When prob_map is provided, adds a confidence score per polygon.

Submission format
-----------------
Each file must be saved as:  submission/pred_{tile_id}.geojson

GeoJSON schema:
  {
    "type": "FeatureCollection",
    "features": [
      {
        "type": "Feature",
        "geometry": { ...polygon in EPSG:4326... },
        "properties": { "time_step": "2022" }   # year of first detected deforestation
      },
      ...
    ]
  }
"""
from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from typing import Optional, Union

import numpy as np

log = logging.getLogger(__name__)

# Default probability threshold above which a pixel is flagged as deforestation.
DEFAULT_THRESHOLD: float = 0.35

# Minimum polygon area retained in the submission (hectares).
DEFAULT_MIN_AREA_HA: float = 0.5


def prediction_to_raster(
    change_map: np.ndarray,
    rasterio_meta: dict,
    output_path: Union[str, Path],
    threshold: float = DEFAULT_THRESHOLD,
    min_area_ha: float = DEFAULT_MIN_AREA_HA,
) -> Path:
    """
    Write a binary deforestation raster from a change-probability map.

    Parameters
    ----------
    change_map:
        [H, W] float32 probability array (values in [0, 1]) produced by the
        change-detection model.  Any shape is accepted — the array is resized
        to match ``rasterio_meta`` dimensions before writing.
    rasterio_meta:
        Dict with keys: crs, transform, width, height (from
        ``LocalTileDataAcquisition.get_tile_rasterio_meta()`` or a rasterio
        dataset's ``.meta``).
    output_path:
        Destination path for the output GeoTIFF.
    threshold:
        Pixels with probability >= threshold are marked as 1 (deforestation).

    Returns
    -------
    Path to the written GeoTIFF.
    """
    try:
        import cv2
        import rasterio
        from rasterio.transform import Affine
    except ImportError as exc:
        raise ImportError("rasterio and opencv-python are required.") from exc

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tile_h: int = rasterio_meta["height"]
    tile_w: int = rasterio_meta["width"]

    # Squeeze to [H, W] if needed
    arr = np.squeeze(change_map)
    if arr.ndim != 2:
        raise ValueError(f"change_map must be 2D after squeeze, got shape {arr.shape}")

    # Resize to tile dimensions
    if arr.shape != (tile_h, tile_w):
        arr = cv2.resize(arr, (tile_w, tile_h), interpolation=cv2.INTER_LINEAR)

    binary = (arr >= threshold).astype(np.uint8)

    # Connected-component area filter — removes pixel blobs smaller than min_area_ha
    # before vectorisation, complementing the vector-level filter in raster_to_geojson.
    if min_area_ha > 0 and binary.any():
        import cv2 as _cv2
        transform_affine = rasterio_meta["transform"]
        from rasterio.transform import Affine as _Affine
        if not isinstance(transform_affine, _Affine):
            transform_affine = _Affine(*transform_affine[:6])
        pixel_size_m = abs(transform_affine.a)          # S2 native = 10 m
        min_pixels = max(1, int(min_area_ha * 10_000 / (pixel_size_m ** 2)))
        n_labels, cc_labels, stats, _ = _cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
        n_removed = 0
        for lbl in range(1, n_labels):
            if stats[lbl, _cv2.CC_STAT_AREA] < min_pixels:
                binary[cc_labels == lbl] = 0
                n_removed += 1
        if n_removed:
            log.info(
                "CC filter: removed %d component(s) < %.2f ha (%d pixels @ %.0f m)",
                n_removed, min_area_ha, min_pixels, pixel_size_m,
            )

    # Reconstruct Affine transform (stored as a 6-tuple in our meta)
    transform = rasterio_meta["transform"]
    if not isinstance(transform, Affine):
        transform = Affine(*transform[:6])

    profile = {
        "driver":    "GTiff",
        "dtype":     "uint8",
        "count":     1,
        "height":    tile_h,
        "width":     tile_w,
        "crs":       rasterio_meta["crs"],
        "transform": transform,
        "nodata":    0,
        "compress":  "lzw",
    }

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(binary, 1)

    defor_ha = float(binary.sum()) * (10 * 10) / 10_000  # 10 m pixels
    log.info(
        "Binary raster written: %s  (threshold=%.2f  deforestation=%.1f ha)",
        output_path, threshold, defor_ha,
    )
    return output_path


def estimate_deforestation_year(
    change_maps_by_year: dict[int, np.ndarray],
    threshold: float = DEFAULT_THRESHOLD,
    tile_h: Optional[int] = None,
    tile_w: Optional[int] = None,
) -> np.ndarray:
    """
    Find the FIRST year each pixel crossed the deforestation threshold.

    Parameters
    ----------
    change_maps_by_year:
        Dict mapping year (e.g. 2021) → float32 [H, W] probability array.
        Arrays need not be at tile resolution — they are resized to
        (tile_h, tile_w) when those are provided.
    threshold:
        Same probability cutoff used for binary classification.
    tile_h, tile_w:
        Target raster dimensions (tile native resolution).  When omitted,
        the arrays are used as-is (all must share the same shape).

    Returns
    -------
    int16 [tile_h, tile_w] array — year (e.g. 2022) or 0 for no deforestation.
    """
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("opencv-python required: pip install opencv-python") from exc

    if not change_maps_by_year:
        raise ValueError("change_maps_by_year must not be empty")

    # Determine output shape
    first = next(iter(change_maps_by_year.values()))
    out_h = tile_h or first.shape[0]
    out_w = tile_w or first.shape[1]

    year_map = np.zeros((out_h, out_w), dtype=np.int16)

    for year in sorted(change_maps_by_year.keys()):
        arr = change_maps_by_year[year].astype(np.float32)
        if arr.shape != (out_h, out_w):
            arr = cv2.resize(arr, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        # Mark pixels crossing threshold that have NOT been flagged in an earlier year
        newly_detected = (arr >= threshold) & (year_map == 0)
        year_map[newly_detected] = year

    n_detected = int((year_map > 0).sum())
    log.info(
        "Temporal estimate: %d pixels flagged  breakdown=%s",
        n_detected,
        {y: int((year_map == y).sum()) for y in sorted(change_maps_by_year.keys())},
    )
    return year_map


def estimate_deforestation_month(
    acquirer,
    tile_id: str,
    year_map: np.ndarray,
    baseline_ndvi: np.ndarray,
    ndvi_drop_threshold: float = 0.10,
) -> np.ndarray:
    """
    Refine year-level deforestation detection to month level.

    For each pixel where a deforestation year is known, loads the 12 monthly
    S2 NDVI arrays for that year and finds the first month where NDVI drops
    more than ``ndvi_drop_threshold`` below the baseline.

    Parameters
    ----------
    acquirer:
        LocalTileDataAcquisition instance with ``load_s2_monthly_ndvi()``.
    tile_id:
        Tile identifier string.
    year_map:
        int16 [H, W] — year of first detected deforestation (0 = none).
        As returned by ``estimate_deforestation_year()``.
    baseline_ndvi:
        float32 [H, W] — NDVI of the pre-EUDR baseline (e.g. 2020 composite).
    ndvi_drop_threshold:
        A pixel is considered deforested in a given month when
        NDVI falls this much below baseline.

    Returns
    -------
    int32 [H, W] array where each pixel holds YYYYMM (e.g. 202207) for the
    first deforestation month, or 0 for no detection.
    """
    H, W = year_map.shape
    month_map = np.zeros((H, W), dtype=np.int32)

    unique_years = [int(y) for y in np.unique(year_map) if y > 0]
    for year in unique_years:
        pixel_mask = year_map == year
        if not pixel_mask.any():
            continue

        monthly_ndvi = acquirer.load_s2_monthly_ndvi(tile_id, year)
        if not monthly_ndvi:
            month_map[pixel_mask & (month_map == 0)] = year * 100 + 6  # mid-year fallback
            continue

        for month in sorted(monthly_ndvi.keys()):
            ndvi_m = monthly_ndvi[month]
            if ndvi_m.shape != (H, W):
                import cv2 as _cv2
                ndvi_m = _cv2.resize(ndvi_m, (W, H), interpolation=_cv2.INTER_LINEAR)
            drop = baseline_ndvi - ndvi_m
            newly_detected = pixel_mask & (drop >= ndvi_drop_threshold) & (month_map == 0)
            month_map[newly_detected] = year * 100 + month

        # Pixels in this year with no month found → mid-year fallback
        still_unset = pixel_mask & (month_map == 0)
        month_map[still_unset] = year * 100 + 6

    n_dated = int((month_map > 0).sum())
    log.info("Month-level dating: %d pixels dated to YYYYMM", n_dated)
    return month_map


def _modal_year_per_polygon(
    gdf: "gpd.GeoDataFrame",  # type: ignore[name-defined]
    year_map: np.ndarray,
    src_transform,
    src_crs,
) -> list:
    """
    For each polygon in gdf (in src_crs), compute the modal deforestation year
    from year_map via rasterio.features.rasterize.  Returns a list of strings
    like "2022" or None when no year pixels fall inside the polygon.
    """
    try:
        import rasterio.features
        from rasterio.transform import Affine
    except ImportError:
        return [None] * len(gdf)

    H, W = year_map.shape
    transform = src_transform if isinstance(src_transform, Affine) else Affine(*src_transform[:6])
    results = []

    for geom in gdf.geometry:
        try:
            mask = rasterio.features.rasterize(
                [(geom, 1)],
                out_shape=(H, W),
                transform=transform,
                dtype=np.uint8,
                fill=0,
            )
            years_inside = year_map[mask > 0]
            positive = years_inside[years_inside > 0]
            if len(positive) == 0:
                results.append(None)
                continue
            vals, counts = np.unique(positive, return_counts=True)
            modal_year = int(vals[counts.argmax()])
            results.append(str(modal_year))
        except Exception:
            results.append(None)

    return results


def _mean_prob_per_polygon(
    gdf: "gpd.GeoDataFrame",  # type: ignore[name-defined]
    prob_map: np.ndarray,
    src_transform,
    src_crs,
) -> list:
    """Compute mean model probability inside each polygon. Returns list of floats."""
    try:
        import rasterio.features
        from rasterio.transform import Affine
    except ImportError:
        return [None] * len(gdf)

    H, W = prob_map.shape
    transform = src_transform if isinstance(src_transform, Affine) else Affine(*src_transform[:6])
    results = []
    for geom in gdf.geometry:
        try:
            mask = rasterio.features.rasterize(
                [(geom, 1)], out_shape=(H, W), transform=transform,
                dtype=np.uint8, fill=0,
            )
            vals = prob_map[mask > 0]
            results.append(round(float(vals.mean()), 4) if len(vals) > 0 else None)
        except Exception:
            results.append(None)
    return results


def _mean_uncertainty_per_polygon(
    gdf: "gpd.GeoDataFrame",  # type: ignore[name-defined]
    uncertainty_map: np.ndarray,
    src_transform,
    src_crs,
) -> list:
    """Compute mean MC Dropout std (epistemic uncertainty) inside each polygon."""
    try:
        import rasterio.features
        from rasterio.transform import Affine
    except ImportError:
        return [None] * len(gdf)

    H, W = uncertainty_map.shape
    transform = src_transform if isinstance(src_transform, Affine) else Affine(*src_transform[:6])
    results = []
    for geom in gdf.geometry:
        try:
            mask = rasterio.features.rasterize(
                [(geom, 1)], out_shape=(H, W), transform=transform,
                dtype=np.uint8, fill=0,
            )
            vals = uncertainty_map[mask > 0]
            results.append(round(float(vals.mean()), 4) if len(vals) > 0 else None)
        except Exception:
            results.append(None)
    return results


def _modal_month_per_polygon(
    gdf: "gpd.GeoDataFrame",  # type: ignore[name-defined]
    month_map: np.ndarray,
    src_transform,
    src_crs,
) -> list:
    """
    Return modal YYYYMM value per polygon as "YYYY-MM" string.
    month_map is int32 [H,W] with values like 202207 (0 = no detection).
    """
    try:
        import rasterio.features
        from rasterio.transform import Affine
    except ImportError:
        return [None] * len(gdf)

    H, W = month_map.shape
    transform = src_transform if isinstance(src_transform, Affine) else Affine(*src_transform[:6])
    results = []
    for geom in gdf.geometry:
        try:
            mask = rasterio.features.rasterize(
                [(geom, 1)], out_shape=(H, W), transform=transform,
                dtype=np.uint8, fill=0,
            )
            vals = month_map[mask > 0]
            positive = vals[vals > 0]
            if len(positive) == 0:
                results.append(None)
                continue
            unique_vals, counts = np.unique(positive, return_counts=True)
            modal_yyyymm = int(unique_vals[counts.argmax()])
            year = modal_yyyymm // 100
            month = modal_yyyymm % 100
            results.append(f"{year}-{month:02d}")
        except Exception:
            results.append(None)
    return results


def raster_to_geojson(
    raster_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    min_area_ha: float = DEFAULT_MIN_AREA_HA,
    time_step: Optional[str] = None,
    year_map: Optional[np.ndarray] = None,
    month_map: Optional[np.ndarray] = None,
    prob_map: Optional[np.ndarray] = None,
    uncertainty_map: Optional[np.ndarray] = None,
) -> dict:
    """
    Convert a binary deforestation raster to a GeoJSON FeatureCollection.

    Parameters
    ----------
    raster_path:
        Path to a single-band GeoTIFF where 1 = deforestation, 0 = background.
    output_path:
        If given, the GeoJSON is written to this path as well.
    min_area_ha:
        Polygons smaller than this (in hectares) are removed.  Default 0.5 ha
        matches the challenge leaderboard filter.
    time_step:
        Scalar fallback for the ``time_step`` property when ``year_map`` is
        not provided (e.g. "2023").  If both are None, time_step is null.
    year_map:
        Optional int16 [H, W] array at the same resolution as ``raster_path``,
        where each pixel holds the first year of detected deforestation (0 = none).
        When provided, each output polygon gets its own ``time_step`` equal to
        the modal year of pixels inside it (bonus temporal prediction task).

    Returns
    -------
    GeoJSON FeatureCollection dict (EPSG:4326).
    """
    try:
        import rasterio
        import rasterio.features
        from rasterio.warp import calculate_default_transform, reproject, Resampling
        import geopandas as gpd
        from shapely.geometry import shape
    except ImportError as exc:
        raise ImportError(
            "rasterio, geopandas, and shapely are required for raster_to_geojson."
        ) from exc

    raster_path = Path(raster_path)

    with rasterio.open(raster_path) as src:
        data = src.read(1)
        src_crs = src.crs
        src_transform = src.transform

    # Ensure binary: anything > 0 is deforestation
    binary = (data > 0).astype(np.uint8)
    H, W = binary.shape

    if binary.sum() == 0:
        log.warning("No deforestation pixels in %s — returning empty FeatureCollection.", raster_path)
        result: dict = {"type": "FeatureCollection", "features": []}
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(result, f)
        return result

    # Vectorise foreground pixels → polygon shapes in the raster's native CRS
    shapes_gen = rasterio.features.shapes(binary, mask=binary, transform=src_transform)
    geometries = []
    for geom_dict, val in shapes_gen:
        if val == 1:
            geometries.append(shape(geom_dict))

    if not geometries:
        result = {"type": "FeatureCollection", "features": []}
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(result, f)
        return result

    # Build GeoDataFrame in the raster's native CRS
    gdf = gpd.GeoDataFrame(geometry=geometries, crs=src_crs)

    # Filter by area in metric space (UTM)
    if min_area_ha > 0:
        try:
            utm_crs = gdf.estimate_utm_crs()
        except Exception:
            utm_crs = src_crs  # fallback: use native CRS
        gdf_utm = gdf.to_crs(utm_crs)
        gdf_utm["area_ha"] = gdf_utm.geometry.area / 10_000
        gdf = gdf.loc[gdf_utm["area_ha"] >= min_area_ha].copy()
        n_removed = len(gdf_utm) - len(gdf)
        if n_removed:
            log.info("Removed %d polygons < %.2f ha", n_removed, min_area_ha)

    if gdf.empty:
        log.warning("All polygons filtered out (< %.2f ha).", min_area_ha)
        result = {"type": "FeatureCollection", "features": []}
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(result, f)
        return result

    # Per-polygon temporal prediction — month beats year when available (bonus task)
    if month_map is not None:
        gdf["time_step"] = _modal_month_per_polygon(gdf, month_map, src_transform, src_crs)
    elif year_map is not None:
        gdf["time_step"] = _modal_year_per_polygon(gdf, year_map, src_transform, src_crs)
    else:
        gdf["time_step"] = time_step

    # Per-polygon confidence score (mean model probability inside polygon)
    if prob_map is not None:
        prob_resized = prob_map
        if prob_resized.shape != (H, W):
            import cv2 as _cv2
            prob_resized = _cv2.resize(prob_map.astype(np.float32), (W, H),
                                       interpolation=_cv2.INTER_LINEAR)
        gdf["confidence"] = _mean_prob_per_polygon(gdf, prob_resized, src_transform, src_crs)

    # Per-polygon epistemic uncertainty (MC Dropout std — high = model uncertain)
    if uncertainty_map is not None:
        unc_resized = uncertainty_map
        if unc_resized.shape != (H, W):
            import cv2 as _cv2
            unc_resized = _cv2.resize(uncertainty_map.astype(np.float32), (W, H),
                                      interpolation=_cv2.INTER_LINEAR)
        gdf["uncertainty"] = _mean_uncertainty_per_polygon(
            gdf, unc_resized, src_transform, src_crs
        )

    # Reproject to EPSG:4326 for submission
    gdf = gdf.to_crs("EPSG:4326")

    total_ha = gdf.to_crs(gdf.estimate_utm_crs()).geometry.area.sum() / 10_000
    log.info(
        "Vectorised: %d polygons  total=%.1f ha  min_filter=%.2f ha",
        len(gdf), total_ha, min_area_ha,
    )

    result = json.loads(gdf.to_json())

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(result, f, indent=2)
        log.info("GeoJSON written: %s", output_path)

    return result


def submission_stats(geojson: dict) -> dict:
    """
    Print and return statistics for a submission GeoJSON.

    Parameters
    ----------
    geojson:
        A GeoJSON FeatureCollection as returned by ``raster_to_geojson()``.

    Returns
    -------
    Dict with keys: n_polygons, total_area_ha, min_ha, max_ha, mean_ha.
    """
    try:
        import geopandas as gpd
    except ImportError as exc:
        raise ImportError("geopandas is required for submission_stats.") from exc

    features = geojson.get("features", [])
    if not features:
        stats = {"n_polygons": 0, "total_area_ha": 0.0, "min_ha": 0.0, "max_ha": 0.0, "mean_ha": 0.0}
        print(f"Number of polygons: 0 | Total area: 0.00 ha")
        return stats

    gdf = gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")
    gdf_utm = gdf.to_crs(gdf.estimate_utm_crs())
    areas = gdf_utm.geometry.area / 10_000

    stats = {
        "n_polygons":    len(gdf),
        "total_area_ha": float(areas.sum()),
        "min_ha":        float(areas.min()),
        "max_ha":        float(areas.max()),
        "mean_ha":       float(areas.mean()),
    }
    print(
        f"Number of polygons: {stats['n_polygons']}\n"
        f"Total area:         {stats['total_area_ha']:.2f} ha\n"
        f"Min polygon size:   {stats['min_ha']:.4f} ha\n"
        f"Max polygon size:   {stats['max_ha']:.4f} ha\n"
        f"Avg polygon size:   {stats['mean_ha']:.4f} ha"
    )
    return stats
