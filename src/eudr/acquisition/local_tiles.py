"""
Local tile data acquisition — reads downloaded S3 challenge data from disk.

Actual S3 data layout (discovered from downloaded files):
  {data_dir}/makeathon-challenge/
  ├── sentinel-2/{split}/{tile_id}__s2_l2a/{tile_id}__s2_l2a_{year}_{month}.tif
  ├── sentinel-1/{split}/{tile_id}__s1_rtc/{tile_id}__s1_rtc_{year}_{month}_{orbit}.tif
  ├── aef-embeddings/{split}/{tile_id}_{year}.tiff   (flat dir, annual, 64 bands)
  ├── labels/{split}/{gladl|glads2|radd}/{tile_id}/*.tif
  └── metadata/train_tiles.geojson  test_tiles.geojson

S2 and S1 data is monthly — we composite across months in the target year to
produce a single annual image (median composite, cloud-robust).

AlphaEarth embeddings (AEF) are annual: one 64-band .tiff per tile per year.
embed_dim = 64 (auto-detected at load time).
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Optional

import numpy as np

from eudr.exceptions import DataAcquisitionError
from eudr.schemas import GeoJSONPolygon

log = logging.getLogger(__name__)

# Prithvi-100M requires exactly these 6 S2 bands (0-based indices in 12-band TIF)
# ESA ordering: B1,B2,B3,B4,B5,B6,B7,B8,B8A,B9,B11,B12
#   B2=1, B3=2, B4=3, B8A=8, B11=10, B12=11
S2_PRITHVI_BAND_IDX: list[int] = [1, 2, 3, 8, 10, 11]

# AlphaEarth embedding dimensionality (64 bands per the challenge TIFs)
AEF_EMBED_DIM: int = 64

_YEAR_RE = re.compile(r"_(\d{4})_")

# AEF dequantization constants (from AlphaEarth workshop notebook)
_AEF_OFFSET: float = 127.0   # uint8 zero-point
_AEF_SCALE: float  = 127.5   # maps (0,255) → (-1, +1) approximately
_AEF_POWER: float  = 2.0     # sign-preserving power sharpens distribution tails

# Tree-cover dimensions from AlphaEarth embedding space
# A16 (index 15) and A23 (index 22) correspond to canopy/tree cover signals
_AEF_TREE_DIMS: tuple[int, ...] = (15, 22)
_AEF_TREE_WEIGHT: float = 2.0   # upweight tree-cover dims relative to others


def dequantize_aef(emb: np.ndarray) -> np.ndarray:
    """
    Dequantize AlphaEarth Foundation embedding from uint8 storage to float32.

    Formula from the AlphaEarth workshop notebook:
      1. Linear shift+scale: value = (raw - OFFSET) / SCALE  → range ≈ (-1, +1)
      2. Sign-preserving power: value = sign(v) * |v|^POWER   → sharpens tails
      3. All-zero pixels (masked/nodata) are replaced with 0.0

    Parameters
    ----------
    emb:
        Raw embedding array [H, W, D] in uint8 or float32 (0–255 range).

    Returns
    -------
    Float32 array [H, W, D] in approximately (-1, +1) range, properly dequantized.
    """
    raw = emb.astype(np.float32)
    # Step 1: linear dequantization
    arr = (raw - _AEF_OFFSET) / _AEF_SCALE          # (-1, +1) approximately
    # Step 2: sign-preserving power (sharpens the distribution)
    arr = np.sign(arr) * np.power(np.abs(arr), _AEF_POWER)
    # Step 3: zero-group masking — pixels where ALL bands were 0 are nodata
    zero_mask = (emb == 0).all(axis=-1, keepdims=True)   # [H, W, 1]
    arr = np.where(zero_mask, 0.0, arr)
    # Step 4: upweight tree-cover embedding dimensions
    for dim in _AEF_TREE_DIMS:
        if dim < arr.shape[-1]:
            arr[..., dim] *= _AEF_TREE_WEIGHT
    return arr

# S2 Blue band index in the full 12-band TIF (ESA ordering: B1,B2,…)
# B2 (Blue, 490 nm) is at raw index 1.
_S2_BLUE_RAW_IDX: int = 1
_CLOUD_DN_THRESHOLD: float = 2500.0  # DN above which a pixel is flagged as cloud


class LocalTileDataAcquisition:
    """
    Reads the osapiens Makeathon 2026 challenge data from local disk.

    Parameters
    ----------
    data_dir:
        Root of the downloaded dataset — the directory that contains
        sentinel-1/, sentinel-2/, aef-embeddings/, metadata/.
        Accepts either the repo root (./data) or the inner
        makeathon-challenge/ subdirectory — both are handled.
    split:
        "train" or "test".
    """

    def __init__(
        self,
        data_dir: str | Path = "./data/makeathon-challenge",
        split: str = "train",
    ) -> None:
        root = Path(data_dir)
        # Accept either ./data  or  ./data/makeathon-challenge
        if (root / "makeathon-challenge").exists():
            root = root / "makeathon-challenge"
        self._root = root
        self._split = split
        self._tile_index: Optional[list[dict]] = None
        self._verify_root()

    # ── Public API ─────────────────────────────────────────────────────────────

    def fetch_baseline_and_current(
        self,
        polygon: GeoJSONPolygon,
        baseline_year: int = 2020,
        current_year: int = 2023,
    ) -> dict:
        """
        Load Sentinel-2, Sentinel-1, and AlphaEarth embeddings for the polygon.

        Returns the same dict structure as SatelliteDataAcquisition, plus:
          "aef_baseline"  – np.ndarray [H, W, 64]
          "aef_current"   – np.ndarray [H, W, 64]
          "data_source"   – "local_tiles"
        """
        tile_id, _ = self._find_tile(polygon)
        log.info("Matched polygon → tile %s", tile_id)
        tile_rasterio_meta = self.get_tile_rasterio_meta(tile_id)

        s2_b = self._load_s2(tile_id, baseline_year)
        s2_c = self._load_s2(tile_id, current_year)

        sar_b: Optional[np.ndarray] = None
        sar_c: Optional[np.ndarray] = None
        try:
            sar_b = self._load_s1(tile_id, baseline_year)
            sar_c = self._load_s1(tile_id, current_year)
        except Exception as exc:
            log.warning("SAR unavailable for tile %s: %s", tile_id, exc)

        aef_b: Optional[np.ndarray] = None
        aef_c: Optional[np.ndarray] = None
        try:
            aef_b = self._load_aef(tile_id, baseline_year)
            aef_c = self._load_aef(tile_id, current_year)
            log.info(
                "AEF loaded: baseline=%s  current=%s",
                aef_b.shape, aef_c.shape,
            )
        except Exception as exc:
            log.warning("AEF unavailable for tile %s: %s", tile_id, exc)

        tree_cover = {
            "mean_canopy_pct": None, "forest_pct": None,
            "mature_forest_pct": None, "is_eudr_forest": None,
            "post_eudr_loss_pct": None,
        }
        wri_driver = {
            "driver_class": 0, "driver_label": "Unknown",
            "confidence": None, "source": "unknown", "is_eudr_driver": None,
        }
        crop_map = {
            "class_2018": None, "label_2018": None,
            "class_2022": None, "label_2022": None,
            "is_eudr_commodity": None,
            "is_pre_existing_agricultural": None,
            "is_continuous_agricultural": None,
            "coverage": None,
        }

        return {
            "baseline_2020": s2_b,
            "current": s2_c,
            "sar_baseline": sar_b,
            "sar_current": sar_c,
            "hansen_mask": None,
            "tree_cover": tree_cover,
            "wri_driver": wri_driver,
            "crop_map": crop_map,
            "aef_baseline": aef_b,
            "aef_current": aef_c,
            "wri_driver_label": wri_driver["driver_label"],
            "data_source": "local_tiles",
            "tile_rasterio_meta": tile_rasterio_meta,
            "metadata": {
                "tile_id":           tile_id,
                "baseline_date":     f"{baseline_year}-12-31",
                "current_date":      f"{current_year}-12-31",
                "resolution_m":      10,
                "bands":             ["Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2"],
                "wri_driver":        wri_driver["driver_label"],
                "wri_driver_class":  wri_driver["driver_class"],
                "wri_driver_source": wri_driver["source"],
                "is_eudr_driver":    wri_driver["is_eudr_driver"],
                "mean_canopy_pct":      None,
                "is_eudr_forest":       None,
                "mature_forest_pct":    None,
                "post_eudr_loss_pct":   None,
                "data_source":       "local_tiles",
                "aef_available":     aef_b is not None,
                "aef_embed_dim":     aef_b.shape[2] if aef_b is not None else 0,
                "tile_crs":          str(tile_rasterio_meta["crs"]),
                "tile_transform":    tuple(tile_rasterio_meta["transform"]),
                "tile_width":        tile_rasterio_meta["width"],
                "tile_height":       tile_rasterio_meta["height"],
                "crop_class_2018": None, "crop_label_2018": None,
                "crop_class_2022": None, "crop_label_2022": None,
                "crop_is_eudr_commodity": None,
                "crop_is_pre_existing_agricultural": None,
                "crop_is_continuous_agricultural": None,
                "crop_coverage": None,
            },
        }

    # ── Tile index ─────────────────────────────────────────────────────────────

    def _verify_root(self) -> None:
        if not self._root.exists():
            raise DataAcquisitionError(
                f"Local data directory not found: {self._root}\n"
                "Run: python download_data.py --local_dir ./data"
            )

    def _load_tile_index(self) -> list[dict]:
        for split in (self._split, "train", "test"):
            meta_path = self._root / "metadata" / f"{split}_tiles.geojson"
            if meta_path.exists():
                with meta_path.open() as f:
                    geo = json.load(f)
                features = geo.get("features", [])
                log.info("Tile index: %d tiles from %s", len(features), meta_path)
                return features
        raise DataAcquisitionError(
            f"No tile metadata in {self._root / 'metadata'}. "
            "Run: python download_data.py --sensors metadata"
        )

    def _find_tile(self, polygon: GeoJSONPolygon) -> tuple[str, dict]:
        try:
            from shapely.geometry import shape
        except ImportError as exc:
            raise DataAcquisitionError(
                "shapely required for tile lookup: pip install shapely"
            ) from exc

        if self._tile_index is None:
            self._tile_index = self._load_tile_index()

        poly_shape = shape({"type": "Polygon", "coordinates": polygon.coordinates})

        for feature in self._tile_index:
            tile_geom = shape(feature["geometry"])
            if tile_geom.intersects(poly_shape):
                props = feature["properties"]
                tile_id = (
                    props.get("tile_id")
                    or props.get("name")
                    or props.get("id")
                    or feature.get("id", "unknown")
                )
                return str(tile_id), props

        raise DataAcquisitionError(
            f"No local tile found for polygon centroid {poly_shape.centroid.wkt}. "
            f"({len(self._tile_index)} tiles indexed — use GEE for out-of-area polygons)"
        )

    def list_tile_ids(self) -> list[str]:
        if self._tile_index is None:
            self._tile_index = self._load_tile_index()
        ids = []
        for f in self._tile_index:
            p = f["properties"]
            tid = p.get("tile_id") or p.get("name") or p.get("id") or f.get("id", "")
            ids.append(str(tid))
        return ids

    def get_tile_rasterio_meta(self, tile_id: str) -> dict:
        """
        Return a rasterio-compatible meta dict for the given tile's S2 data.
        Contains CRS, transform, width, height — used to georeference output rasters.
        """
        tile_dir = self._root / "sentinel-2" / self._split / f"{tile_id}__s2_l2a"
        if not tile_dir.exists():
            tile_dir = self._root / "sentinel-2" / self._split / tile_id
        tifs = sorted(tile_dir.glob("*.tif")) + sorted(tile_dir.glob("*.tiff"))
        if not tifs:
            raise DataAcquisitionError(f"No S2 files found for tile={tile_id}")
        try:
            import rasterio
        except ImportError as exc:
            raise DataAcquisitionError("rasterio required: pip install rasterio") from exc
        with rasterio.open(tifs[0]) as src:
            return {
                "crs": src.crs,
                "transform": src.transform,
                "width": src.width,
                "height": src.height,
                "dtype": "uint8",
                "count": 1,
                "nodata": 0,
                "driver": "GTiff",
            }

    # ── Sentinel-2 ─────────────────────────────────────────────────────────────

    def _load_s2(self, tile_id: str, year: int) -> np.ndarray:
        """
        Composite ALL monthly S2 TIFs for the given year with:
          1. Cloud masking       — blue-band DN > 2500 pixels set to NaN per month
          2. Nearest-year fallback — when requested year has no data

        All months are used so that per-month deforestation timing is preserved
        (needed for the temporal prediction bonus task).

        Returns [H, W, 6] float32 (Prithvi bands), nanmedian composite.
        """
        tile_dir = self._root / "sentinel-2" / self._split / f"{tile_id}__s2_l2a"
        if not tile_dir.exists():
            tile_dir = self._root / "sentinel-2" / self._split / tile_id
        if not tile_dir.exists():
            raise DataAcquisitionError(
                f"S2 tile directory not found for {tile_id} year={year}. "
                f"Searched: {tile_dir}"
            )

        # ── 1. Collect all monthly TIFs for the year ───────────────────────────
        monthly = self._find_monthly_tifs(tile_dir, year)

        # ── 2. Nearest-year fallback ───────────────────────────────────────────
        if not monthly:
            all_years = sorted({
                int(m.group(1))
                for p in sorted(tile_dir.glob("*.tif")) + sorted(tile_dir.glob("*.tiff"))
                if (m := _YEAR_RE.search(p.name))
            })
            if not all_years:
                raise DataAcquisitionError(
                    f"No S2 files at all for tile={tile_id} in {tile_dir}"
                )
            nearest = min(all_years, key=lambda y: abs(y - year))
            log.warning(
                "S2 year=%d not found for tile=%s — falling back to nearest year=%d",
                year, tile_id, nearest,
            )
            monthly = self._find_monthly_tifs(tile_dir, nearest)

        # ── 3. Load + cloud-mask each month ───────────────────────────────────
        frames = []
        n_cloudy_skipped = 0
        for p in monthly:
            raw = self._read_tif(p)  # [H, W, 12] or [H, W, 6]

            # Extract the 6 Prithvi bands
            if raw.shape[2] >= max(S2_PRITHVI_BAND_IDX) + 1:
                arr = raw[:, :, S2_PRITHVI_BAND_IDX].astype(np.float32)
                blue = raw[:, :, _S2_BLUE_RAW_IDX]
            elif raw.shape[2] == 6:
                arr = raw.astype(np.float32)
                blue = arr[:, :, 0]  # B2 is first of our 6 bands
            else:
                pad = np.zeros((*raw.shape[:2], 6 - raw.shape[2]), dtype=np.float32)
                arr = np.concatenate([raw.astype(np.float32), pad], axis=2)
                blue = arr[:, :, 0]

            # Skip months where >80% of pixels are cloud-covered
            cloud_mask = blue > _CLOUD_DN_THRESHOLD
            if float(cloud_mask.mean()) > 0.80:
                n_cloudy_skipped += 1
                log.debug("Skipping %s — >80%% cloudy", p.name)
                continue

            # Mark individual cloudy pixels as NaN (nanmedian ignores them)
            arr[cloud_mask] = np.nan
            frames.append(arr)

        if not frames:
            raise DataAcquisitionError(
                f"All {len(monthly)} monthly S2 images for tile={tile_id} year={year} "
                f"exceeded the 80%% cloud threshold. "
                f"Consider lowering _CLOUD_DN_THRESHOLD."
            )

        # ── 4. Crop to common shape then nanmedian composite ──────────────────
        min_h = min(f.shape[0] for f in frames)
        min_w = min(f.shape[1] for f in frames)
        frames = [f[:min_h, :min_w, :] for f in frames]
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # suppress All-NaN slice warning
            composite = np.nanmedian(np.stack(frames, axis=0), axis=0).astype(np.float32)
        composite = np.nan_to_num(composite, nan=0.0)  # pixels cloudy in all months → 0

        log.info(
            "S2 %d tile=%s: %d/%d months used (%d cloudy skipped) → shape=%s",
            year, tile_id, len(frames), len(monthly), n_cloudy_skipped, composite.shape,
        )
        return composite

    # ── Sentinel-1 ─────────────────────────────────────────────────────────────

    def _load_s1(self, tile_id: str, year: int) -> np.ndarray:
        """
        Composite all monthly S1 RTC TIFs for the given year.

        Layout: sentinel-1/{split}/{tile_id}__s1_rtc/{tile_id}__s1_rtc_{year}_{month}_{orbit}.tif
        Each file has 1 band (VV polarization). We mean-composite across all passes.
        Returns [H, W, 1] float32.
        """
        tile_dir = self._root / "sentinel-1" / self._split / f"{tile_id}__s1_rtc"
        if not tile_dir.exists():
            tile_dir = self._root / "sentinel-1" / self._split / tile_id
        if not tile_dir.exists():
            raise DataAcquisitionError(
                f"S1 tile directory not found for {tile_id}"
            )

        monthly = self._find_monthly_tifs(tile_dir, year)
        if not monthly:
            raise DataAcquisitionError(
                f"No S1 files for tile={tile_id} year={year}"
            )

        frames = [self._read_tif(p)[:, :, 0] for p in monthly]  # [H, W] each
        # Crop to common shape before stacking
        min_h = min(f.shape[0] for f in frames)
        min_w = min(f.shape[1] for f in frames)
        frames = [f[:min_h, :min_w] for f in frames]
        mean_vv = np.mean(np.stack(frames, axis=0), axis=0).astype(np.float32)
        sar = mean_vv[:, :, np.newaxis]   # [H, W, 1]
        log.info("S1 %d tile=%s: %d passes → shape=%s", year, tile_id, len(frames), sar.shape)
        return sar

    # ── AlphaEarth Foundation embeddings ──────────────────────────────────────

    def _load_aef(self, tile_id: str, year: int) -> np.ndarray:
        """
        Load the AlphaEarth annual embedding TIF.

        Layout: aef-embeddings/{split}/{tile_id}_{year}.tiff  (flat directory)
        Returns [H, W, 64] float32.
        """
        aef_dir = self._root / "aef-embeddings" / self._split

        # Exact year match first
        for ext in (".tiff", ".tif"):
            p = aef_dir / f"{tile_id}_{year}{ext}"
            if p.exists():
                arr = self._read_tif(p)
                arr = dequantize_aef(arr)
                log.info("AEF %d tile=%s: shape=%s (dequantized)", year, tile_id, arr.shape)
                return arr

        # Nearest year fallback
        candidates = list(aef_dir.glob(f"{tile_id}_*.tiff")) + list(aef_dir.glob(f"{tile_id}_*.tif"))
        if not candidates:
            raise DataAcquisitionError(
                f"No AEF embedding found for tile={tile_id} in {aef_dir}. "
                "Run: python download_data.py --sensors aef-embeddings"
            )

        def _year(p: Path) -> int:
            m = re.search(r"_(\d{4})\.tiff?$", p.name)
            return int(m.group(1)) if m else 9999

        best = min(candidates, key=lambda p: abs(_year(p) - year))
        log.info("AEF nearest-year fallback: %s (requested %d)", best.name, year)
        arr = self._read_tif(best)
        arr = dequantize_aef(arr)
        log.info("AEF %d tile=%s: shape=%s (dequantized)", year, tile_id, arr.shape)
        return arr

    # ── Weak labels ────────────────────────────────────────────────────────────

    def load_weak_labels(self, tile_id: str, source: str = "radd") -> np.ndarray:
        """
        Load binary deforestation mask [H, W] uint8 for a train tile.

        Actual S3 label layout (flat — no tile subdirectory):
          labels/train/radd/radd_{tile_id}_labels.tif
          labels/train/gladl/gladl_{tile_id}_alert{YY}.tif  (YY = 21-25)
          labels/train/glads2/glads2_{tile_id}_alert.tif

        For GLAD-L the alert masks for years 2021-2024 are unioned.
        source: "radd" | "gladl" | "glads2"
        """
        label_dir = self._root / "labels" / "train" / source
        if not label_dir.exists():
            raise DataAcquisitionError(
                f"Label directory not found: {label_dir}. "
                "Run: python download_data.py --sensors labels"
            )

        if source == "radd":
            candidates = [label_dir / f"radd_{tile_id}_labels.tif"]
        elif source == "gladl":
            # Union post-EUDR years 2021-2024
            candidates = [label_dir / f"gladl_{tile_id}_alert{yr}.tif"
                          for yr in (21, 22, 23, 24)]
        elif source == "glads2":
            candidates = [label_dir / f"glads2_{tile_id}_alert.tif"]
        else:
            candidates = list(label_dir.glob(f"*{tile_id}*.tif"))

        union = None
        for p in candidates:
            if not p.exists():
                continue
            arr = self._read_tif(p)[:, :, 0]
            mask = (arr > 0).astype(np.uint8)
            union = mask if union is None else np.maximum(union, mask)

        if union is None:
            raise DataAcquisitionError(
                f"No {source} label files found for tile={tile_id} in {label_dir}. "
                "Run: python download_data.py --sensors labels"
            )
        return union

    def load_s2_monthly_ndvi(
        self, tile_id: str, year: int
    ) -> dict[int, np.ndarray]:
        """
        Load per-month NDVI arrays for a given year.

        Returns {month: ndvi_array [H, W] float32} for months where a
        non-cloudy TIF exists.  Used for month-level deforestation dating.
        """
        tile_dir = self._root / "sentinel-2" / self._split / f"{tile_id}__s2_l2a"
        if not tile_dir.exists():
            tile_dir = self._root / "sentinel-2" / self._split / tile_id
        if not tile_dir.exists():
            return {}

        result: dict[int, np.ndarray] = {}
        for month in range(1, 13):
            p = tile_dir / f"{tile_id}__s2_l2a_{year}_{month}.tif"
            if not p.exists():
                continue
            raw = self._read_tif(p)
            if raw.shape[2] >= max(S2_PRITHVI_BAND_IDX) + 1:
                arr = raw[:, :, S2_PRITHVI_BAND_IDX].astype(np.float32)
                blue = raw[:, :, _S2_BLUE_RAW_IDX]
            elif raw.shape[2] == 6:
                arr = raw.astype(np.float32)
                blue = arr[:, :, 0]
            else:
                continue
            if float((blue > _CLOUD_DN_THRESHOLD).mean()) > 0.80:
                continue
            red = arr[:, :, 2].astype(np.float32) / 10_000.0
            nir = arr[:, :, 3].astype(np.float32) / 10_000.0
            denom = nir + red
            with np.errstate(invalid="ignore", divide="ignore"):
                ndvi = np.where(denom > 0, (nir - red) / denom, 0.0).astype(np.float32)
            result[month] = ndvi
        return result

    # ── Helpers ────────────────────────────────────────────────────────────────

    @staticmethod
    def _find_monthly_tifs(directory: Path, year: int) -> list[Path]:
        """Return all TIF files in directory matching the given year."""
        results = []
        for p in sorted(directory.glob("*.tif")) + sorted(directory.glob("*.tiff")):
            m = _YEAR_RE.search(p.name)
            if m and int(m.group(1)) == year:
                results.append(p)
        return results

    @staticmethod
    def _read_tif(path: Path) -> np.ndarray:
        """Read GeoTIFF → [H, W, C] float32, NaN/nodata → 0."""
        try:
            import rasterio
        except ImportError as exc:
            raise DataAcquisitionError(
                "rasterio required: pip install rasterio"
            ) from exc

        with rasterio.open(path) as src:
            data = src.read().astype(np.float32)
            nodata = src.nodata
            if nodata is not None:
                data = np.where(data == nodata, 0.0, data)
            data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        return data.transpose(1, 2, 0)  # [H, W, C]
