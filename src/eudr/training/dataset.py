"""
LocalTileDataset — PyTorch Dataset for supervised fine-tuning on the
osapiens Makeathon 2026 challenge data.

Each item is a (baseline_tensor, current_tensor, label_tensor) triple at
224×224 resolution, extracted from one of the 16 training tiles.

Label construction
------------------
  RADD   : radd_{tile_id}_labels.tif          confirmed deforestation
  GLAD-L : gladl_{tile_id}_alert{YY}.tif      Landsat-scale alerts 2021-2024
  GLAD-S2: glads2_{tile_id}_alert.tif         S2-scale alerts (8 tiles only)

By default all available sources are unioned: a pixel is labelled 1 if
ANY source flags it as deforested post-2020.

Spatial alignment
-----------------
Labels are in EPSG:4326; S2 tiles are in UTM.  We reproject each label
raster onto the S2 tile's native pixel grid with rasterio.warp before
extracting patches.

Patch extraction
----------------
From each ~1000×1000 tile we extract ``patches_per_tile`` 224×224 crops
positioned on a uniform grid (with optional random offset jitter and
horizontal/vertical flipping).  16 tiles × 16 patches = 256 samples.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from eudr.acquisition.local_tiles import LocalTileDataAcquisition
from eudr.exceptions import DataAcquisitionError
from eudr.preprocessing.pipeline import GeospatialPreprocessor

log = logging.getLogger(__name__)

_PATCH_SIZE = 224

# GLAD-L years to union for post-EUDR label (2021-2024; 2025 incomplete)
_GLADL_YEARS = [21, 22, 23, 24]


class LocalTileDataset(Dataset):
    """
    Supervised dataset built entirely from the locally downloaded challenge data.

    Parameters
    ----------
    data_dir:
        Root directory of the downloaded dataset (contains sentinel-2/, labels/, …).
    label_sources:
        Which alert sources to union into the binary label.
        Any combination of "radd", "gladl", "glads2".
    baseline_year:
        S2 composite year for the pre-EUDR baseline image.
    current_year:
        S2 composite year for the post-EUDR current image.
    patch_size:
        Spatial size of each extracted patch (pixels in native S2 resolution
        before resizing to 224).  Larger values give more context; smaller
        values give more patches per tile.
    patches_per_tile:
        How many random crops to draw from each tile per epoch.
    augment:
        If True, randomly flip each patch horizontally / vertically.
    aef_embed_dim:
        AEF embedding dimension to load (0 = disable AEF loading).
    seed:
        RNG seed for reproducible crop positions.
    """

    def __init__(
        self,
        data_dir: str | Path = "./data/makeathon-challenge",
        label_sources: tuple[str, ...] = ("radd", "gladl", "glads2"),
        baseline_year: int = 2020,
        current_year: int = 2023,
        patch_size: int = 256,
        patches_per_tile: int = 16,
        augment: bool = True,
        aef_embed_dim: int = 64,
        seed: int = 42,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.acq = LocalTileDataAcquisition(data_dir, split="train")
        self.label_sources = label_sources
        self.baseline_year = baseline_year
        self.current_year = current_year
        self.patch_size = patch_size
        self.patches_per_tile = patches_per_tile
        self.augment = augment
        self.aef_embed_dim = aef_embed_dim
        self.preprocessor = GeospatialPreprocessor(target_size=_PATCH_SIZE)

        # Cache dir: default to data_dir/.tile_cache/
        self._cache_dir = Path(cache_dir or Path(data_dir) / ".tile_cache")
        self._cache_dir.mkdir(parents=True, exist_ok=True)

        self._rng = np.random.default_rng(seed)
        self._tile_ids = self.acq.list_tile_ids()

        log.info("Loading %d train tiles (cache: %s) …", len(self._tile_ids), self._cache_dir)
        self._tiles = self._preload_tiles()
        self._items = self._build_index()
        log.info(
            "Dataset ready: %d tiles × %d patches = %d total samples",
            len(self._tile_ids), patches_per_tile, len(self._items),
        )

    # ── Dataset protocol ──────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> tuple:
        tile_id, y, x, flip_h, flip_v = self._items[idx]
        s2_b, s2_c, label, aef_b, aef_c = self._tiles[tile_id]

        p = self.patch_size
        s2_b_crop = s2_b[y : y + p, x : x + p].copy()
        s2_c_crop = s2_c[y : y + p, x : x + p].copy()
        label_crop = label[y : y + p, x : x + p].copy()

        if flip_h:
            s2_b_crop = s2_b_crop[:, ::-1]
            s2_c_crop = s2_c_crop[:, ::-1]
            label_crop = label_crop[:, ::-1]
        if flip_v:
            s2_b_crop = s2_b_crop[::-1]
            s2_c_crop = s2_c_crop[::-1]
            label_crop = label_crop[::-1]

        # Ensure contiguous arrays after flips
        s2_b_crop = np.ascontiguousarray(s2_b_crop)
        s2_c_crop = np.ascontiguousarray(s2_c_crop)
        label_crop = np.ascontiguousarray(label_crop)

        proc = self.preprocessor.prepare(s2_b_crop, s2_c_crop)

        # Keep label and spectral_change at patch_size (256×256).
        # The progressive decoder outputs 224×224 which _train_epoch interpolates
        # up to 256 before computing loss — higher-res supervision signal.
        label_t = torch.from_numpy(
            label_crop.astype(np.float32)
        ).float().unsqueeze(0)                           # [1, 256, 256]

        spec_resized = cv2.resize(
            proc.spectral_change,
            (self.patch_size, self.patch_size),
            interpolation=cv2.INTER_LINEAR,
        )
        spec_t = torch.from_numpy(spec_resized).float()  # [256, 256]

        # AEF patch tensors [D, 224, 224] — None when AEF not loaded for this tile
        aef_t1 = aef_t2 = None
        if aef_b is not None and aef_c is not None:
            aef_b_crop = aef_b[y : y + p, x : x + p].copy()   # [p, p, D]
            aef_c_crop = aef_c[y : y + p, x : x + p].copy()
            if flip_h:
                aef_b_crop = aef_b_crop[:, ::-1]
                aef_c_crop = aef_c_crop[:, ::-1]
            if flip_v:
                aef_b_crop = aef_b_crop[::-1]
                aef_c_crop = aef_c_crop[::-1]
            aef_b_crop = np.ascontiguousarray(aef_b_crop)
            aef_c_crop = np.ascontiguousarray(aef_c_crop)
            # Resize to _PATCH_SIZE and reorder to [D, H, W]
            aef_t1 = self._aef_to_tensor(aef_b_crop)   # [D, 224, 224]
            aef_t2 = self._aef_to_tensor(aef_c_crop)

        return proc.t1_tensor.squeeze(0), proc.t2_tensor.squeeze(0), label_t, spec_t, aef_t1, aef_t2

    # ── Tile preloading ───────────────────────────────────────────────────────

    def _preload_tiles(self) -> dict[str, tuple]:
        tiles: dict[str, tuple] = {}
        for tile_id in self._tile_ids:
            try:
                s2_b, s2_c, label = self._load_tile_cached(tile_id)
                aef_b, aef_c = self._load_aef_pair(tile_id, s2_b.shape[:2])
                tiles[tile_id] = (s2_b, s2_c, label, aef_b, aef_c)
                log.info("  Tile %s — label positives=%.1f%%", tile_id, 100 * label.mean())
            except Exception as exc:
                log.warning("  Skipping tile %s: %s", tile_id, exc)
        if not tiles:
            raise DataAcquisitionError(
                "No tiles could be loaded. Check that S2 and label data are downloaded:\n"
                "  python download_data.py --sensors sentinel-2 labels"
            )
        return tiles

    def _load_aef_pair(
        self, tile_id: str, target_hw: tuple[int, int]
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Load and spatially align AEF baseline+current to the S2 tile grid."""
        if self.aef_embed_dim == 0:
            return None, None
        try:
            aef_b_raw = self.acq._load_aef(tile_id, self.baseline_year)   # [H, W, D]
            aef_c_raw = self.acq._load_aef(tile_id, self.current_year)
            aef_b = self._resize_aef(aef_b_raw, target_hw)
            aef_c = self._resize_aef(aef_c_raw, target_hw)
            log.info("  Tile %s — AEF loaded (%d dims)", tile_id, aef_b.shape[-1])
            return aef_b, aef_c
        except Exception as exc:
            log.warning("  Tile %s — AEF unavailable: %s", tile_id, exc)
            return None, None

    @staticmethod
    def _resize_aef(aef: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
        """Resize AEF [H_src, W_src, D] to [H_tgt, W_tgt, D] using bilinear interpolation."""
        h, w = target_hw
        if aef.shape[:2] == (h, w):
            return aef.astype(np.float32)
        # cv2.resize needs [H, W, C] with C <= 512; AEF has D=64 so it's fine
        return cv2.resize(aef.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def _aef_to_tensor(aef_crop: np.ndarray) -> torch.Tensor:
        """Convert [H, W, D] float32 crop to [D, H, W] tensor at _PATCH_SIZE resolution."""
        h, w, d = aef_crop.shape
        if (h, w) != (_PATCH_SIZE, _PATCH_SIZE):
            aef_crop = cv2.resize(aef_crop, (_PATCH_SIZE, _PATCH_SIZE),
                                  interpolation=cv2.INTER_LINEAR)
        return torch.from_numpy(aef_crop.transpose(2, 0, 1)).float()  # [D, 224, 224]

    def _cache_key(self, tile_id: str) -> Path:
        """
        Cache file name encodes tile_id + years + label sources so any
        change in config automatically invalidates the old cache.
        """
        sources = "-".join(sorted(self.label_sources))
        name = f"{tile_id}_b{self.baseline_year}_c{self.current_year}_{sources}.npz"
        return self._cache_dir / name

    def _load_tile_cached(
        self, tile_id: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Load one tile from .npz cache if available, otherwise read from TIFs,
        process, and save to cache.  Cache hit makes startup ~20× faster.
        """
        cache_path = self._cache_key(tile_id)

        if cache_path.exists():
            data = np.load(cache_path)
            log.info("  [cache hit] %s", tile_id)
            return data["s2_b"], data["s2_c"], data["label"]

        log.info("  [cache miss] reading TIFs for %s …", tile_id)
        s2_b  = self.acq._load_s2(tile_id, self.baseline_year)
        s2_c  = self.acq._load_s2(tile_id, self.current_year)
        label = self._load_aligned_label(tile_id, s2_b.shape[:2])

        np.savez_compressed(cache_path, s2_b=s2_b, s2_c=s2_c, label=label)
        log.info("  [cached] %s → %s", tile_id, cache_path.name)
        return s2_b, s2_c, label

    def _build_index(self) -> list[tuple[str, int, int, bool, bool]]:
        items: list[tuple[str, int, int, bool, bool]] = []
        p = self.patch_size

        for tile_id, (_, _, label, *_aef) in self._tiles.items():
            h, w = label.shape
            if h < p or w < p:
                log.warning("Tile %s too small (%dx%d) for patch_size=%d — skipping",
                            tile_id, h, w, p)
                continue

            max_y, max_x = h - p, w - p

            # Scan grid with 50% overlap to find patches containing deforestation
            positive_coords: list[tuple[int, int]] = []
            for y in range(0, max_y + 1, p // 2):
                for x in range(0, max_x + 1, p // 2):
                    if label[y : y + p, x : x + p].mean() > 0.01:
                        positive_coords.append((y, x))

            if not positive_coords:
                log.warning("Tile %s has no positive patches — using random sampling", tile_id)
                positive_coords = [(int(self._rng.integers(0, max_y + 1)),
                                    int(self._rng.integers(0, max_x + 1)))]

            log.info("  Tile %s — %d positive patch positions found", tile_id, len(positive_coords))

            # 70% from deforested patches, 30% random (hard negatives / forest background)
            n_pos = int(self.patches_per_tile * 0.7)
            n_neg = self.patches_per_tile - n_pos

            for _ in range(n_pos):
                idx = int(self._rng.integers(0, len(positive_coords)))
                y, x = positive_coords[idx]
                flip_h = bool(self._rng.integers(0, 2)) if self.augment else False
                flip_v = bool(self._rng.integers(0, 2)) if self.augment else False
                items.append((tile_id, y, x, flip_h, flip_v))

            for _ in range(n_neg):
                y = int(self._rng.integers(0, max_y + 1))
                x = int(self._rng.integers(0, max_x + 1))
                flip_h = bool(self._rng.integers(0, 2)) if self.augment else False
                flip_v = bool(self._rng.integers(0, 2)) if self.augment else False
                items.append((tile_id, y, x, flip_h, flip_v))

        return items

    # ── Label loading and spatial alignment ───────────────────────────────────

    def _load_aligned_label(self, tile_id: str, target_shape: tuple[int, int]) -> np.ndarray:
        """
        Build a binary [H, W] uint8 label at the S2 tile's native resolution.

        Unions all requested sources after reprojecting each to the S2 grid.
        Returns an array of shape ``target_shape`` with values 0 or 1.
        """
        try:
            import rasterio
            from rasterio.warp import reproject, Resampling
        except ImportError as exc:
            raise DataAcquisitionError("rasterio required: pip install rasterio") from exc

        meta = self.acq.get_tile_rasterio_meta(tile_id)
        target_crs = meta["crs"]
        target_transform = meta["transform"]
        h, w = target_shape

        union = np.zeros((h, w), dtype=np.float32)

        for source in self.label_sources:
            paths = self._find_label_paths(tile_id, source)
            if not paths:
                log.debug("No %s labels for tile %s", source, tile_id)
                continue
            for path in paths:
                mask = self._reproject_label(
                    path, target_crs, target_transform, h, w
                )
                union = np.maximum(union, mask)

        binary = (union > 0).astype(np.uint8)

        # Morphological denoising:
        # OPEN  removes isolated noise pixels (false positives in labels)
        # CLOSE fills small holes inside real deforested patches (false negatives)
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

        return binary

    def _find_label_paths(self, tile_id: str, source: str) -> list[Path]:
        """Return all label TIF paths for this tile and source."""
        label_dir = self.acq._root / "labels" / "train" / source
        if not label_dir.exists():
            return []

        paths: list[Path] = []

        if source == "radd":
            p = label_dir / f"radd_{tile_id}_labels.tif"
            if p.exists():
                paths.append(p)

        elif source == "gladl":
            for yr in _GLADL_YEARS:
                p = label_dir / f"gladl_{tile_id}_alert{yr}.tif"
                if p.exists():
                    paths.append(p)

        elif source == "glads2":
            p = label_dir / f"glads2_{tile_id}_alert.tif"
            if p.exists():
                paths.append(p)

        return paths

    @staticmethod
    def _reproject_label(
        src_path: Path,
        target_crs,
        target_transform,
        height: int,
        width: int,
    ) -> np.ndarray:
        """Reproject a label GeoTIFF onto the S2 tile grid. Returns [H, W] float32."""
        import rasterio
        from rasterio.warp import reproject, Resampling

        with rasterio.open(src_path) as src:
            data = src.read(1).astype(np.float32)
            nodata = src.nodata or 0.0
            data = np.where(data == nodata, 0.0, data)
            data = np.nan_to_num(data, nan=0.0)

            dst = np.zeros((height, width), dtype=np.float32)
            reproject(
                source=data,
                destination=dst,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=target_transform,
                dst_crs=target_crs,
                resampling=Resampling.nearest,
            )
        return dst

    # ── Public helpers ────────────────────────────────────────────────────────

    def label_stats(self) -> dict[str, float]:
        """Return per-tile deforestation percentage for inspection."""
        stats: dict[str, float] = {}
        for tile_id, (_, _, label, *_aef) in self._tiles.items():
            stats[tile_id] = float(100 * label.mean())
        return stats
