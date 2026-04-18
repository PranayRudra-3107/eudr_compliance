"""
Download the osapiens Makeathon 2026 challenge dataset from S3.

Data structure after download:
  data/makeathon-challenge/
  ├── sentinel-1/
  │   ├── train/{tile_id}/*.tif   monthly SAR time series
  │   └── test/{tile_id}/*.tif
  ├── sentinel-2/
  │   ├── train/{tile_id}/*.tif   12-band optical time series
  │   └── test/{tile_id}/*.tif
  ├── aef-embeddings/
  │   ├── train/{tile_id}/*.tif   AlphaEarth Foundation Model embeddings (annual)
  │   └── test/{tile_id}/*.tif
  ├── labels/
  │   └── train/
  │       ├── gladl/{tile_id}/*.tif   GLAD-L weak labels
  │       ├── glads2/{tile_id}/*.tif  GLAD-S2 weak labels
  │       └── radd/{tile_id}/*.tif    RADD weak labels
  └── metadata/
      ├── train_tiles.geojson
      └── test_tiles.geojson

Usage
-----
  python download_data.py                         # defaults
  python download_data.py --local_dir ./data
  python download_data.py --sensors sentinel-2 aef-embeddings metadata
  python download_data.py --split test            # download only test tiles
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

S3_BUCKET: str = "osapiens-terra-challenge"
S3_FOLDER: str = "makeathon-challenge"

# Canonical sub-prefixes in the S3 bucket
ALL_SENSORS: list[str] = [
    "sentinel-1",
    "sentinel-2",
    "aef-embeddings",
    "labels",
    "metadata",
]


def _boto3_client(bucket: str):
    """Return an anonymous (unsigned) S3 client for the given bucket."""
    try:
        import boto3  # type: ignore[import]
        from botocore import UNSIGNED  # type: ignore[import]
        from botocore.config import Config  # type: ignore[import]
    except ImportError as exc:
        log.error("boto3 is not installed.  Run: pip install boto3")
        raise SystemExit(1) from exc

    return boto3.client(
        "s3",
        config=Config(signature_version=UNSIGNED),
        region_name="eu-central-1",
    )



def download(
    bucket: str = S3_BUCKET,
    folder: str = S3_FOLDER,
    local_dir: str = "./data",
    sensors: list[str] | None = None,
    split: str | None = None,
    overwrite: bool = False,
) -> None:
    """
    Download challenge data from S3 to local_dir.

    Parameters
    ----------
    bucket:    S3 bucket name.
    folder:    Top-level folder inside the bucket.
    local_dir: Local directory to save files under.
    sensors:   List of sub-datasets to download.  None = all sensors.
    split:     "train" | "test" | None (download both).
    overwrite: Re-download even if the file already exists locally.
    """
    client = _boto3_client(bucket)
    sensors = sensors or ALL_SENSORS
    base_prefix = folder.rstrip("/") + "/"

    total_downloaded = 0
    total_skipped = 0
    total_bytes = 0

    for sensor in sensors:
        prefix = base_prefix + sensor + "/"
        if split and sensor not in ("metadata",):
            prefix = prefix + split + "/"

        log.info("Scanning s3://%s/%s …", bucket, prefix)

        # Fetch sizes so we can show a meaningful total
        paginator = client.get_paginator("list_objects_v2")
        objects: list[tuple[str, int]] = []
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                if not obj["Key"].endswith("/"):
                    objects.append((obj["Key"], obj["Size"]))

        sensor_total = sum(s for _, s in objects)
        log.info(
            "Found %d files (%s) under %s",
            len(objects), _fmt_size(sensor_total), prefix,
        )

        try:
            from tqdm import tqdm  # type: ignore[import]
            _has_tqdm = True
        except ImportError:
            _has_tqdm = False

        sensor_done = 0
        bar = (
            tqdm(objects, unit="file", desc=sensor, leave=True)
            if _has_tqdm else objects
        )
        for key, obj_size in bar:
            local_path = Path(local_dir) / key
            local_path.parent.mkdir(parents=True, exist_ok=True)

            if local_path.exists() and not overwrite:
                total_skipped += 1
                if _has_tqdm:
                    bar.set_postfix_str(f"skip {local_path.name}")  # type: ignore[union-attr]
                continue

            try:
                if _has_tqdm:
                    bar.set_postfix_str(f"{_fmt_size(obj_size)}  {local_path.name}")  # type: ignore[union-attr]
                client.download_file(bucket, key, str(local_path))
                size = local_path.stat().st_size
                total_bytes += size
                sensor_done += size
                total_downloaded += 1
                if not _has_tqdm:
                    log.info(
                        "  ✓  [%s / %s]  %s",
                        _fmt_size(sensor_done), _fmt_size(sensor_total), key,
                    )
            except Exception as exc:
                log.error("  ✗  Failed to download %s: %s", key, exc)

    log.info(
        "Done.  Downloaded: %d files (%s)  |  Skipped (already present): %d",
        total_downloaded,
        _fmt_size(total_bytes),
        total_skipped,
    )


def _fmt_size(n_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n_bytes < 1024:
            return f"{n_bytes:.1f} {unit}"
        n_bytes /= 1024
    return f"{n_bytes:.1f} TB"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download osapiens Makeathon 2026 challenge data from S3.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--bucket_name", default=S3_BUCKET, help="S3 bucket name")
    p.add_argument("--folder_name", default=S3_FOLDER, help="Top-level folder in the bucket")
    p.add_argument("--local_dir",   default="./data",  help="Local destination directory")
    p.add_argument(
        "--sensors",
        nargs="+",
        default=None,
        choices=ALL_SENSORS,
        help="Subset of sensors to download (default: all)",
    )
    p.add_argument(
        "--split",
        default=None,
        choices=["train", "test"],
        help="Download only train or test data (default: both)",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download files that already exist locally",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    download(
        bucket=args.bucket_name,
        folder=args.folder_name,
        local_dir=args.local_dir,
        sensors=args.sensors,
        split=args.split,
        overwrite=args.overwrite,
    )
