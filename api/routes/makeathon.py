"""
Makeathon visualization API.

Serves the challenge tile data, precomputed predictions, and evaluation
metrics to the makeathon frontend without requiring GEE or Gemma.

Endpoints
---------
GET /api/v1/makeathon/tiles?split=test|train
    List all tile features (id + geometry) from metadata GeoJSON.

GET /api/v1/makeathon/prediction/{tile_id}
    Return the precomputed prediction GeoJSON from submission/.
    Returns an empty FeatureCollection if no prediction exists yet.

GET /api/v1/makeathon/metrics
    Return evaluation results JSON (from results.json or results_trained.json).
    Returns {} if evaluate.py has not been run yet.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query

logger = logging.getLogger(__name__)

makeathon_router = APIRouter(prefix="/api/v1/makeathon", tags=["makeathon"])

# Paths relative to project root (where uvicorn is launched from)
_DATA_DIR       = Path("./data/makeathon-challenge")
_SUBMISSION_DIR = Path("./submission")
_RESULTS_PATHS  = [Path("results_trained.json"), Path("results.json")]


def _tile_id(feature: dict) -> str:
    p = feature.get("properties") or {}
    return str(p.get("tile_id") or p.get("name") or p.get("id") or feature.get("id", ""))


@makeathon_router.get("/tiles")
async def list_tiles(split: str = Query("test", pattern="^(train|test)$")) -> dict:
    """Return the raw GeoJSON FeatureCollection for the requested split."""
    meta_path = _DATA_DIR / "metadata" / f"{split}_tiles.geojson"
    if not meta_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Tile metadata not found: {meta_path}. Run download_data.py first.",
        )
    with open(meta_path) as f:
        return json.load(f)


@makeathon_router.get("/prediction/{tile_id}")
async def get_prediction(tile_id: str) -> dict:
    """Return the precomputed prediction GeoJSON for one tile."""
    pred_path = _SUBMISSION_DIR / f"pred_{tile_id}.geojson"
    if not pred_path.exists():
        # Return empty FeatureCollection — not an error; submission may not exist yet
        return {"type": "FeatureCollection", "features": [], "tile_id": tile_id,
                "note": "No precomputed prediction found. Run submit.py first."}
    with open(pred_path) as f:
        data = json.load(f)
    data["tile_id"] = tile_id
    return data


@makeathon_router.get("/metrics")
async def get_metrics() -> dict:
    """Return evaluation metrics (per_tile + aggregate) if available."""
    for path in _RESULTS_PATHS:
        if path.exists():
            with open(path) as f:
                data = json.load(f)
            data["_source"] = str(path)
            return data
    return {"note": "No evaluation results found. Run: python evaluate.py --out results.json"}


@makeathon_router.get("/summary")
async def get_submission_summary() -> dict:
    """Return the submission_summary.json written by submit.py."""
    summary_path = _SUBMISSION_DIR / "submission_summary.json"
    if not summary_path.exists():
        return {"note": "No submission summary found. Run: python submit.py"}
    with open(summary_path) as f:
        return json.load(f)
