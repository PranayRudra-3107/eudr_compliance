"""
Makeathon visualization API.

Endpoints
---------
GET  /api/v1/makeathon/tiles?split=test|train
GET  /api/v1/makeathon/prediction/{tile_id}
GET  /api/v1/makeathon/metrics
GET  /api/v1/makeathon/summary
POST /api/v1/makeathon/train          — start train.py → submit.py pipeline
GET  /api/v1/makeathon/train/status   — poll for logs + status
"""
from __future__ import annotations

import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query

logger = logging.getLogger(__name__)

makeathon_router = APIRouter(prefix="/api/v1/makeathon", tags=["makeathon"])

_DATA_DIR       = Path("./data/makeathon-challenge")
_SUBMISSION_DIR  = Path("./submission")
_SUMMARY_GEOJSON = _SUBMISSION_DIR / "submission_summary.geojson"
_RESULTS_PATHS  = [Path("results_trained.json"), Path("results.json")]

# ── Training state (module-level, single-process) ─────────────────────────────
_train_logs: list[str] = []
_train_status: str = "idle"   # idle | running | done | error


def _tile_id(feature: dict) -> str:
    p = feature.get("properties") or {}
    return str(p.get("tile_id") or p.get("name") or p.get("id") or feature.get("id", ""))


# ── Tile / prediction / metrics endpoints ─────────────────────────────────────

@makeathon_router.get("/tiles")
async def list_tiles(split: str = Query("test", pattern="^(train|test)$")) -> dict:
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
    pred_path = _SUBMISSION_DIR / f"pred_{tile_id}.geojson"
    if not pred_path.exists():
        return {"type": "FeatureCollection", "features": [], "tile_id": tile_id,
                "note": "No prediction yet. Run submit.py first."}
    with open(pred_path) as f:
        data = json.load(f)
    data["tile_id"] = tile_id
    return data


@makeathon_router.get("/metrics")
async def get_metrics() -> dict:
    for path in _RESULTS_PATHS:
        if path.exists():
            with open(path) as f:
                data = json.load(f)
            data["_source"] = str(path)
            return data
    return {"note": "No evaluation results found. Run: python evaluate.py --out results.json"}


@makeathon_router.get("/summary")
async def get_submission_summary() -> dict:
    if not _SUMMARY_GEOJSON.exists():
        return {"type": "FeatureCollection", "features": [],
                "note": "No submission yet. Run submit.py or click Train."}
    with open(_SUMMARY_GEOJSON) as f:
        return json.load(f)


# ── Training pipeline endpoints ───────────────────────────────────────────────

@makeathon_router.post("/train")
async def start_training(background_tasks: BackgroundTasks) -> dict:
    """
    Start the training pipeline: python train.py → python submit.py.
    Logs are streamed via GET /train/status.
    """
    global _train_status, _train_logs
    if _train_status == "running":
        raise HTTPException(status_code=409, detail="Training already in progress.")
    _train_logs = ["[pipeline] Starting: train.py → submit.py"]
    _train_status = "running"
    background_tasks.add_task(_run_pipeline)
    return {"status": "started"}


@makeathon_router.get("/train/status")
async def training_status(since: int = 0) -> dict:
    """
    Poll for training logs and current status.
    Pass `since` = last known line count to receive only new lines.
    """
    return {
        "status": _train_status,
        "lines":  _train_logs[since:],
        "total":  len(_train_logs),
    }


# ── Background pipeline ───────────────────────────────────────────────────────

async def _run_pipeline() -> None:
    global _train_status
    try:
        _train_logs.append("[pipeline] ── Phase 1: train.py ──────────────────")
        ok = await _stream_cmd([sys.executable, "train.py"])
        if not ok:
            _train_logs.append("[pipeline] train.py exited with errors — skipping submit.py")
            _train_status = "error"
            return

        _train_logs.append("[pipeline] ── Phase 2: submit.py ─────────────────")
        ok = await _stream_cmd([sys.executable, "submit.py"])
        if ok:
            _train_logs.append("[pipeline] Done — submission_summary.json updated.")
            _train_status = "done"
        else:
            _train_logs.append("[pipeline] submit.py failed.")
            _train_status = "error"
    except Exception as exc:
        _train_logs.append(f"[pipeline] Unexpected error: {exc}")
        _train_status = "error"


async def _stream_cmd(cmd: list[str]) -> bool:
    """Run a subprocess, appending each stdout/stderr line to _train_logs. Returns True on exit 0."""
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        cwd=str(Path(".").resolve()),
    )
    assert proc.stdout is not None
    async for raw in proc.stdout:
        line = raw.decode(errors="replace").rstrip()
        if line:
            _train_logs.append(line)
    rc = await proc.wait()
    return rc == 0
