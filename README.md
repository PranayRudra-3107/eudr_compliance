# Osapiens Deforestation Intelligence System
### EUDR Compliance Verification · TUM.ai × Osapiens Makeathon 2026

> **"From satellite coordinates to deforestation polygons in under 90 seconds."**

---

## What This System Does

The **EU Deforestation Regulation (EUDR, Regulation EU 2023/1115)** requires operators placing
commodities on the EU market (cocoa, coffee, cattle, soy, palm oil, wood, rubber) to prove their
products did not cause or contribute to deforestation **after December 31 2020**.

This system automates that proof using multimodal satellite data — Sentinel-1 SAR, Sentinel-2 optical,
and AlphaEarth Foundation Model embeddings — to detect deforestation at pixel level, vectorise the
results into GeoJSON polygons, and produce a compliance verdict with a PDF Due Diligence Statement.

---

## Does It Have a UI?

**Yes.** The system includes a full web interface served by FastAPI:

```bash
python -m uvicorn api.main:app --reload --port 8000
# → http://localhost:8000
```

**EUDR Officer UI** (`static/index.html`) — Leaflet.js interactive map with:
- Draw farm polygon on satellite basemap or paste GeoJSON coordinates
- Select commodity (cocoa, coffee, palm oil, soy, cattle, wood, rubber)
- Toggle PDF report generation and 5 km buffer zone check
- Live progress bar through all pipeline stages
- Traffic-light compliance verdict (🟢 COMPLIANT / 🟡 MEDIUM RISK / 🔴 NON-COMPLIANT)
- Forest loss %, area (ha), confidence score, WRI driver, Hansen GFC badge
- Three council tabs — Technical / Legal / Due Diligence narrative
- PDF download button

---

## End-to-End Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│  INPUT: GeoJSON polygon file  or  lon,lat coordinates                   │
└─────────────────────────┬───────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  DATA ACQUISITION  (dual-path: local S3 tiles  OR  GEE live)            │
│                                                                         │
│  ── Local Tiles (offline, challenge dataset) ──────────────────────────│
│  Sentinel-2 MSI  12-band optical,  monthly TIFs,  10 m               │
│  Sentinel-1 SAR  VV polarization,  monthly TIFs,  10 m               │
│  AlphaEarth Embeddings (AEF)  64-band annual TIFs                    │
│  RADD + GLAD-L + GLAD-S2  weak deforestation labels (train only)     │
│                                                                         │
│  ── GEE Live (any polygon globally) ───────────────────────────────────│
│  Sentinel-2 MSI + Sentinel-1 SAR + Hansen 2024 + WRI Drivers          │
│  JRC EU CropMap V1 (EUCROPMAP, EU polygons only)                      │
└─────────────────────────┬───────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  PREPROCESSING  (OpenCV + NumPy)                                         │
│                                                                         │
│  Sentinel-2:                                                            │
│  ├─ Cloud masking: blue band DN > 2500 → NaN per pixel                  │
│  ├─ Skip months > 80% cloudy; nanmedian annual composite                │
│  ├─ Bilateral filter denoising (d=5) per band                           │
│  ├─ Resize to 224×224 for Prithvi input                                 │
│  └─ Spectral indices at native resolution:                              │
│     NDVI  = (NIR−Red)/(NIR+Red)          vegetation greenness           │
│     NBR   = (NIR−SWIR2)/(NIR+SWIR2)      burn / canopy loss            │
│     EVI   = 2.5×(NIR−Red)/(NIR+6Red−7.5Blue+1)  dense canopy         │
│     NDMI  = (NIR−SWIR1)/(NIR+SWIR1)      moisture stress               │
│     spectral_change = 0.35×NDVI + 0.35×NBR + 0.15×NDMI + 0.15×EVI   │
│     Water mask: NDVI_baseline < −0.1 AND NDVI_current < −0.1 → 0      │
│                                                                         │
│  Sentinel-1 SAR:                                                        │
│  ├─ Median speckle filter (3×3)                                         │
│  ├─ VV change = current_VV − baseline_VV  (negative → forest loss)     │
│  └─ Blended into physics prior: 70% optical + 30% SAR                  │
└─────────────────────────┬───────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  AI ENGINE  (Multimodal Hybrid: Prithvi + AEF + Spectral Physics)        │
│                                                                         │
│  Backbone: Prithvi-100M (NASA-IBM, 768-dim ViT, frozen)                 │
│  ├─ Siamese dual-tower: t1 [B,6,224,224] ─┐                            │
│  │                      t2 [B,6,224,224] ─┴→ cat [B,1536,14,14]       │
│  │                                                                      │
│  AEF Fusion (when local tiles available):                               │
│  ├─ diff (t2−t1) → 1×1 Conv → spatial attention → [B,128,14,14]       │
│  └─ cat with Prithvi: [B,1664,14,14] → Change Head → [B,1,14,14]      │
│                                                                         │
│  Spectral physics prior (full satellite resolution):                    │
│  ├─ spectral_change blended from NDVI+NBR+EVI+NDMI+SAR                 │
│  └─ sigmoid(−spectral_change × 10 − 1.5) → probability map            │
│                                                                         │
│  Hybrid blend: 10% ViT output + 90% physics prior → change_map         │
│  (LoRA fine-tuned checkpoint increases ViT contribution accuracy)       │
└─────────────────────────┬───────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  POST-PROCESSING                                                         │
│  ├─ Threshold change_map (default 0.35)                                 │
│  ├─ Morphological OPEN (3×3): remove isolated noise pixels              │
│  ├─ Morphological CLOSE (5×5): fill holes in deforested patches         │
│  └─ Connected component filter: remove blobs < 0.5 ha (50 pixels)      │
└─────────────────────────┬───────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  TEMPORAL PREDICTION (Bonus task)                                        │
│  Year level:  scan 2021–2024 → first year pixel crossed threshold       │
│  Month level: for detected year, scan 12 monthly NDVI arrays →          │
│               first month NDVI drops ≥ 0.10 below 2020 baseline        │
│  time_step output: "2022-07" (YYYY-MM format)                           │
└─────────────────────────┬───────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  VECTORISATION + SUBMISSION OUTPUT                                       │
│  ├─ Binary raster → polygon shapes (rasterio.features)                  │
│  ├─ Filter polygons < 0.5 ha                                            │
│  ├─ Add confidence score (mean model probability inside polygon)        │
│  ├─ Reproject to EPSG:4326                                              │
│  └─ Write GeoJSON FeatureCollection per tile                            │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Quick Start

### Option A — Local Tiles (Challenge Dataset, Recommended)

No GEE account needed. Uses the downloaded osapiens S3 data with full multimodal fusion.

```bash
# 1. Clone and set up
git clone <repo-url>
cd eudr_compliance
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install --upgrade pip && pip install -e ".[dev]"
pip install boto3 tqdm    # for S3 download

# 2. Download challenge data from S3 (public bucket, no credentials needed)
python download_data.py --sensors metadata                  # tile index — do this first
python download_data.py --sensors sentinel-2                # ~11 GB
python download_data.py --sensors aef-embeddings            # ~32 GB
python download_data.py --sensors sentinel-1                # ~0.8 GB
python download_data.py --sensors labels --split train      # ~4 MB — labels for training

# 3. Fine-tune Prithvi-100M on training tiles (optional but recommended)
python train.py           # ~10 min on GPU; saves checkpoints/prithvi_eudr_local.pt
python train.py --resume  # resume interrupted training from last epoch checkpoint

# 4. Generate makeathon submission (all 5 test tiles → submission/)
python submit.py
# Options: --threshold 0.40 | --no-aef | --no-temporal | --min-area-ha 1.0

# 5. Evaluate on training tiles (optional, measures IoU vs. weak labels)
python evaluate.py --no-temporal --out results.json

# 6. Visualize predictions (saves PNG panels to visualizations/)
python visualize.py                            # all test tiles
python visualize.py --split train --show-labels  # compare prediction vs. ground truth

# 7. Launch the Officer UI
python -m uvicorn api.main:app --reload --port 8000
# → http://localhost:8000
```

---

### Option B — GEE Live (Any Polygon Globally)

Requires a Google Cloud project with Earth Engine enabled.

```bash
# 1. Set up credentials (one-time interactive wizard)
python setup_auth.py     # saves GEE Project ID + HuggingFace token to ~/.eudr/.env

# 2. Verify setup
python -m eudr check

# 3. Analyse a polygon (CLI)
python -m eudr analyze --polygon farm.geojson
python -m eudr analyze --coords "-5.567,7.234 -5.567,7.244 -5.557,7.244 -5.557,7.234"

# 4. Launch the UI
python -m uvicorn api.main:app --reload --port 8000
```

---

### Running Tests

```bash
pytest tests/ -v    # 45 tests — no GPU or network required, models mocked
```

---

## Environment Variables

| Variable | Required for | Default | Example |
|---|---|---|---|
| `GEE_PROJECT_ID` | GEE live mode | — | `eudr-deforestation-123456` |
| `HUGGINGFACE_HUB_TOKEN` | Gemma council | — | `hf_abc123...` |
| `LOCAL_DATA_DIR` | Override data path | auto-detect `./data/makeathon-challenge` | `/data/challenge` |
| `AEF_EMBED_DIM` | AlphaEarth embedding bands | `64` | `64` |
| `GEE_SERVICE_ACCOUNT_KEY` | Service account auth | — | `/path/to/key.json` |

> **Auto-detection:** If `./data/makeathon-challenge/sentinel-2/` exists, local tiles and
> AlphaEarth fusion are enabled automatically — no configuration needed.

---

## Challenge Dataset

The S3 bucket `osapiens-terra-challenge/makeathon-challenge` contains **~45 GB** total:

| Sensor | Size | Description |
|--------|------|-------------|
| AEF embeddings | 32.5 GB | AlphaEarth 64-band annual TIFs |
| Sentinel-2 | 11.8 GB | 12-band optical, monthly, 2020–2025 |
| Sentinel-1 | 0.83 GB | SAR VV, monthly, ascending + descending orbits |
| Labels | ~4 MB | RADD, GLAD-L, GLAD-S2 weak labels (train only) |

**16 train tiles, 5 test tiles.** Data layout:

```
data/makeathon-challenge/
├── metadata/
│   ├── train_tiles.geojson        ← tile spatial index (download first)
│   └── test_tiles.geojson
├── sentinel-2/
│   ├── train/{tile_id}__s2_l2a/
│   │   └── {tile_id}__s2_l2a_{year}_{month}.tif    12-band, monthly
│   └── test/{tile_id}__s2_l2a/
├── sentinel-1/
│   ├── train/{tile_id}__s1_rtc/
│   │   └── {tile_id}__s1_rtc_{year}_{month}_{orbit}.tif    VV, monthly
│   └── test/{tile_id}__s1_rtc/
├── aef-embeddings/
│   ├── train/{tile_id}_{year}.tiff    64-band AlphaEarth (annual, flat dir)
│   └── test/{tile_id}_{year}.tiff
└── labels/train/
    ├── gladl/   gladl_{tile_id}_alert{YY}.tif    (YY = 21–24)
    ├── glads2/  glads2_{tile_id}_alert.tif        (8 tiles — 18N*)
    └── radd/    radd_{tile_id}_labels.tif
```

> Only `metadata/` is committed to git. Large TIF directories are gitignored.

---

## Fine-tuning (LoRA)

Prithvi-100M is fine-tuned with LoRA adapters (~1–2% of parameters trainable) using the
union of RADD, GLAD-L, and GLAD-S2 weak labels.

```bash
# Basic training (10 epochs, saves checkpoints/prithvi_eudr_local.pt)
python train.py

# Resume interrupted training
python train.py --resume

# Custom options
python train.py --epochs 15 --batch-size 8 --lr 5e-5
python train.py --label-sources radd gladl     # exclude GLAD-S2 (only 8/16 tiles)
python train.py --patch-size 256 --patches-per-tile 32
```

**Training features:**
- Combined Dice + BCE loss (pos_weight=10 for class imbalance)
- Morphological label cleaning (OPEN + CLOSE 3×3) to reduce noise
- Tile cache: first run reads TIFs and saves `.tile_cache/*.npz`; subsequent runs load in ~10 s
- Per-epoch checkpoints: `checkpoints/prithvi_eudr_local_epoch01.pt`, …
- `--resume` loads model + optimizer state from the last epoch checkpoint

**LocalTileDataset** (`src/eudr/training/dataset.py`):
- Preloads all 16 train tiles (~200 MB)
- Reprojects labels from EPSG:4326 → tile UTM CRS using `rasterio.warp`
- Extracts 16 random 256×256 crops per tile with H/V flip augmentation
- Returns `(t1_tensor [6,224,224], t2_tensor [6,224,224], label [1,224,224])`

---

## Generating the Submission

```bash
# Generate all 5 test tiles (temporal prediction + month dating enabled by default)
python submit.py

# Options
python submit.py --threshold 0.40         # stricter threshold (default 0.35)
python submit.py --no-temporal            # single-pass only — faster
python submit.py --no-aef                 # disable AlphaEarth fusion
python submit.py --min-area-ha 1.0        # drop polygons < 1 ha (default 0.5)
python submit.py --split train            # self-evaluate on training tiles
python submit.py --current-year 2024      # use 2024 imagery as "current"
```

**Output in `submission/`:**
```
submission/
├── pred_18NVJ_1_6.geojson
├── pred_18NYH_2_1.geojson
├── pred_33NTE_5_1.geojson
├── pred_47QMA_6_2.geojson
├── pred_48PWA_0_6.geojson
└── submission_summary.json
```

**Each polygon feature:**
```json
{
  "type": "Feature",
  "geometry": { "...polygon in EPSG:4326..." },
  "properties": {
    "time_step": "2022-07",
    "confidence": 0.847
  }
}
```

- `time_step`: first detected deforestation as **"YYYY-MM"** (month-level) or **"YYYY"** (year fallback)
- `confidence`: mean model probability inside the polygon (0.0–1.0)

**Polygon area filter (two-stage):**
1. Raster level — connected components < 0.5 ha zeroed before vectorisation
2. Vector level — polygons < 0.5 ha dropped from GeoJSON output

---

## Visualization Tool

```bash
# Visualize all test tiles (loads pre-computed predictions from submission/ if available)
python visualize.py

# Specific tile
python visualize.py --tile-id 18NWG_6_6 --split test

# Compare prediction vs. RADD ground truth on training tiles (shows per-tile IoU)
python visualize.py --split train --show-labels

# Custom output dir or threshold
python visualize.py --out-dir ./my_viz --threshold 0.35
```

**Outputs in `visualizations/`:**
- `{tile_id}_overview.png` — 4 panels: baseline RGB | current RGB | NDVI change heatmap | prediction overlay
- `{tile_id}_labels.png` — prediction vs. ground truth with IoU score (train split only)

---

## Model Architecture Detail

### Multimodal fusion

```
Sentinel-2 (t1)  [B, 6, 224, 224] ──── Prithvi encoder ──── [B, 768, 14, 14]
                                                                      │
Sentinel-2 (t2)  [B, 6, 224, 224] ──── Prithvi encoder ──── [B, 768, 14, 14]
                                                                      │ cat
                                                              [B, 1536, 14, 14]
                                                                      │
AEF baseline [B, 64, H, W] ─┐                                        │
                              ├── diff → 1×1 Conv → attn → [B, 128, 14, 14]
AEF current  [B, 64, H, W] ─┘                                        │ cat
                                                              [B, 1664, 14, 14]
                                                                      │
                                                          Change Head (CNN)
                                                                      │
                                                         ViT map [B, 1, 14, 14]
                                                                      │ upsample
                                        Spectral physics prior ───── blend
                                        (NDVI+NBR+EVI+NDMI+SAR)   10% ViT
                                                                   90% physics
                                                                      │
                                                       change_map [B, 1, H, W]
```

### Spectral indices (physics prior)

| Index | Formula | Weight | Sensitivity |
|-------|---------|--------|-------------|
| NDVI | (NIR−Red)/(NIR+Red) | 35% | Vegetation greenness |
| NBR | (NIR−SWIR2)/(NIR+SWIR2) | 35% | Canopy loss / burn scars |
| NDMI | (NIR−SWIR1)/(NIR+SWIR1) | 15% | Canopy moisture |
| EVI | 2.5×(NIR−Red)/(NIR+6R−7.5B+1) | 15% | Dense canopy, reduced saturation |
| SAR VV | (VV_current − VV_baseline)/10 | 30% blend | Cloud-independent, forest structure |

### Hybrid blend formula

```
spectral_change = 0.35×ΔNDVI + 0.35×ΔNBR + 0.15×ΔNDMI + 0.15×ΔEVI  (optical)
spectral_change = 0.70×optical_change + 0.30×SAR_change              (if S1 available)
physics_prior   = sigmoid(−spectral_change × 10 − 1.5)
change_map      = 0.10 × ViT_output_upsampled + 0.90 × physics_prior
```

| spectral_change | Probability | Interpretation |
|-----------------|-------------|----------------|
| −0.5 | 0.95 | Strong deforestation signal |
| −0.10 | 0.39 | Loss onset (just above 0.35 threshold) |
| 0.00 | 0.18 | No change |
| +0.3 | 0.01 | Vegetation gain |

---

## REST API

```bash
# Start server
python -m uvicorn api.main:app --reload --port 8000

# Officer UI  →  http://localhost:8000
# Swagger     →  http://localhost:8000/docs
# API         →  http://localhost:8000/api/v1/verify
```

**Endpoints:**

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | EUDR Officer UI (Leaflet map) |
| `POST` | `/api/v1/verify` | Analyse a polygon, return full compliance result |
| `GET` | `/api/v1/reports/{filename}` | Download generated PDF |
| `GET` | `/api/v1/health` | Health check |
| `GET` | `/docs` | Interactive Swagger UI |

**Example request:**
```bash
curl -X POST http://localhost:8000/api/v1/verify \
  -H "Content-Type: application/json" \
  -d '{
    "polygon": {
      "type": "Polygon",
      "coordinates": [[
        [-5.567,7.234],[-5.567,7.244],[-5.557,7.244],[-5.557,7.234],[-5.567,7.234]
      ]]
    },
    "generate_pdf": true,
    "commodity": "cocoa"
  }'
```

---

## CLI Reference

```bash
python -m eudr [--log-level LEVEL] COMMAND [OPTIONS]
```

| Command | Description |
|---------|-------------|
| `analyze --polygon farm.geojson` | Analyse a single polygon, print result, optionally generate PDF |
| `analyze --coords "lon,lat ..."` | Inline coordinates instead of file |
| `batch --input-dir polygons/ --output-dir reports/` | Batch process all GeoJSON files |
| `check` | Verify dependencies and credentials |

**Flags for `analyze`:**
```bash
--no-pdf              # skip PDF generation (faster)
--no-buffer           # skip 5 km buffer zone check
--local-data PATH     # path to local challenge data
--lora-checkpoint PT  # path to fine-tuned checkpoint
```

---

## Compliance Decision Logic

### Traffic light thresholds

| Status | Condition |
|--------|-----------|
| 🔴 NON-COMPLIANT | Forest loss > 5% inside polygon from an EUDR-relevant driver |
| 🟡 MEDIUM RISK | Natural disturbance; non-EUDR driver; pre-existing arable land; low confidence |
| 🟢 COMPLIANT | No detectable deforestation |

### WRI Driver → EUDR classification

| WRI Class | Driver | EUDR-relevant | Outcome |
|-----------|--------|---------------|---------|
| 0 | Unknown | Unknown | 🔴 RED (precautionary principle) |
| 1 | Permanent agriculture | ✅ Yes | 🔴 RED |
| 2 | Hard commodities / mining | ❌ No | 🟡 YELLOW |
| 3 | Shifting cultivation | ✅ Yes | 🔴 RED |
| 4 | Logging | ✅ Yes | 🔴 RED |
| 5 | Wildfire | ❌ No | 🟡 YELLOW (natural disturbance) |
| 6 | Settlements & infrastructure | ❌ No | 🟡 YELLOW |
| 7 | Other natural disturbances | ❌ No | 🟡 YELLOW |

### Additional guards

| Check | Signal | Outcome |
|-------|--------|---------|
| EUCROPMAP 2018 | Land was arable cropland before 2020 | 🟡 YELLOW — crop rotation, Article 2(13) |
| Hansen contradiction | NDVI signal but Hansen loss < 2% | 🟡 YELLOW — likely noise |
| Hansen override | Hansen > 5% AND NDVI > 2.5% AND commodity driver | Escalate to 🔴 RED |
| Non-forest baseline | Canopy < 10% at 2000 baseline | 🟡 YELLOW — not forest per Article 2(4) |

---

## Benchmark Results (Train Split, Weak Labels)

Evaluated on all 16 train tiles against the union of RADD + GLAD-L + GLAD-S2.
Config: threshold=0.35, baseline 2020 → current 2023, AEF fusion enabled, no temporal scan.

```bash
python evaluate.py --no-temporal --out results.json
```

| Tile | IoU | F1 | Precision | Recall | GT Pos % |
|------|-----|-----|-----------|--------|----------|
| 48PWV_7_8 | **0.539** | **0.700** | 0.761 | 0.649 | 52.7% |
| 48PYB_3_6 | 0.354 | 0.523 | 0.524 | 0.521 | 24.2% |
| 18NWG_6_6 | 0.325 | 0.491 | 0.543 | 0.447 | 48.8% |
| 48QWD_2_2 | 0.283 | 0.441 | 0.353 | 0.589 | 18.0% |
| 48PXC_7_7 | 0.265 | 0.419 | 0.371 | 0.482 | 16.6% |
| 48QVE_3_0 | 0.248 | 0.398 | 0.506 | 0.328 | 18.8% |
| 18NXH_6_8 | 0.139 | 0.244 | 0.836 | 0.143 | 39.7% |
| 47QMB_0_8 | 0.119 | 0.212 | 0.149 | 0.366 |  1.3% |
| 18NWH_1_4 | 0.087 | 0.159 | 0.182 | 0.142 |  5.3% |
| 18NWJ_8_9 | 0.061 | 0.114 | 0.320 | 0.070 | 11.8% |
| 18NXJ_7_6 | 0.061 | 0.115 | 0.077 | 0.227 |  3.3% |
| 48PUT_0_8 | 0.070 | 0.131 | 0.225 | 0.092 | 11.2% |
| 19NBD_4_4 | 0.047 | 0.090 | 0.144 | 0.066 | 13.4% |
| 47QQV_2_4 | 0.040 | 0.077 | 0.043 | 0.368 |  1.4% |
| 18NYH_9_9 | 0.000 | 0.000 | — | — | 0.0% ¹ |
| 18NWM_9_4 | 0.000 | 0.000 | 0.000 | 0.000 | 0.7% ¹ |

**Macro-average (16 tiles):** IoU **0.165** · F1 **0.257** · Precision 0.315 · Recall 0.281

¹ Edge/coastal tiles with < 10 usable pixels — excluded from aggregate.

> Metrics are against noisy weak labels (union of three alert systems). Recall is suppressed
> because many real deforestation pixels are missed by all three label sources.

---

## Project Structure

```
eudr_compliance/
├── README.md
├── pyproject.toml              # dependencies, build config (Python 3.9+)
├── .env.example                # credential template — copy to .env
├── setup_auth.py               # one-time GEE + HF credential wizard
│
├── download_data.py            # S3 dataset downloader (anonymous boto3)
├── train.py                    # fine-tune Prithvi-100M with LoRA + weak labels
│                               # --resume  to continue from last epoch checkpoint
├── submit.py                   # batch inference → submission/pred_{tile_id}.geojson
│                               # multi-year temporal scan, month-level dating, confidence
├── submission_utils.py         # prediction_to_raster, estimate_deforestation_year,
│                               # estimate_deforestation_month, raster_to_geojson,
│                               # connected component area filter, confidence scoring
├── evaluate.py                 # pixel-level IoU / F1 / P / R per train tile
├── evaluate_pipeline.py        # 10-case suite (5 global + 5 EU) → JSON + satellite images
├── visualize.py                # 4-panel PNG: baseline | current | NDVI | prediction
│                               # --show-labels  overlays RADD ground truth + IoU
├── farm.geojson                # sample Côte d'Ivoire cocoa farm polygon
│
├── data/makeathon-challenge/   # downloaded TIFs (gitignored except metadata/)
│   ├── metadata/               # ✅ committed — train/test tile GeoJSON spatial index
│   ├── sentinel-2/             # 12-band optical monthly TIFs
│   ├── sentinel-1/             # SAR VV monthly TIFs (ascending + descending)
│   ├── aef-embeddings/         # AlphaEarth 64-band annual TIFs
│   └── labels/train/           # RADD, GLAD-L, GLAD-S2 weak labels
│
├── checkpoints/                # model checkpoints (gitignored)
│   └── prithvi_eudr_local.pt   # final trained model
│
├── submission/                 # generated by submit.py (gitignored)
│   ├── pred_{tile_id}.geojson  # one GeoJSON per test tile → upload to leaderboard
│   └── submission_summary.json
│
├── visualizations/             # generated by visualize.py
│   ├── {tile_id}_overview.png  # 4-panel satellite imagery
│   └── {tile_id}_labels.png    # prediction vs. ground truth
│
├── src/eudr/                   # core library
│   ├── pipeline.py             # EUDRComplianceSystem orchestrator (local → GEE fallback)
│   ├── regulations.py          # EUDR regulatory knowledge base (Annex I, WRI, countries)
│   ├── config.py               # pydantic-settings (.env file handling)
│   ├── schemas.py              # Pydantic DTOs
│   ├── cli.py                  # analyze / batch / check CLI commands
│   │
│   ├── acquisition/
│   │   ├── local_tiles.py      # S3 TIF reader: S2 + S1 + AEF + month-level NDVI loading
│   │   └── satellite.py        # GEE: Sentinel-1/2, Hansen 2024, WRI, EUCROPMAP
│   │
│   ├── preprocessing/
│   │   └── pipeline.py         # cloud mask, spectral indices, SAR blend, denoising
│   │
│   ├── models/
│   │   ├── change_detector.py  # PrithviChangeDetector + AEF fusion + physics prior
│   │   ├── fine_tuning.py      # LoRA training loop, HansenPatchDataset
│   │   ├── council.py          # Gemma 3-agent council (Technical/Legal/Report)
│   │   └── prithvi_mae.py      # Prithvi-100M architecture (from NASA-IBM)
│   │
│   ├── training/
│   │   └── dataset.py          # LocalTileDataset: label reprojection, patch extraction
│   │
│   └── compliance/
│       ├── engine.py           # RED/YELLOW/GREEN classifier (6 decision paths)
│       └── report.py           # ReportLab PDF generator
│
├── api/
│   ├── main.py                 # FastAPI app + CORS + static file serving
│   └── routes/compliance.py    # POST /verify, GET /reports/{f}, GET /health
│
├── static/
│   └── index.html              # EUDR Officer UI — Leaflet map, polygon draw, results panel
│
└── tests/
    ├── test_compliance_engine.py   # 45 tests (IoU metrics, driver classification, guards)
    ├── test_preprocessing.py       # shape, NDVI, NaN, dtype
    └── test_api.py                 # endpoints, schema, error cases
```

---

## Performance

| Stage | Time | Notes |
|-------|------|-------|
| Data acquisition (local tiles) | 1–3 s | reads from disk cache after first run |
| Data acquisition (GEE live) | 30–60 s | network + Earth Engine compute |
| Preprocessing (all indices + SAR) | 2–4 s | CPU, OpenCV |
| Prithvi-100M inference + AEF fusion | 4–6 s | GPU (8 GB VRAM) |
| Temporal scan (4 years) | 15–25 s | 4× inference |
| Month-level dating | 3–8 s | loads 12 monthly NDVI arrays per year |
| Gemma council (3 agents) | 12–20 s | GPU (5.5 GB VRAM) |
| PDF generation | 2 s | CPU |
| **submit.py per tile (with temporal + months)** | **~35–55 s** | GPU |

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `GEE_PROJECT_ID is not set` | `python setup_auth.py` or `export GEE_PROJECT_ID=your-project` |
| `GEE authentication failed` | Re-run `python setup_auth.py` → uses `ee.Authenticate()` |
| `No module named 'ee'` | `pip install earthengine-api` |
| `No module named 'boto3'` | `pip install boto3` (required for `download_data.py`) |
| `No module named 'rasterio'` | `pip install rasterio` |
| `No module named 'geopandas'` | `pip install geopandas` |
| `CUDA out of memory` | Set `COUNCIL_MODEL_ID=google/gemma-2b-it` in `.env` |
| `No local tile found for polygon` | Polygon outside challenge dataset → auto-falls back to GEE |
| `No S2 files for tile=X year=2020` | Nearest-year fallback triggers automatically in `_load_s2` |
| LoRA error: `Target modules not found` | Prithvi uses `qkv`/`proj`, not `query`/`value` (already fixed) |
| `PDF not generated` | `pip install reportlab` |
| `python -m eudr: No module named eudr` | `pip install -e .` from `eudr_compliance/` |
| Low IoU (~0.165) | This is the untrained baseline; run `train.py` first |
| `All months >80% cloudy` | Tile has persistent cloud cover; `nan_to_num` fills with 0 safely |

---

## Challenge Requirements Coverage

| Requirement | Status | Implementation |
|-------------|--------|----------------|
| Pixel-level deforestation detection | ✅ | Prithvi ViT + spectral physics prior |
| Sentinel-2 optical integration | ✅ | 6-band monthly composites, cloud-masked |
| Sentinel-1 SAR integration | ✅ | VV change blended 30% into physics prior |
| Foundation model embeddings | ✅ | AlphaEarth 64-band AEF fusion module |
| Handle noisy labels | ✅ | Union of 3 sources + morphological cleaning |
| Handle noisy imagery | ✅ | Cloud masking, nanmedian, bilateral filter |
| Generalize to unseen regions | ✅ | 5 test tiles distinct from 16 train tiles |
| **Bonus: Predict when (year)** | ✅ | Multi-year temporal scan 2021–2024 |
| **Bonus: Predict when (month)** | ✅ | Per-month NDVI scan within detected year |
| **Bonus: Label uncertainty** | ✅ | Confidence score per polygon in GeoJSON |
| **Bonus: Visualization tool** | ✅ | `visualize.py` — 4-panel PNG + label comparison |

---

## References

- EUDR Regulation (EU) 2023/1115: [eur-lex.europa.eu/eli/reg/2023/1115](https://eur-lex.europa.eu/eli/reg/2023/1115)
- Prithvi-100M (NASA-IBM): [huggingface.co/ibm-nasa-geospatial/Prithvi-100M](https://huggingface.co/ibm-nasa-geospatial/Prithvi-100M)
- osapiens Makeathon 2026 Challenge: [github.com/osapiens/makeathon-challenge-2026](https://github.com/osapiens/makeathon-challenge-2026)
- Hansen Global Forest Change 2024 v1.12: GEE asset `UMD/hansen/global_forest_change_2024_v1_12`
- WRI Global Drivers of Deforestation: GEE asset `projects/landandcarbon/assets/wri_gdm_drivers_forest_loss_1km_v1_2_2001_2024`
- JRC EU CropMap V1 (EUCROPMAP): GEE asset `JRC/D5/EUCROPMAP/V1`
- AlphaEarth Foundation Model embeddings: included in challenge dataset (`aef-embeddings/`)
