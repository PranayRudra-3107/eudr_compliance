# Osapiens Deforestation Intelligence System
### EUDR Compliance Verification · TUM.ai × Osapiens Makeathon 2026

> **"From satellite coordinates to deforestation polygons in under 90 seconds."**

---

## What This System Does

The **EU Deforestation Regulation (EUDR, Regulation EU 2023/1115)** requires operators placing
commodities on the EU market (cocoa, coffee, cattle, soy, palm oil, wood, rubber) to prove their
products did not cause or contribute to deforestation **after December 31 2020**.

This system automates that proof using three complementary signals:
- **Sentinel-2 optical imagery** — 6-band median annual composites, cloud-masked at pixel level
- **Sentinel-1 SAR** — cloud-independent VV polarisation change
- **AlphaEarth Foundation (AEF) embeddings** — 64-dimensional pre-trained geospatial embeddings encoding vegetation, canopy, and land-cover state per pixel

The model detects deforestation at pixel level, vectorises results into GeoJSON polygons with per-month timing, and produces a compliance verdict with a PDF Due Diligence Statement.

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
- Traffic-light compliance verdict (GREEN COMPLIANT / YELLOW MEDIUM RISK / RED NON-COMPLIANT)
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
│  AlphaEarth Embeddings (AEF)  64-band annual TIFs (dequantized)      │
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
│     spectral_change = 0.35×ΔNDVI + 0.35×ΔNBR + 0.15×ΔNDMI + 0.15×ΔEVI│
│     Water mask: NDVI < −0.1 in BOTH epochs → spectral_change = 0      │
│                                                                         │
│  AEF Dequantization (AlphaEarth workshop formula):                      │
│  ├─ uint8 (0–255) → float32 via (raw − 127) / 127.5  ≈ (−1, +1)       │
│  ├─ Sign-preserving power: sign(v) × |v|^2.0  (sharpens tails)         │
│  ├─ Zero-group mask: all-zero pixels → nodata → 0.0                    │
│  └─ Tree-cover dims (A16, A23) upweighted ×2.0                         │
│                                                                         │
│  Sentinel-1 SAR:                                                        │
│  ├─ Median speckle filter (3×3)                                         │
│  ├─ VV change = current_VV − baseline_VV  (negative → forest loss)     │
│  └─ Blended: 70% optical spectral_change + 30% SAR change              │
└─────────────────────────┬───────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  AI ENGINE  — PrithviChangeDetector                                      │
│                                                                         │
│  Dual-Backbone Siamese Architecture:                                    │
│                                                                         │
│  S2(t1) [B,6,224,224] → Prithvi-100M ViT  → [B,768,14,14]  ─┐        │
│                        → ResNet-50 layer3  → [B,1024,14,14] ─┤ cat    │
│                                              [B,1792,14,14] ──┤        │
│                                                                │        │
│  S2(t2) [B,6,224,224] → Prithvi-100M ViT  → [B,768,14,14]  ─┐        │
│                        → ResNet-50 layer3  → [B,1024,14,14] ─┤ cat    │
│                                              [B,1792,14,14] ──┘        │
│                                                                │        │
│                     cat([t1_feat, t2_feat]) → [B,3584,14,14] │        │
│                                                                │        │
│  AEF(t1) [B,64,H,W] ─┐                                        │        │
│                        ├─ diff → Conv1×1(64→128) →            │        │
│  AEF(t2) [B,64,H,W] ─┘   spatial attention → [B,128,14,14] ──┤ cat   │
│                                                                │        │
│  spectral_change → AvgPool(14×14) → Conv1×1(1→32) ────────────┤ cat   │
│                                     [B,32,14,14]              │        │
│                                                 [B,3744,14,14]│        │
│                                                                ▼        │
│                         Progressive Decoder (Bottleneck + 4× upsample)  │
│                         14 → 28 → 56 → 112 → 224 pixels                 │
│                         Dropout2d(0.3) enables MC Dropout uncertainty    │
│                                                [B,1,224,224] Prithvi map │
│                                                                │        │
│  AEF(t1), AEF(t2) → Per-pixel MLP(64→128→64→32→1→Sigmoid)   │        │
│                       [B,1,H,W] AEF map (full tile resolution) │        │
│                                                                │        │
│  change_map = sigmoid(gate) × Prithvi_map                      │        │
│             + (1−sigmoid(gate)) × AEF_pixel_map                │        │
│  gate is a learnable scalar, init sigmoid(1.0) ≈ 0.73         │        │
│  → 73% Prithvi decoder, 27% AEF pixel MLP                     │        │
└─────────────────────────┬───────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  POST-PROCESSING                                                         │
│  ├─ Threshold change_map at 0.55 (default)                              │
│  ├─ Morphological CLOSE (5×5): fill holes in deforested patches         │
│  ├─ Morphological OPEN  (3×3): remove salt-and-pepper noise             │
│  └─ Connected component filter: remove blobs < 0.5 ha                  │
└─────────────────────────┬───────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  TEMPORAL PREDICTION (Bonus task)                                        │
│  Year level:  scan 2021–2024 → first year pixel crossed threshold       │
│  Month level: for detected year, scan 12 monthly NDVI arrays →          │
│               first month NDVI drops ≥ 0.10 below 2020 baseline        │
│  time_step output: YYMM integer (e.g. 2207 = July 2022)                │
└─────────────────────────┬───────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  VECTORISATION + SUBMISSION OUTPUT                                       │
│  ├─ Binary raster → polygon shapes (rasterio.features)                  │
│  ├─ Filter polygons < 0.5 ha                                            │
│  ├─ Add confidence score (mean model probability inside polygon)        │
│  ├─ Add uncertainty (mean MC Dropout std, 20 passes)                    │
│  ├─ Reproject to EPSG:4326                                              │
│  └─ Write GeoJSON FeatureCollection per tile + combined summary         │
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

# 3. Fine-tune on training tiles (Phase 1: LoRA + AEF pixel MLP)
python train.py --epochs 15 --lr 3e-4 --patches-per-tile 32 --aef-embed-dim 64 \
                --output checkpoints/aef_phase1.pt

# 4. Generate makeathon submission (all 5 test tiles → submission/)
python submit.py --checkpoint checkpoints/aef_phase1.pt --threshold 0.45

# 5. Evaluate on training tiles (measures IoU vs. weak labels)
python evaluate.py --checkpoint checkpoints/aef_phase1.pt --no-temporal --out results.json

# 6. Visualize predictions
python visualize.py --split train --show-labels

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

> **Auto-detection:** If `./data/makeathon-challenge/sentinel-2/` exists, local tiles and AlphaEarth fusion are enabled automatically — no configuration needed.

---

## Challenge Dataset

The S3 bucket `osapiens-terra-challenge/makeathon-challenge` contains **~45 GB** total:

| Sensor | Size | Description |
|--------|------|-------------|
| AEF embeddings | 32.5 GB | AlphaEarth 64-band annual TIFs (uint8 quantized) |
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

## Model Architecture Detail

### PrithviChangeDetector — Full Component Breakdown

```
PrithviChangeDetector
├── backbone          Prithvi-100M ViT (NASA-IBM, embed_dim=768, depth=12)
│                     Input: [B, 6, 3, 224, 224] (6 bands, 3 temporal frames tiled)
│                     Output: [B, 768, 14, 14] (patch grid features)
│                     Frozen during training; LoRA adapters inserted (r=16, alpha=32)
│
├── cnn_backbone      ResNet-50 up to layer3 (ImageNet V2 pretrained)
│                     6→3 band projection via 1×1 Conv
│                     Output: [B, 1024, 14, 14]
│                     Always trainable (adapts quickly, smaller than ViT)
│
├── aef_fusion        _AEFEmbeddingFusion (when aef_embed_dim > 0)
│   ├── proj          Conv1×1(64→128) + BN + ReLU
│   └── attn          Conv1×1(128→1) + Sigmoid (spatial attention gate)
│                     Input: aef_t2 − aef_t1 [B, 64, H, W]
│                     Output: [B, 128, 14, 14] (resized to Prithvi patch grid)
│
├── aef_pixel_mlp     _AEFPixelMLP (when aef_embed_dim > 0)
│   └── mlp           Conv1×1: 64→128→64→32→1 + BN + ReLU + Sigmoid
│                     Operates on AEF difference at FULL tile resolution
│                     Output: [B, 1, H, W] per-pixel deforestation probability
│                     Based on AlphaEarth workshop architecture (F1=0.852)
│
├── aef_gate          Learnable scalar parameter
│                     sigmoid(gate) ≈ 0.73 (init=1.0)
│                     change_map = 0.73 × Prithvi_map + 0.27 × AEF_pixel_map
│
├── physics_proj      Conv1×1(1→32) + BN + ReLU
│                     Pools spectral_change to 14×14 patch grid
│                     Concatenated as INPUT feature to change_head (not output blend)
│
└── change_head       _ProgressiveDecoder
    ├── bottleneck    Conv1×1(3744→512) + BN + ReLU + Dropout2d(0.3)
    │                 Dropout2d enables MC Dropout uncertainty estimation
    └── up_blocks     4× (Upsample 2× + Conv3×3 + BN + ReLU)
                      14 → 28 → 56 → 112 → 224 pixels
                      Final: Conv1×1(32→1) + Sigmoid
```

**Channel count with AEF enabled:**
```
feat_t1 + feat_t2   = (768 + 1024) × 2 = 3584
aef_fusion          =               128
physics_proj        =                32
─────────────────────────────────────────
change_head input   =              3744
```

### AlphaEarth Foundation Embeddings (AEF)

The AEF tiles are uint8-quantized 64-band annual TIFs that encode the full geospatial state of each pixel in the AlphaEarth foundation model's embedding space. Key properties:

- **Dequantization** (from AlphaEarth workshop notebook):
  1. `v = (uint8 − 127) / 127.5` → range ≈ (−1, +1)
  2. `v = sign(v) × |v|^2.0` → sign-preserving power sharpens tail distribution
  3. All-zero pixels (nodata) → 0.0
  4. Tree-cover dimensions A16 (index 15) and A23 (index 22) upweighted ×2.0

- **Two fusion mechanisms** in the model:
  1. **Patch-grid fusion** (`aef_fusion`): difference projected to 14×14 features, concatenated with Prithvi features at the bottleneck
  2. **Pixel-level MLP** (`aef_pixel_mlp`): operates at full tile resolution, producing a high-resolution deforestation probability that is blended with the Prithvi decoder output

### Spectral Physics Prior

| Index | Formula | Blend Weight | Sensitivity |
|-------|---------|------|-------------|
| NDVI | (NIR−Red)/(NIR+Red) | 35% | Vegetation greenness |
| NBR | (NIR−SWIR2)/(NIR+SWIR2) | 35% | Canopy loss / burn scars |
| NDMI | (NIR−SWIR1)/(NIR+SWIR1) | 15% | Canopy moisture |
| EVI | 2.5×(NIR−Red)/(NIR+6R−7.5B+1) | 15% | Dense canopy, reduced saturation |
| SAR VV | current_VV − baseline_VV | 30% SAR / 70% optical | Cloud-independent |

The physics prior is concatenated as an **input feature** to the progressive decoder (projected to 32 channels at 14×14), not blended with the final output. This lets the model learn the appropriate weighting through gradient descent.

---

## Training

### Two-Phase Training Strategy

**Phase 1 — LoRA + AEF pixel MLP (backbone frozen)**

Trains only the LoRA adapters, AEF modules, and change head. The frozen Prithvi backbone preserves NASA pre-training. AEF embeddings are loaded alongside S2 data so the pixel MLP learns the deforestation signal from AlphaEarth features.

```bash
python train.py \
  --epochs 15 \
  --batch-size 4 \
  --lr 3e-4 \
  --patches-per-tile 32 \
  --aef-embed-dim 64 \
  --output checkpoints/aef_phase1.pt
```

**Phase 2 — Unfreeze last Prithvi blocks (optional)**

Unfreezes the last 2 transformer blocks in Prithvi at a 10× lower learning rate. Only beneficial if phase 1 IoU has plateaued.

```bash
python train.py \
  --epochs 10 \
  --batch-size 4 \
  --lr 1e-4 \
  --unfreeze-blocks 2 \
  --patches-per-tile 32 \
  --aef-embed-dim 64 \
  --output checkpoints/aef_phase2.pt
```

**Resume interrupted training:**
```bash
python train.py --resume --aef-embed-dim 64 --output checkpoints/aef_phase1.pt
```

### Loss Function

Noise-robust design for weak/noisy labels (RADD + GLAD alert systems can be wrong):

```
L = 0.75 × Dice + 0.15 × fCE + 0.10 × rCE

Dice  = 1 − (2×ΣpT + ε) / (Σp + ΣT + ε)          directly optimises IoU
fCE   = −(w⁺·T̃·log p + (1−T̃)·log(1−p)).mean()    forward CE, pos_weight=2.0
rCE   = −(p̂·log T̃ + (1−p̂)·log(1−T̃)).mean()       reverse CE — robust to wrong labels
T̃     = T×(1−ε) + (1−T)×ε,  ε=0.05               label smoothing (prevents overconfidence)
```

- **Dice** (75%) directly optimises the IoU competition metric
- **Symmetric CE** (forward + reverse) reduces sensitivity to incorrect GT labels
- **pos_weight=2.0** (not 10) avoids aggressively chasing recall at the cost of precision

### Dataset Details (`src/eudr/training/dataset.py`)

- Preloads all 16 train tiles + AEF embeddings into memory (~200 MB + AEF)
- AEF bilinearly resized to match S2 tile resolution; cropped to patch region
- Reprojects labels from EPSG:4326 → tile UTM via `rasterio.warp`
- Patch sampling: 70% from deforested regions (label.mean > 0.01), 30% random hard negatives
- Augmentation: random horizontal + vertical flips
- Tile cache: `.tile_cache/*.npz` — startup goes from ~3 min → ~10 s after first run
- Returns 6-tuple: `(t1 [6,224,224], t2 [6,224,224], label [1,256,256], spec [256,256], aef_t1 [64,224,224], aef_t2 [64,224,224])`

**LoRA configuration:** rank=16, alpha=32, target modules: `qkv`, `proj`, `fc1`, `fc2` (~13% parameters trainable)

---

## Generating the Submission

```bash
# Standard submission — always pass --checkpoint
python submit.py \
  --checkpoint checkpoints/aef_phase1.pt \
  --threshold 0.45 \
  --no-mc-dropout \
  --out-dir submission/

# With temporal scan (slower, adds year/month estimation)
python submit.py --checkpoint checkpoints/aef_phase1.pt --threshold 0.45

# Evaluate on training tiles
python submit.py --checkpoint checkpoints/aef_phase1.pt --split train

# Filter small polygons
python submit.py --checkpoint checkpoints/aef_phase1.pt --min-area-ha 2.0
```

**Output in `submission/`:**
```
submission/
├── pred_{tile_id}.geojson         one file per tile
└── submission_summary.geojson     combined FeatureCollection (all tiles)
```

**Each polygon feature:**
```json
{
  "type": "Feature",
  "geometry": { "...polygon in EPSG:4326..." },
  "properties": {
    "time_step": 2207,
    "confidence": 0.847,
    "uncertainty": 0.031,
    "tile_id": "18NWG_6_6"
  }
}
```

- `time_step`: YYMM integer (e.g. `2207` = July 2022) from month-level scan, or `2200` (year only)
- `confidence`: mean model probability inside the polygon (0.0–1.0)
- `uncertainty`: mean MC Dropout standard deviation (only when `--no-mc-dropout` not set)

---

## Evaluation

```bash
# Evaluate trained checkpoint (fast, single-pass)
python evaluate.py \
  --checkpoint checkpoints/aef_phase1.pt \
  --no-temporal \
  --threshold 0.45 \
  --out results.json

# With temporal scan (slower, higher IoU)
python evaluate.py --checkpoint checkpoints/aef_phase1.pt --out results.json

# Threshold sweep (find optimal without retraining)
for t in 0.40 0.45 0.50 0.55; do
  python evaluate.py --checkpoint checkpoints/aef_phase1.pt --no-temporal --threshold $t --out results_$t.json
done
```

**Output format (`results.json`):**
```json
{
  "per_tile": {
    "18NWG_6_6": {"iou": 0.42, "f1": 0.59, "precision": 0.71, "recall": 0.51, ...},
    ...
  },
  "aggregate": {"iou": 0.31, "f1": 0.45, "precision": 0.58, "recall": 0.38},
  "config": {"threshold": 0.45, "temporal": false, "aef_embed_dim": 64}
}
```

---

## Visualization Tool

```bash
# Visualize all test tiles
python visualize.py

# Compare prediction vs. RADD ground truth on training tiles (shows per-tile IoU)
python visualize.py --split train --show-labels

# Specific tile
python visualize.py --tile-id 18NWG_6_6 --split train --show-labels
```

**Outputs in `visualizations/`:**
- `{tile_id}_overview.png` — 4 panels: baseline RGB | current RGB | NDVI change heatmap | prediction overlay
- `{tile_id}_labels.png` — prediction vs. ground truth with IoU score (train split only)

---

## REST API

```bash
# Start server
python -m uvicorn api.main:app --reload --port 8000

# Officer UI  →  http://localhost:8000
# Swagger     →  http://localhost:8000/docs
```

**Endpoints:**

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | EUDR Officer UI (Leaflet map) |
| `POST` | `/api/v1/verify` | Analyse a polygon, return full compliance result |
| `GET` | `/api/v1/reports/{filename}` | Download generated PDF |
| `GET` | `/api/v1/health` | Health check |
| `GET` | `/api/v1/makeathon/tiles` | Tile metadata GeoJSON |
| `GET` | `/api/v1/makeathon/prediction/{tile_id}` | Pre-computed submission GeoJSON |
| `POST` | `/api/v1/makeathon/train` | Trigger train → submit pipeline |
| `GET` | `/api/v1/makeathon/train/status` | Poll training logs |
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
| RED NON-COMPLIANT | Forest loss > 5% inside polygon from an EUDR-relevant driver |
| YELLOW MEDIUM RISK | Natural disturbance; non-EUDR driver; pre-existing arable land; low confidence |
| GREEN COMPLIANT | No detectable deforestation |

### WRI Driver → EUDR classification

| WRI Class | Driver | EUDR-relevant | Outcome |
|-----------|--------|---------------|---------|
| 0 | Unknown | Unknown | RED (precautionary principle) |
| 1 | Permanent agriculture | Yes | RED |
| 2 | Hard commodities / mining | No | YELLOW |
| 3 | Shifting cultivation | Yes | RED |
| 4 | Logging | Yes | RED |
| 5 | Wildfire | No | YELLOW (natural disturbance) |
| 6 | Settlements & infrastructure | No | YELLOW |
| 7 | Other natural disturbances | No | YELLOW |

### Additional guards

| Check | Signal | Outcome |
|-------|--------|---------|
| EUCROPMAP 2018 | Land was arable cropland before 2020 | YELLOW — crop rotation, Article 2(13) |
| Hansen contradiction | NDVI signal but Hansen loss < 2% | YELLOW — likely noise |
| Hansen override | Hansen > 5% AND NDVI > 2.5% AND commodity driver | Escalate to RED |
| Non-forest baseline | Canopy < 10% at 2000 baseline | YELLOW — not forest per Article 2(4) |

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
├── train.py                    # fine-tune PrithviChangeDetector with LoRA + AEF
│                               # two-phase: LoRA-only then optional block unfreeze
│                               # --resume  to continue from last epoch checkpoint
├── submit.py                   # batch inference → submission/pred_{tile_id}.geojson
│                               # --checkpoint REQUIRED for trained model weights
│                               # temporal scan 2021–2024, month-level dating, confidence
├── submission_utils.py         # prediction_to_raster, estimate_deforestation_year,
│                               # estimate_deforestation_month, raster_to_geojson,
│                               # connected component area filter, confidence scoring
├── evaluate.py                 # pixel-level IoU / F1 / P / R per train tile
│                               # --checkpoint REQUIRED for trained model weights
├── evaluate_pipeline.py        # 10-case suite (5 global + 5 EU) → JSON + satellite images
├── visualize.py                # 4-panel PNG: baseline | current | NDVI | prediction
│                               # --show-labels  overlays RADD ground truth + IoU
├── farm.geojson                # sample Côte d'Ivoire cocoa farm polygon
│
├── data/makeathon-challenge/   # downloaded TIFs (gitignored except metadata/)
│   ├── metadata/               # committed — train/test tile GeoJSON spatial index
│   ├── sentinel-2/             # 12-band optical monthly TIFs
│   ├── sentinel-1/             # SAR VV monthly TIFs (ascending + descending)
│   ├── aef-embeddings/         # AlphaEarth 64-band annual TIFs
│   └── labels/train/           # RADD, GLAD-L, GLAD-S2 weak labels
│
├── checkpoints/                # model checkpoints (gitignored)
│   └── aef_phase1.pt           # trained model (--checkpoint argument)
│
├── submission/                 # generated by submit.py
│   ├── pred_{tile_id}.geojson  # one GeoJSON per test tile → upload to leaderboard
│   └── submission_summary.geojson
│
├── src/eudr/                   # core library
│   ├── pipeline.py             # EUDRComplianceSystem orchestrator (local → GEE fallback)
│   ├── regulations.py          # EUDR regulatory knowledge base (Annex I, WRI, countries)
│   ├── config.py               # pydantic-settings (.env file handling)
│   ├── schemas.py              # Pydantic DTOs (GeoJSONPolygon → VerifyResponse)
│   ├── cli.py                  # analyze / batch / check CLI commands
│   │
│   ├── acquisition/
│   │   ├── local_tiles.py      # S3 TIF reader: S2 + S1 + AEF dequantization + NDVI
│   │   └── satellite.py        # GEE: Sentinel-1/2, Hansen 2024, WRI, EUCROPMAP
│   │
│   ├── preprocessing/
│   │   └── pipeline.py         # cloud mask, spectral indices, SAR blend, denoising
│   │
│   ├── models/
│   │   ├── change_detector.py  # PrithviChangeDetector: dual backbone + AEF + decoder
│   │   ├── fine_tuning.py      # FineTuner: noise-robust loss, 3-group optimizer
│   │   ├── council.py          # Gemma 3-agent council (Technical/Legal/Report)
│   │   └── prithvi_mae.py      # Prithvi-100M architecture (from NASA-IBM)
│   │
│   ├── training/
│   │   └── dataset.py          # LocalTileDataset: AEF loading, label reprojection,
│   │                           #   patch extraction, 70/30 positive/negative sampling
│   │
│   └── compliance/
│       ├── engine.py           # RED/YELLOW/GREEN classifier (6 decision paths)
│       └── report.py           # ReportLab PDF generator
│
├── api/
│   ├── main.py                 # FastAPI app + CORS + static file serving
│   └── routes/
│       ├── compliance.py       # POST /verify, GET /reports/{f}, GET /health
│       └── makeathon.py        # GET /tiles, GET /prediction, POST /train, GET /metrics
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
| Prithvi-100M + ResNet-50 + AEF inference | 5–8 s | CPU (M-series) / 3–4 s GPU |
| Temporal scan (4 years) | 20–30 s | 4× inference |
| Month-level dating | 3–8 s | loads 12 monthly NDVI arrays per year |
| Gemma council (3 agents) | 12–20 s | GPU (5.5 GB VRAM) |
| PDF generation | 2 s | CPU |
| **submit.py per tile (temporal + months)** | **~35–55 s** | CPU / ~20 s GPU |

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
| `PDF not generated` | `pip install reportlab` |
| `python -m eudr: No module named eudr` | `pip install -e .` from `eudr_compliance/` |
| Low IoU (~0.17) with untrained model | Pass `--checkpoint checkpoints/aef_phase1.pt` to evaluate.py and submit.py |
| `bitsandbytes: compiled without GPU support` | Warning only — 8-bit optimizers disabled on CPU, training still works |
| `All months >80% cloudy` | Tile has persistent cloud cover; `nan_to_num` fills with 0 safely |

---

## Challenge Requirements Coverage

| Requirement | Status | Implementation |
|-------------|--------|----------------|
| Pixel-level deforestation detection | Done | Dual backbone (Prithvi + ResNet) + progressive decoder |
| Sentinel-2 optical integration | Done | 6-band monthly composites, cloud-masked nanmedian |
| Sentinel-1 SAR integration | Done | VV change blended 30% into physics prior |
| Foundation model embeddings | Done | AlphaEarth 64-band AEF — pixel MLP + patch-grid fusion |
| Handle noisy labels | Done | Noise-robust symmetric CE + label smoothing + Dice loss |
| Handle noisy imagery | Done | Cloud masking, nanmedian composite, bilateral filter |
| Generalize to unseen regions | Done | 5 test tiles distinct from 16 train tiles |
| **Bonus: Predict when (year)** | Done | Multi-year temporal scan 2021–2024 |
| **Bonus: Predict when (month)** | Done | Per-month NDVI scan within detected year |
| **Bonus: Label uncertainty** | Done | MC Dropout (20 passes) → std per polygon in GeoJSON |
| **Bonus: Visualization tool** | Done | `visualize.py` — 4-panel PNG + label comparison |

---

## References

- EUDR Regulation (EU) 2023/1115: [eur-lex.europa.eu/eli/reg/2023/1115](https://eur-lex.europa.eu/eli/reg/2023/1115)
- Prithvi-100M (NASA-IBM): [huggingface.co/ibm-nasa-geospatial/Prithvi-100M](https://huggingface.co/ibm-nasa-geospatial/Prithvi-100M)
- osapiens Makeathon 2026 Challenge: [github.com/osapiens/makeathon-challenge-2026](https://github.com/osapiens/makeathon-challenge-2026)
- Hansen Global Forest Change 2024 v1.12: GEE asset `UMD/hansen/global_forest_change_2024_v1_12`
- WRI Global Drivers of Deforestation: GEE asset `projects/landandcarbon/assets/wri_gdm_drivers_forest_loss_1km_v1_2_2001_2024`
- JRC EU CropMap V1 (EUCROPMAP): GEE asset `JRC/D5/EUCROPMAP/V1`
- AlphaEarth Foundation Model embeddings: included in challenge dataset (`aef-embeddings/`)
- Symmetric Cross Entropy for Noisy Labels: Wang et al., ICCV 2019
