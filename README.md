# 🌊 FloodScope AI

### AI-Based Flood Damage Assessment and Severity Analysis Using Satellite Imagery

> A Computer Vision & Artificial Intelligence internship project developed for
> **Arborvitae.ai**

FloodScope AI turns a satellite, aerial or drone image of a flood-affected
region into a dispatch-ready damage assessment in under three seconds. It
segments the inundated area at pixel level, grades severity on a four-band
scale, estimates a composite damage index, and exports a formatted PDF report.

---

## Quick start

```bash
# 1. Clone / extract the project
cd floodscope

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
python app.py
```

Open **http://127.0.0.1:5000** and sign in:

| Username | Password |
|---|---|
| `admin` | `admin123` |

> **Minimal install:** the deep-learning packages in `requirements.txt` are
> optional. To run with the classical CV pipeline only (no GPU, no large
> downloads), install just:
> ```bash
> pip install flask opencv-python-headless numpy pillow reportlab
> ```
> The app detects their absence and switches backends automatically.

---

## What it does

| Feature | Description |
|---|---|
| **Flood segmentation** | Pixel-level water mask from true-colour imagery |
| **Extent quantification** | Flooded area as a percentage of the observed frame |
| **Severity grading** | Low / Moderate / High / Critical, with thresholds tied to response actions |
| **Damage index** | 0–100 composite of extent, exposed assets and spatial fragmentation |
| **Confidence score** | Calibrated from mask separability and boundary compactness |
| **Asset detection** | YOLOv8 locates vehicles, boats and people; flags those inside the water mask |
| **Heatmap** | Inundation-intensity visualisation for visual triage |
| **Change detection** | Before/after differencing isolates *newly* flooded terrain from permanent water |
| **Response playbook** | Severity-specific actions with a P1–P4 emergency priority code |
| **History archive** | Searchable, filterable record of every analysis |
| **PDF export** | Multi-page assessment report with embedded imagery |
| **Dark / light themes** | Persisted across sessions, applied before first paint |

---

## How the AI works

The engine runs a **two-stage hybrid pipeline**.

### Stage 1 — Water segmentation

Ordinary RGB imagery has no near-infrared band, so the standard NDWI water
index cannot be computed. FloodScope substitutes a fusion of three
independent cues:

| Cue | Weight | What it measures | Why it's needed |
|---|---|---|---|
| **A — Spectral index** | 0.30 | `(B − R) / (B + R)`, the RGB analogue of NDWI | Catches clear, blue-toned water |
| **B — Turbidity gate** | 0.25 | HSV gate for desaturated brown tones | Real floodwater is silt-laden brown, which Cue A misses entirely |
| **C — Texture smoothness** | 0.45 | Inverted local standard deviation | Water is optically flat; vegetation and rubble are not. The strongest discriminator, hence the highest weight |

Physical vetoes then suppress very bright pixels (clouds, rooftops) and very
saturated pixels (vivid vegetation, painted roofs), which cannot be water.

The fused probability map is binarised with Otsu thresholding, cleaned with
morphological opening and closing, and filtered by connected-component area
before contours are extracted as flood polygons.

**If a fine-tuned YOLOv8-seg model is present** in `model/weights/`, it
replaces this path automatically — no code change required.

### Stage 2 — Exposed asset detection

A stock YOLOv8 detector locates COCO classes (person, car, truck, bus, boat,
etc.). Any asset whose bounding box overlaps the water mask by ≥35% is
flagged as submerged and feeds the damage index.

COCO has no "flood" class, so the detector is used for what it genuinely
does well rather than pretending otherwise.

### Fusion — severity and damage

```
severity      = band(flooded_percent)          # 8 / 22 / 45 thresholds
damage_score  = 0.60 × extent
              + 0.25 × exposed_assets
              + 0.15 × fragmentation
confidence    = 0.55 × separability + 0.45 × boundary_compactness
```

Extent alone is a poor proxy for damage — 30% of an empty river basin costs
far less than 15% of a dense settlement — which is why assets and
fragmentation carry weight.

---

## Severity scale

| Band | Flooded area | Priority | Response |
|---|---|---|---|
| 🟢 **Low** | 0 – 8% | P4 · Monitor | Localised waterlogging. No deployment. |
| 🟡 **Moderate** | 8 – 22% | P3 · Elevated | Access routes affected. Teams on standby. |
| 🟠 **High** | 22 – 45% | P2 · Urgent | Structural exposure. Begin evacuation. |
| 🔴 **Critical** | 45 – 100% | P1 · Immediate | Major failure. Declare emergency. |

---

## Project structure

```
floodscope/
│
├── app.py                        # Flask entry point — routing only, no domain logic
├── requirements.txt
├── README.md
│
├── model/                        # 🧠 AI / Computer Vision
│   ├── __init__.py
│   ├── flood_detector.py         # The entire CV pipeline
│   └── weights/                  # Optional YOLOv8 weights (.pt)
│
├── database/                     # 💾 Persistence
│   ├── __init__.py
│   ├── db.py                     # Schema + data-access layer
│   └── floodscope.db             # Created automatically on first run
│
├── utils/                        # 🛠 Helpers
│   ├── __init__.py
│   └── report_generator.py       # ReportLab PDF composition
│
├── static/
│   ├── css/style.css             # Design tokens + dual-theme system
│   ├── js/main.js                # Theme, dropzone, charts, slider, gauge
│   ├── uploads/                  # Original uploaded imagery
│   └── results/                  # Generated overlays, heatmaps, masks
│
├── templates/
│   ├── base.html                 # Shared shell: sidebar, topbar, flash, overlay
│   ├── login.html                # Auth + registration
│   ├── dashboard.html            # KPIs, charts, severity scale, recent records
│   ├── upload.html               # Dropzone, metadata, pipeline explainer
│   ├── result.html               # Depth gauge, imagery tabs, zones, playbook
│   ├── history.html              # Searchable archive
│   ├── report.html               # Printable assessment
│   └── error.html                # 404 / 413 / 500
│
├── tests/
│   └── test_pipeline.py          # 12 unit tests for the CV engine
│
└── docs/
    └── PROJECT_DOCUMENTATION.md  # Abstract, DFDs, UML, algorithm, testing
```

> The structure follows the brief, with two additions: `utils/` (report
> generation, kept out of `model/` because it is not CV code) and `docs/`
> (academic documentation).

---

## Running the tests

```bash
python -m tests.test_pipeline
```

```
Ran 12 tests in 2.584s

OK
```

Tests run against **synthetically generated scenes with a known water
fraction**, giving ground truth that real imagery cannot provide without
manual annotation.

---

## Using a trained model

The classical pipeline works out of the box. To upgrade to a learned model:

1. Train a YOLOv8 segmentation model on a flood dataset
   ([FloodNet](https://github.com/BinaLab/FloodNet-Supervised_v1.0) or
   [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11)):

   ```python
   from ultralytics import YOLO
   model = YOLO('yolov8n-seg.pt')
   model.train(data='floodnet.yaml', epochs=100, imgsz=640)
   ```

2. Copy the resulting weights to `model/weights/flood_yolov8_seg.pt`

3. Restart. The console will report the active backend:
   ```
   [FloodScope] Inference backend: yolov8-seg (fine-tuned)
   ```

No code changes are needed — the detector checks for the file at startup.

---

## API endpoints

| Method | Route | Description |
|---|---|---|
| `GET` / `POST` | `/login` | Authentication |
| `POST` | `/register` | Account creation |
| `GET` | `/logout` | End session |
| `GET` | `/dashboard` | KPIs and charts |
| `GET` / `POST` | `/upload` | Submit imagery for analysis |
| `GET` | `/result/<id>` | Full assessment view |
| `GET` | `/history` | Archive (supports `?q=` and `?severity=`) |
| `POST` | `/history/delete/<id>` | Remove a record |
| `GET` | `/report/<id>` | Printable HTML report |
| `GET` | `/report/<id>/pdf` | Download PDF |
| `GET` | `/api/stats` | Dashboard aggregates as JSON |
| `GET` | `/api/analysis/<id>` | Single analysis as JSON |

---

## Security notes

| Concern | Mitigation |
|---|---|
| Password storage | PBKDF2 hashing via `werkzeug.security` |
| Path traversal | `secure_filename()` + per-upload UUID prefix |
| IDOR | Every record query is scoped `WHERE id = ? AND user_id = ?` |
| Open redirect | `?next=` accepted only for internal paths |
| Oversized uploads | `MAX_CONTENT_LENGTH` = 16 MB with a 413 handler |
| Malicious file types | Extension whitelist + decode validation |
| SQL injection | Parameterised queries throughout |

Before any real deployment, set the secret key from the environment:

```bash
export FLOODSCOPE_SECRET="a-long-random-value"
```

...and serve behind a production WSGI server (Gunicorn, Waitress) rather
than Flask's development server.

---

## Deploying online

**FloodScope will not run on Netlify, GitHub Pages or Vercel** — those are
static hosts with no Python runtime, so they return a 404 for every route.
This app needs a server that executes Python.

Deployment files for Render are already included (`render.yaml`, `Procfile`,
`runtime.txt`, `requirements-deploy.txt`):

```bash
git init && git add . && git commit -m "FloodScope AI"
git remote add origin https://github.com/YOU/floodscope.git && git push -u origin main
```

Then connect the repo at **render.com → New → Web Service**. Render reads
`render.yaml` automatically.

See **`docs/DEPLOYMENT.md`** for the full walkthrough, PythonAnywhere as an
alternative, and the two free-tier gotchas (ephemeral filesystem, sleeping
instances).


---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: ultralytics` | Expected and harmless — the app falls back to the OpenCV pipeline |
| `cv2.error` on upload | The file isn't a valid image; try a standard JPG or PNG |
| Charts don't render | Check the browser console; Chart.js loads from CDN and needs internet |
| PDF fails to generate | `pip install reportlab pillow` |
| Everything reads as "Low" | Expected on imagery with little visible water — try a frame with more inundation |
| Port 5000 already in use | Set `PORT=5001 python app.py`, or change the fallback in `app.py` |
| "Page not found" after deploying to Netlify/Vercel | Those are static hosts and cannot run Python. Use Render or PythonAnywhere — see `docs/DEPLOYMENT.md` |

---

## License & attribution

Developed as an internship project for **Arborvitae.ai**.
Built with Flask, OpenCV, Ultralytics YOLOv8, ReportLab, Bootstrap and Chart.js.

> ⚠️ All outputs are machine-generated estimates. Verify against ground
> truth before operational deployment.
