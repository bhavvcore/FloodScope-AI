# FloodScope AI
## AI-Based Flood Damage Assessment and Severity Analysis Using Satellite Imagery

**Organisation:** Arborvitae.ai
**Domain:** Computer Vision / Artificial Intelligence
**Project type:** Internship Project
**Stack:** Python · Flask · OpenCV · YOLOv8 · SQLite · Bootstrap 5

---

## Table of Contents

| § | Section |
|---|---------|
| 1 | Project Abstract |
| 2 | Problem Statement |
| 3 | Objectives |
| 4 | Existing System |
| 5 | Proposed System |
| 6 | Methodology |
| 7 | System Architecture |
| 8 | Flowchart |
| 9 | Use Case Diagram |
| 10 | Data Flow Diagrams (Level 0 & Level 1) |
| 11 | Sequence Diagram |
| 12 | Entity Relationship Diagram |
| 13 | Technologies Used |
| 14 | Algorithm |
| 15 | Module Description |
| 16 | Testing |
| 17 | Results and Discussion |
| 18 | Limitations |
| 19 | Future Scope |
| 20 | Conclusion |
| 21 | References |

---

## 1. Project Abstract

Floods are the most frequently occurring natural disaster in India, and the
window in which relief decisions must be taken is measured in hours rather
than days. The bottleneck in that window is rarely the availability of
imagery — satellite and drone frames arrive quickly — it is the manual
interpretation of that imagery by trained GIS analysts, which is slow,
subjective, and does not scale across a large affected region.

**FloodScope AI** is a web-based decision-support system that automates that
interpretation step. An operator uploads a satellite, aerial or drone image
of an affected area. The system segments the inundated region at pixel
level, quantifies the flooded area as a percentage of the observed frame,
grades severity on a four-band scale (Low / Moderate / High / Critical),
estimates a composite damage index, and returns a dispatch-ready assessment
with a prioritised response playbook — all in under three seconds.

The computer vision engine uses a **two-stage hybrid pipeline**. Stage one
produces a per-pixel water probability map, either from a YOLOv8
segmentation model fine-tuned on flood imagery, or — when such weights are
unavailable — from a deterministic multi-cue OpenCV pipeline that fuses a
spectral water index, a turbidity colour gate, and a texture-smoothness
measure. Stage two applies a YOLOv8 object detector to locate vehicles,
boats and people, flagging those whose footprint falls inside the water
mask as submerged assets. The two stages are fused into the final severity
and damage grading.

Results are persisted to a SQLite database, visualised through a responsive
dashboard with dark and light themes, and exportable as a formatted PDF
assessment report suitable for submission to a district emergency operations
centre.

---

## 2. Problem Statement

When a flood event occurs, disaster management authorities face a specific
and repeatable analytical problem:

> Given remote-sensing imagery of an affected region, determine **how much**
> of the area is under water, **how severe** the situation is, **what is at
> risk**, and **what should be done first** — fast enough for the answer to
> influence the response.

The current practice fails on each of those four counts:

1. **Manual interpretation does not scale.** A trained GIS analyst takes
   20–45 minutes to delineate flood extent on a single frame. A district-scale
   event produces hundreds of frames. The analysis finishes after the
   decisions have already been made.

2. **Assessment is subjective.** Two analysts examining the same frame
   routinely disagree on extent by 10–15 percentage points, because there is
   no enforced quantitative definition of where the water line falls. This
   inconsistency propagates into relief allocation and compensation claims.

3. **Severity is described, not measured.** Field reports use qualitative
   language — "extensive flooding", "severe waterlogging" — that cannot be
   ranked, sorted, or compared across regions to allocate scarce rescue
   resources.

4. **Specialist software is a barrier.** Professional remote-sensing
   platforms (ArcGIS, ERDAS IMAGINE, ENVI) require licences costing lakhs of
   rupees and weeks of operator training. A tehsildar or ward officer with a
   drone image and a laptop has no usable tool.

There is a clear need for an **automated, quantitative, consistent and
accessible** system that converts raw imagery into an actionable severity
grade without specialist expertise.

---

## 3. Objectives

**Primary objectives**

| # | Objective |
|---|-----------|
| O1 | Automatically segment flooded regions in satellite/aerial/drone imagery at pixel level |
| O2 | Quantify flood extent as a percentage of the observed frame |
| O3 | Classify severity into four operational bands: Low, Moderate, High, Critical |
| O4 | Estimate a composite damage level from extent, exposed assets and spatial fragmentation |
| O5 | Report a calibrated confidence score alongside every prediction |
| O6 | Deliver the whole capability through a browser-based interface requiring no GIS training |

**Secondary objectives**

| # | Objective |
|---|-----------|
| O7 | Highlight detected flood zones with segmentation masks and ranked bounding boxes |
| O8 | Generate an inundation-intensity heatmap for visual triage |
| O9 | Provide before/after change detection that isolates *newly* flooded terrain from permanent water bodies |
| O10 | Produce severity-appropriate disaster response recommendations |
| O11 | Persist all analyses in a searchable history archive |
| O12 | Export a formatted PDF assessment report |
| O13 | Assign an emergency priority code (P1–P4) for dispatch triage |
| O14 | Provide a responsive UI with dark and light themes |

---

## 4. Existing System

### 4.1 Current approaches

| Approach | Description | Limitations |
|---|---|---|
| **Manual visual interpretation** | Analyst inspects imagery and traces the flood boundary by hand in a GIS tool | 20–45 min/frame; subjective; does not scale; requires expertise |
| **Commercial GIS platforms** (ArcGIS, ERDAS, ENVI) | Semi-automated spectral classification with manual supervision | Licence cost in lakhs; steep learning curve; desktop-bound; not real-time |
| **Multispectral NDWI thresholding** | Computes the Normalised Difference Water Index from Green and NIR bands | Requires multispectral sensors; ordinary RGB drone/phone imagery has no NIR band |
| **SAR-based flood mapping** (Sentinel-1) | Radar backscatter is low over smooth water, giving cloud-penetrating detection | Requires SAR data access and expertise; poor revisit for rapid events; complex speckle preprocessing |
| **Ground survey teams** | Physical damage assessment on foot | Slowest option; dangerous during active flooding; inaccessible zones cannot be surveyed |
| **Crowdsourced reports** | Citizen photographs and social media geotags | Unverified; spatially sparse; no quantitative extent measurement |

### 4.2 Consolidated disadvantages

- Turnaround measured in hours or days, not seconds
- Inconsistent results between analysts (10–15% extent disagreement)
- Prohibitive licensing costs for local administrative bodies
- Dependence on specialised sensors (NIR, SAR) not present on consumer drones
- Qualitative severity descriptions that cannot be ranked for triage
- No integrated damage estimation or response recommendation
- No searchable historical archive for post-event auditing

---

## 5. Proposed System

**FloodScope AI** addresses each limitation with a browser-accessible,
fully automated pipeline that operates on ordinary true-colour imagery.

### 5.1 Key innovations

1. **True-colour water segmentation without NIR.**
   Since consumer drones and standard satellite RGB products lack a
   near-infrared band, the system substitutes a normalised blue–red
   difference index and augments it with two independent cues — a turbidity
   colour gate and a texture-smoothness measure. This is the core technical
   contribution: it makes the system work on imagery that NDWI-based
   approaches cannot process at all.

2. **Graceful degradation across backends.**
   If a fine-tuned YOLOv8 segmentation model is present, it is used. If not,
   the deterministic OpenCV path takes over transparently. The application
   never fails to produce a result, which is what makes it reproducible on
   any machine without a GPU or a multi-gigabyte download.

3. **Damage ≠ extent.**
   Thirty percent of an empty river basin is far less costly than fifteen
   percent of a dense settlement. The damage index therefore weights
   flooded extent (60%), exposed assets detected inside the water mask
   (25%), and spatial fragmentation (15%), the last because scattered
   flooding is operationally harder to respond to than one contiguous body.

4. **Change detection that excludes permanent water.**
   A river is not flood damage. When a pre-event image is supplied, the
   system differences the two water masks and reports only *newly*
   inundated terrain — which is the figure a damage assessor actually
   reports.

5. **Actionable output, not just numbers.**
   Every assessment ends in a prioritised response playbook and a P1–P4
   emergency code that maps directly onto dispatch procedure.

### 5.2 Advantages over the existing system

| Criterion | Existing | FloodScope AI |
|---|---|---|
| Time per frame | 20–45 minutes | < 3 seconds |
| Consistency | Analyst-dependent | Deterministic and repeatable |
| Cost | Lakhs in licences | Free and open-source |
| Sensor requirement | Multispectral / SAR | Ordinary RGB |
| Expertise needed | GIS specialist | None |
| Severity output | Qualitative prose | Quantified 4-band scale + P-code |
| Damage estimation | Separate manual process | Integrated composite index |
| Deliverable | Ad-hoc notes | Formatted PDF report |
| Archive | Files on a desktop | Searchable database |

---

## 6. Methodology

The project follows an **incremental prototyping model**, chosen because the
CV pipeline's accuracy could not be specified in advance — it had to be
tuned empirically against test imagery, with each iteration producing a
working artefact.

### Phase 1 — Requirement analysis (Week 1)
Studied flood assessment workflows used by NDMA and state disaster response
forces. Established the four-band severity scale by mapping percentage
thresholds onto the response actions each band actually triggers.

### Phase 2 — Data study and cue selection (Week 2)
Examined flood imagery from Kerala (2018), Chennai (2015) and Assam (2022)
events. Key finding: floodwater in these images is predominantly **brown and
turbid**, not blue. A naive blue-channel detector fails almost completely.
This drove the decision to fuse three independent cues rather than rely on
colour alone.

### Phase 3 — CV pipeline development (Weeks 3–4)
Implemented and iteratively tuned the segmentation pipeline:
preprocessing → three-cue fusion → Otsu binarisation → morphological
cleanup → connected-component filtering → contour extraction.
The texture cue received the highest fusion weight (0.45) after testing
showed it to be the most reliable discriminator in true-colour imagery.

### Phase 4 — Severity and damage modelling (Week 5)
Designed the severity band thresholds and the composite damage index.
Implemented the confidence estimator from separability and boundary
compactness.

### Phase 5 — Backend development (Week 6)
Built the Flask application: session authentication, upload handling and
validation, the SQLite schema, and the routing layer.

### Phase 6 — Frontend development (Weeks 7–8)
Designed and implemented the responsive interface: dashboard with charts,
upload with drag-and-drop, result view with the segmented depth gauge and
comparison slider, history archive, dark/light theming.

### Phase 7 — Reporting and bonus features (Week 9)
ReportLab PDF generation, before/after change detection, heatmap
visualisation, and the response recommendation engine.

### Phase 8 — Testing and documentation (Week 10)
Unit tests for the CV engine, integration tests for every route, security
testing (IDOR, path traversal, upload validation), and this document.

---

## 7. System Architecture

The system uses a **three-tier architecture** with a clear separation
between presentation, application logic and data.

```
┌────────────────────────────────────────────────────────────────────────┐
│                         PRESENTATION TIER                              │
│                        (Client — Browser)                              │
│                                                                        │
│   ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌────────┐   │
│   │  Login   │  │Dashboard │  │  Upload  │  │  Result  │  │History │   │
│   └──────────┘  └──────────┘  └──────────┘  └──────────┘  └────────┘   │
│                                                                        │
│   HTML5 · CSS3 · Bootstrap 5 · JavaScript (ES6) · Chart.js             │
│   Responsive layout · Dark/Light theming · Drag-drop · Comparison slider│
└──────────────────────────────┬─────────────────────────────────────────┘
                               │  HTTP / HTTPS
                               │  (multipart-form upload, JSON API)
┌──────────────────────────────▼─────────────────────────────────────────┐
│                          APPLICATION TIER                              │
│                        (Flask — app.py)                                │
│                                                                        │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌───────────────┐  │
│  │     Auth     │ │    Upload    │ │   Analysis   │ │   Reporting   │  │
│  │  Controller  │ │  Controller  │ │  Controller  │ │  Controller   │  │
│  │              │ │              │ │              │ │               │  │
│  │ · login      │ │ · validate   │ │ · dashboard  │ │ · HTML report │  │
│  │ · register   │ │ · sanitise   │ │ · result     │ │ · PDF export  │  │
│  │ · session    │ │ · store      │ │ · history    │ │ · JSON API    │  │
│  └──────────────┘ └──────────────┘ └──────────────┘ └───────────────┘  │
│                                                                        │
│  Cross-cutting: @login_required · error handlers · context processors  │
└──────────┬──────────────────────────────────────┬──────────────────────┘
           │                                      │
           ▼                                      ▼
┌────────────────────────────────┐  ┌─────────────────────────────────────┐
│      AI / CV ENGINE            │  │        REPORT GENERATOR             │
│   model/flood_detector.py      │  │   utils/report_generator.py         │
│                                │  │                                     │
│  STAGE 1 — Segmentation        │  │  · ReportLab Platypus               │
│  ┌──────────────────────────┐  │  │  · A4 multi-page layout             │
│  │ Preprocess (CLAHE +      │  │  │  · Severity-coloured header         │
│  │ bilateral filter)        │  │  │  · Embedded imagery                 │
│  ├──────────────────────────┤  │  │  · In-memory BytesIO stream         │
│  │ Cue A: (B−R)/(B+R) index │  │  └─────────────────────────────────────┘
│  │ Cue B: turbidity gate    │  │
│  │ Cue C: texture smoothness│  │  ┌─────────────────────────────────────┐
│  ├──────────────────────────┤  │  │           DATA TIER                 │
│  │ Weighted fusion → P(water)│ │  │        database/db.py               │
│  ├──────────────────────────┤  │  │                                     │
│  │ Otsu threshold           │  │  │  ┌───────────────────────────────┐  │
│  │ Morphological open/close │◄─┼──┼──┤  SQLite  floodscope.db        │  │
│  │ Connected-component filter│ │  │  │  ├── users                    │  │
│  ├──────────────────────────┤  │  │  │  └── analyses                 │  │
│  │ Contour → flood polygons │  │  │  └───────────────────────────────┘  │
│  └──────────────────────────┘  │  │                                     │
│                                │  │  ┌───────────────────────────────┐  │
│  STAGE 2 — Asset detection     │  │  │  File store                   │  │
│  ┌──────────────────────────┐  │  │  │  ├── static/uploads/          │  │
│  │ YOLOv8n → COCO assets    │  │  │  │  └── static/results/          │  │
│  │ Overlap test vs mask     │  │  │  └───────────────────────────────┘  │
│  └──────────────────────────┘  │  └─────────────────────────────────────┘
│                                │
│  FUSION — Severity grading     │
│  ┌──────────────────────────┐  │
│  │ extent % → severity band │  │
│  │ 0.6·extent + 0.25·assets │  │
│  │        + 0.15·spread     │  │
│  │        → damage index    │  │
│  │ separability+compactness │  │
│  │        → confidence      │  │
│  └──────────────────────────┘  │
└────────────────────────────────┘
```

---

## 8. Flowchart

```
                          ┌───────────┐
                          │   START   │
                          └─────┬─────┘
                                │
                          ┌─────▼──────┐
                          │  Open app  │
                          └─────┬──────┘
                                │
                        ┌───────▼────────┐
                        │ Session valid? │
                        └───┬────────┬───┘
                        No  │        │  Yes
                  ┌─────────▼──┐     │
                  │ Login page │     │
                  └─────┬──────┘     │
                        │            │
                  ┌─────▼──────┐     │
                  │ Credentials│     │
                  │  correct?  │     │
                  └──┬──────┬──┘     │
                 No  │      │ Yes    │
          ┌──────────▼─┐    │        │
          │ Show error │    │        │
          └──────┬─────┘    │        │
                 └──────────┼────────┘
                            │
                     ┌──────▼───────┐
                     │  DASHBOARD   │
                     │ KPIs·Charts  │
                     └──────┬───────┘
                            │
                     ┌──────▼───────┐
                     │ Upload image │
                     │ + metadata   │
                     └──────┬───────┘
                            │
                    ┌───────▼────────┐
                    │ Valid format   │
                    │ and ≤ 16 MB ?  │
                    └───┬────────┬───┘
                    No  │        │ Yes
             ┌──────────▼──┐     │
             │ Reject with │     │
             │ error msg   │     │
             └──────┬──────┘     │
                    │            │
                    │     ┌──────▼─────────┐
                    │     │ Save to disk   │
                    │     │ (uuid-prefixed)│
                    │     └──────┬─────────┘
                    │            │
                    │     ┌──────▼─────────┐
                    │     │ PREPROCESS     │
                    │     │ CLAHE+bilateral│
                    │     └──────┬─────────┘
                    │            │
                    │     ┌──────▼─────────┐
                    │     │ Fine-tuned     │
                    │     │ YOLO weights   │
                    │     │ available?     │
                    │     └──┬──────────┬──┘
                    │    Yes │          │ No
                    │  ┌─────▼────┐ ┌───▼──────────┐
                    │  │ YOLOv8   │ │ OpenCV       │
                    │  │ -seg     │ │ 3-cue fusion │
                    │  │ inference│ │ Otsu+morph   │
                    │  └─────┬────┘ └───┬──────────┘
                    │        └────┬─────┘
                    │             │
                    │      ┌──────▼─────────┐
                    │      │ Flood mask +   │
                    │      │ probability map│
                    │      └──────┬─────────┘
                    │             │
                    │      ┌──────▼─────────┐
                    │      │ Extract flood  │
                    │      │ polygons/boxes │
                    │      └──────┬─────────┘
                    │             │
                    │      ┌──────▼─────────┐
                    │      │ YOLOv8 asset   │
                    │      │ detection +    │
                    │      │ overlap test   │
                    │      └──────┬─────────┘
                    │             │
                    │      ┌──────▼──────────────┐
                    │      │ flooded% = mask/total│
                    │      └──────┬──────────────┘
                    │             │
                    │      ┌──────▼─────────┐
                    │      │ Severity band? │
                    │      └──┬──┬──┬──┬────┘
                    │      <8 │  │  │  │ ≥45
                    │    ┌────▼┐┌▼─┐┌▼─┐┌▼────┐
                    │    │ LOW ││MOD││HI││CRIT │
                    │    └────┬┘└┬─┘└┬─┘└┬────┘
                    │         └──┴───┴───┘
                    │             │
                    │      ┌──────▼──────────────┐
                    │      │ Damage index =      │
                    │      │ 0.6·ext+0.25·assets │
                    │      │      +0.15·spread   │
                    │      └──────┬──────────────┘
                    │             │
                    │      ┌──────▼─────────┐
                    │      │ Confidence     │
                    │      │ from separabil.│
                    │      │ + compactness  │
                    │      └──────┬─────────┘
                    │             │
                    │      ┌──────▼─────────┐
                    │      │ Render overlay,│
                    │      │ heatmap, mask  │
                    │      └──────┬─────────┘
                    │             │
                    │      ┌──────▼─────────┐
                    │      │ Pre-event image│
                    │      │   supplied?    │
                    │      └──┬──────────┬──┘
                    │     Yes │          │ No
                    │  ┌──────▼───────┐  │
                    │  │ Change detect│  │
                    │  │ new = after  │  │
                    │  │   AND ¬before│  │
                    │  └──────┬───────┘  │
                    │         └────┬─────┘
                    │              │
                    │       ┌──────▼─────────┐
                    │       │ Generate remarks│
                    │       │ + recommendations│
                    │       └──────┬─────────┘
                    │              │
                    │       ┌──────▼─────────┐
                    │       │ Persist to     │
                    │       │ SQLite         │
                    │       └──────┬─────────┘
                    │              │
                    │       ┌──────▼─────────┐
                    │       │ Display RESULT │
                    │       └──────┬─────────┘
                    │              │
                    │       ┌──────▼─────────┐
                    │       │ Download PDF?  │
                    │       └──┬──────────┬──┘
                    │      Yes │          │ No
                    │   ┌──────▼──────┐   │
                    │   │ ReportLab → │   │
                    │   │ stream PDF  │   │
                    │   └──────┬──────┘   │
                    │          └────┬─────┘
                    └───────────────┤
                                    │
                              ┌─────▼─────┐
                              │    END    │
                              └───────────┘
```

---

## 9. Use Case Diagram

```
                        FLOODSCOPE AI SYSTEM BOUNDARY
   ┌──────────────────────────────────────────────────────────────────┐
   │                                                                  │
   │      ┌──────────────────┐          ┌────────────────────┐        │
   │      │   Register       │          │  View Dashboard    │        │
   │      │   Account        │          │  (KPIs & Charts)   │        │
   │      └────────▲─────────┘          └─────────▲──────────┘        │
   │               │                              │                   │
   │      ┌────────┴─────────┐          ┌─────────┴──────────┐        │
   │      │   Login /        │          │  Upload Satellite  │        │
   │      │   Logout         │          │  or Drone Image    │        │
   │      └────────▲─────────┘          └─────────┬──────────┘        │
   │               │                              │                   │
   │               │                        «include»                 │
   │               │                              │                   │
   │               │                    ┌─────────▼──────────┐        │
   │               │                    │  Run AI Analysis   │◄───────┼──┐
   │               │                    └─────────┬──────────┘        │  │
   │               │                              │                   │  │
   │               │              ┌───────────────┼───────────────┐   │  │
   │               │        «include»        «include»       «extend» │  │
   │               │              │               │               │   │  │
   │               │   ┌──────────▼──────┐ ┌──────▼───────┐ ┌─────▼──┐│  │
   │               │   │ Segment Flooded │ │Grade Severity│ │Compare ││  │
   │               │   │ Region          │ │& Damage Level│ │Before/ ││  │
   │               │   └─────────────────┘ └──────────────┘ │After   ││  │
   │               │                                        └────────┘│  │
   │               │                                                  │  │
   │      ┌────────┴─────────┐          ┌────────────────────┐        │  │
   │      │  View Analysis   │          │  View Heatmap      │        │  │
   │      │  Result          │◄─────────┤  Visualisation     │        │  │
   │      └────────▲─────────┘          └────────────────────┘        │  │
   │               │                                                  │  │
   │      ┌────────┴─────────┐          ┌────────────────────┐        │  │
   │      │  Browse History  │          │  Search / Filter   │        │  │
   │      │  Archive         │◄─────────┤  by Severity       │        │  │
   │      └────────▲─────────┘          └────────────────────┘        │  │
   │               │                                                  │  │
   │      ┌────────┴─────────┐          ┌────────────────────┐        │  │
   │      │  Download PDF    │          │  Delete Analysis   │        │  │
   │      │  Report          │          │  Record            │        │  │
   │      └────────▲─────────┘          └─────────▲──────────┘        │  │
   │               │                              │                   │  │
   └───────────────┼──────────────────────────────┼───────────────────┘  │
                   │                              │                      │
                   └──────────────┬───────────────┘                      │
                                  │                                      │
                          ┌───────┴────────┐                    ┌────────┴─────────┐
                          │                │                    │                  │
                          │   ANALYST /    │                    │   AI ENGINE      │
                          │  DISASTER MGMT │                    │  (System Actor)  │
                          │    OFFICER     │                    │                  │
                          │   (Primary)    │                    │  YOLOv8+OpenCV   │
                          └────────────────┘                    └──────────────────┘
```

**Actors**

| Actor | Type | Responsibilities |
|---|---|---|
| Analyst / Disaster Management Officer | Primary, human | Uploads imagery, reviews assessments, downloads reports, manages archive |
| AI Engine | Secondary, system | Performs segmentation, asset detection, severity grading, artefact rendering |
| Database | Secondary, system | Persists users and analysis records |

---

## 10. Data Flow Diagrams

### 10.1 DFD Level 0 (Context Diagram)

```
                     ┌────────────────────────────┐
                     │                            │
    Login credentials│                            │  Dashboard KPIs
    Satellite image  │                            │  Segmented overlay
    Location, notes  │                            │  Severity + confidence
    Search filters   │      ┌──────────────┐      │  Damage level
   ─────────────────►│      │              │      │─────────────────────►
   ┌────────────┐    │      │      0       │      │      ┌────────────┐
   │            │    │      │  FLOODSCOPE  │      │      │            │
   │  ANALYST   │    │      │  AI SYSTEM   │      │      │  ANALYST   │
   │            │    │      │              │      │      │            │
   └────────────┘    │      └──────────────┘      │      └────────────┘
   ◄─────────────────│                            │◄─────────────────────
    PDF report       │                            │  AI remarks
    History listing  │                            │  Recommendations
    Error messages   │                            │  Emergency priority
                     │                            │  Heatmap & change map
                     └────────────────────────────┘
```

### 10.2 DFD Level 1

```
 ┌─────────┐
 │ ANALYST │
 └────┬────┘
      │ credentials
      ▼
 ┌─────────────────┐    verify        ╔═══════════════════════╗
 │      1.0        │◄────────────────►║  D1  users            ║
 │  AUTHENTICATE   │  hash compare    ╚═══════════════════════╝
 │     USER        │
 └────────┬────────┘
          │ session token
          ▼
 ┌─────────────────┐
 │      2.0        │◄──── image file + location + notes ──── ANALYST
 │  VALIDATE &     │
 │  STORE UPLOAD   │──── raw image ───►╔══════════════════════╗
 └────────┬────────┘                   ║  D2  static/uploads/ ║
          │                            ╚══════════════════════╝
          │ image path
          ▼
 ┌─────────────────┐
 │      3.0        │
 │   PREPROCESS    │  CLAHE on LAB L-channel + bilateral filter
 │     IMAGE       │
 └────────┬────────┘
          │ normalised image
          ▼
 ┌─────────────────┐
 │      4.0        │  Cue A: (B−R)/(B+R) spectral index
 │  SEGMENT WATER  │  Cue B: HSV turbidity gate
 │     REGION      │  Cue C: local texture smoothness
 └────────┬────────┘  → fuse → Otsu → morphology → components
          │
          ├──── probability map ──────┐
          │                           │
          │ binary mask               ▼
          │                  ┌─────────────────┐
          ▼                  │      5.0        │
 ┌─────────────────┐         │ DETECT EXPOSED  │
 │      6.0        │         │     ASSETS      │  YOLOv8n → COCO
 │ EXTRACT FLOOD   │         └────────┬────────┘  overlap vs mask
 │    POLYGONS     │                  │
 └────────┬────────┘                  │ asset list
          │ regions + bboxes           │
          └───────────┬────────────────┘
                      ▼
             ┌─────────────────┐
             │      7.0        │  flooded% → severity band
             │ COMPUTE METRICS │  0.6·ext + 0.25·assets + 0.15·spread
             │ & GRADE SEVERITY│  separability + compactness → confidence
             └────────┬────────┘
                      │ metrics
          ┌───────────┼───────────────┐
          ▼           ▼               ▼
 ┌────────────┐ ┌────────────┐ ┌────────────────┐
 │    8.0     │ │    9.0     │ │     10.0       │
 │  RENDER    │ │  GENERATE  │ │  CHANGE        │
 │ OVERLAY,   │ │  REMARKS & │ │  DETECTION     │
 │ HEATMAP,   │ │  RESPONSE  │ │ (if pre-event  │
 │ MASK       │ │  PLAYBOOK  │ │  image given)  │
 └─────┬──────┘ └─────┬──────┘ └───────┬────────┘
       │              │                │
       │ artefacts    │ text           │ new-water %
       ▼              │                │
 ╔═════════════════╗  │                │
 ║ D3 static/      ║  │                │
 ║    results/     ║  │                │
 ╚═════════════════╝  │                │
       │              │                │
       └──────────────┴────────┬───────┘
                               ▼
                      ┌─────────────────┐
                      │      11.0       │
                      │  PERSIST        │────►╔═══════════════════╗
                      │  ANALYSIS       │     ║  D4  analyses     ║
                      └────────┬────────┘     ╚═══════════════════╝
                               │                       │
                               │ record id             │ query
                               ▼                       ▼
                      ┌─────────────────┐     ┌─────────────────┐
                      │      12.0       │     │      13.0       │
                      │  RENDER RESULT  │     │ DASHBOARD STATS │
                      │  VIEW           │     │ & HISTORY SEARCH│
                      └────────┬────────┘     └────────┬────────┘
                               │                       │
                               ▼                       ▼
                      ┌─────────────────┐          ┌─────────┐
                      │      14.0       │          │ ANALYST │
                      │  GENERATE PDF   │─────────►└─────────┘
                      │  (ReportLab)    │  download
                      └─────────────────┘
```

**Data stores**

| ID | Store | Contents |
|---|---|---|
| D1 | `users` table | Credentials (hashed), profile, role |
| D2 | `static/uploads/` | Original uploaded imagery |
| D3 | `static/results/` | Overlay, heatmap, mask, change map |
| D4 | `analyses` table | Metrics, remarks, recommendations, artefact paths |

---

## 11. Sequence Diagram

### 11.1 Image analysis sequence

```
 Analyst    Browser      Flask       FloodDetector    OpenCV/YOLO      DB       FileStore
    │          │           │               │               │            │           │
    │─upload──►│           │               │               │            │           │
    │  image   │           │               │               │            │           │
    │          │──POST────►│               │               │            │           │
    │          │ /upload   │               │               │            │           │
    │          │           │──validate     │               │            │           │
    │          │           │  extension    │               │            │           │
    │          │           │  & size       │               │            │           │
    │          │           │               │               │            │           │
    │          │           │──secure_filename + uuid prefix─────────────┼──save────►│
    │          │           │               │               │            │           │
    │          │           │──analyze()───►│               │            │           │
    │          │           │               │──imread──────────────────────────read──►│
    │          │           │               │◄────────────────────────────image──────│
    │          │           │               │               │            │           │
    │          │           │               │──CLAHE+bilateral filter───►│           │
    │          │           │               │◄──normalised image─────────│           │
    │          │           │               │               │            │           │
    │          │           │               │──cue A: (B−R)/(B+R)───────►│           │
    │          │           │               │──cue B: HSV turbidity gate►│           │
    │          │           │               │──cue C: local std texture─►│           │
    │          │           │               │◄──P(water) map─────────────│           │
    │          │           │               │               │            │           │
    │          │           │               │──Otsu threshold───────────►│           │
    │          │           │               │──morph open/close─────────►│           │
    │          │           │               │──connectedComponents──────►│           │
    │          │           │               │◄──clean binary mask────────│           │
    │          │           │               │               │            │           │
    │          │           │               │──findContours─────────────►│           │
    │          │           │               │◄──flood polygons + bboxes──│           │
    │          │           │               │               │            │           │
    │          │           │               │──YOLOv8 predict───────────►│           │
    │          │           │               │◄──COCO detections──────────│           │
    │          │           │               │──overlap test vs mask      │           │
    │          │           │               │               │            │           │
    │          │           │               │──classify_severity()       │           │
    │          │           │               │──damage_score()            │           │
    │          │           │               │──confidence()              │           │
    │          │           │               │──build_remarks()           │           │
    │          │           │               │──build_recommendations()   │           │
    │          │           │               │               │            │           │
    │          │           │               │──render overlay/heatmap/mask──imwrite─►│
    │          │           │               │               │            │           │
    │          │           │◄──result dict─│               │            │           │
    │          │           │               │               │            │           │
    │          │           │──save_analysis()──────────────────────────►│           │
    │          │           │◄──analysis_id──────────────────────────────│           │
    │          │           │               │               │            │           │
    │          │◄─302 redirect             │               │            │           │
    │          │  /result/<id>             │               │            │           │
    │          │──GET /result/<id>────────►│               │            │           │
    │          │           │──get_analysis(id, user_id)───────────────►│           │
    │          │           │◄──row (scoped to owner)────────────────────│           │
    │          │◄─rendered HTML────────────│               │            │           │
    │◄─display─│           │               │               │            │           │
    │ result   │           │               │               │            │           │
```

### 11.2 PDF report sequence

```
 Analyst    Browser      Flask         DB      ReportGenerator   FileStore
    │          │           │            │             │              │
    │─click───►│           │            │             │              │
    │ download │           │            │             │              │
    │          │──GET─────►│            │             │              │
    │          │ /report/  │            │             │              │
    │          │  <id>/pdf │            │             │              │
    │          │           │──get_analysis(id,uid)──►│              │
    │          │           │◄──row───────────────────│              │
    │          │           │            │             │              │
    │          │           │──build_report(row)─────►│              │
    │          │           │            │             │──read images►│
    │          │           │            │             │◄──imagery────│
    │          │           │            │             │              │
    │          │           │            │  compose Platypus story:   │
    │          │           │            │  header · severity banner  │
    │          │           │            │  metrics · remarks         │
    │          │           │            │  imagery · change map      │
    │          │           │            │  zone table · playbook     │
    │          │           │            │  sign-off block            │
    │          │           │            │             │              │
    │          │           │◄──BytesIO──│             │              │
    │          │◄─send_file│            │             │              │
    │          │ (attachment)           │             │              │
    │◄─PDF ────│           │            │             │              │
    │ saved    │           │            │             │              │
```

---

## 12. Entity Relationship Diagram

```
   ┌────────────────────────────┐              ┌────────────────────────────────┐
   │          users             │              │          analyses              │
   ├────────────────────────────┤              ├────────────────────────────────┤
   │ PK  id            INTEGER  │              │ PK  id              INTEGER    │
   │ UQ  username      TEXT     │              │ FK  user_id         INTEGER    │
   │ UQ  email         TEXT     │  1        N  │     original_filename TEXT     │
   │     password_hash TEXT     │──────────────│     stored_filename  TEXT      │
   │     full_name     TEXT     │   performs   │     overlay_image    TEXT      │
   │     organisation  TEXT     │              │     heatmap_image    TEXT      │
   │     role          TEXT     │              │     mask_image       TEXT      │
   │     created_at    TEXT     │              │     change_image     TEXT      │
   └────────────────────────────┘              │     before_filename  TEXT      │
                                               │     location         TEXT      │
                                               │     notes            TEXT      │
                                               │     flooded_percent  REAL      │
                                               │     severity         TEXT      │
                                               │     confidence       REAL      │
                                               │     damage_score     REAL      │
                                               │     damage_level     TEXT      │
                                               │     priority         TEXT      │
                                               │     region_count     INTEGER   │
                                               │     submerged_assets INTEGER   │
                                               │     remarks          TEXT      │
                                               │     recommendations  TEXT/JSON │
                                               │     regions_json     TEXT/JSON │
                                               │     assets_json      TEXT/JSON │
                                               │     comparison_json  TEXT/JSON │
                                               │     backend          TEXT      │
                                               │     processing_time  REAL      │
                                               │     created_at       TEXT      │
                                               └────────────────────────────────┘

   Relationship : users (1) ──── performs ────► (N) analyses
   Constraint   : FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
   Indexes      : idx_analyses_user (user_id), idx_analyses_created (created_at DESC)
```

---

## 13. Technologies Used

### 13.1 Backend

| Technology | Version | Purpose |
|---|---|---|
| Python | 3.10+ | Core implementation language |
| Flask | 3.0.3 | Web framework, routing, session management |
| Werkzeug | 3.0.3 | Password hashing, secure filename sanitisation |
| SQLite3 | stdlib | Embedded relational database |

### 13.2 Computer Vision & AI

| Technology | Version | Purpose |
|---|---|---|
| OpenCV | 4.10 | Image processing, segmentation, morphology, rendering |
| NumPy | 1.26 | Array operations, vectorised cue computation |
| Ultralytics YOLOv8 | 8.2 | Object detection and optional instance segmentation |
| PyTorch | 2.3 | Deep learning backend for YOLOv8 |
| Pillow | 10.4 | Image metadata reading for report layout |

### 13.3 Frontend

| Technology | Version | Purpose |
|---|---|---|
| HTML5 | — | Semantic document structure |
| CSS3 | — | Custom-property theming, Grid/Flexbox layout, animation |
| Bootstrap | 5.3.3 | Responsive grid, tabs, utility classes |
| Bootstrap Icons | 1.11.3 | Icon set |
| JavaScript | ES6 | Theme persistence, drag-drop, comparison slider, chart config |
| Chart.js | 4.4.1 | Doughnut, line and bar visualisations |
| Google Fonts | — | Space Grotesk, Inter, JetBrains Mono |

### 13.4 Reporting & tooling

| Technology | Version | Purpose |
|---|---|---|
| ReportLab | 4.2.2 | PDF generation via the Platypus layout engine |
| unittest | stdlib | Test framework |
| Git | — | Version control |

---

## 14. Algorithm

### 14.1 Main algorithm — flood assessment

```
ALGORITHM  FloodAssessment
INPUT      I  : uploaded RGB image
           M  : metadata (location, notes)
           B  : optional pre-event image
OUTPUT     A  : assessment record

BEGIN
  1.  IF  extension(I) ∉ {png,jpg,jpeg,tif,tiff,bmp,webp}
          OR size(I) > 16 MB  THEN
          REJECT and RETURN error
      END IF

  2.  I ← ReadImage(I)
      IF  max(height, width) > 1024  THEN
          I ← Resize(I, longest_edge = 1024)      // bound inference cost
      END IF

  3.  // ---- PREPROCESSING ----
      L,a,b ← SplitLAB(I)
      L'    ← CLAHE(L, clipLimit = 2.0, tile = 8×8)
      I'    ← BilateralFilter(MergeLAB(L',a,b), d=7, σc=60, σs=60)

  4.  // ---- STAGE 1 : WATER SEGMENTATION ----
      IF  fine-tuned YOLOv8-seg weights exist  THEN
          Mask ← Union(YOLOv8seg(I').masks)
          P    ← GaussianBlur(Mask / 255, σ = 6)
      ELSE
          P ← ThreeCueWaterProbability(I')        // see 14.2
          P ← GaussianBlur(P, σ = 3)
          t ← clamp(OtsuThreshold(P·255), 118, 200)
          Mask ← (P·255 ≥ t)
          Mask ← MorphOpen(Mask, ellipse 5×5, ×2)
          Mask ← MorphClose(Mask, ellipse 13×13, ×2)
      END IF

  5.  // ---- NOISE REMOVAL ----
      min_area ← max(140, 0.0018 × H × W)
      FOR EACH connected component c IN Mask DO
          IF area(c) < min_area THEN remove c
      END FOR

  6.  // ---- REGION EXTRACTION ----
      Contours ← FindContours(Mask, EXTERNAL)
      FOR EACH contour c DO
          R ← { bbox      : BoundingRect(c),
                area_px   : ContourArea(c),
                area_pct  : area_px / (H×W) × 100,
                confidence: mean(P inside c) }
          Regions ← Regions ∪ {R}
      END FOR
      Regions ← SortDescending(Regions, area_px)[0 : 12]

  7.  // ---- STAGE 2 : ASSET DETECTION ----
      FOR EACH detection d IN YOLOv8(I') DO
          IF class(d) ∈ {person,bicycle,car,motorcycle,bus,train,truck,boat} THEN
              ov ← |Mask ∩ bbox(d)| / |bbox(d)|
              d.submerged ← (ov ≥ 0.35)
              Assets ← Assets ∪ {d}
          END IF
      END FOR

  8.  // ---- METRICS ----
      flooded_pct ← |Mask| / (H × W) × 100

      severity ←  "Low"       IF  0  ≤ flooded_pct <  8
                  "Moderate"  IF  8  ≤ flooded_pct < 22
                  "High"      IF  22 ≤ flooded_pct < 45
                  "Critical"  IF  flooded_pct ≥ 45

      extent_term ← min(flooded_pct / 55, 1) × 60
      asset_term  ← min(|submerged assets| / 12, 1) × 25
      spread_term ← min(|Regions| / 8, 1) × 15
      damage_score ← min(extent_term + asset_term + spread_term, 100)

      damage_level ← "Minimal"      IF damage_score < 20
                     "Moderate"     IF damage_score < 42
                     "Significant"  IF damage_score < 68
                     "Catastrophic" OTHERWISE

      separability ← mean(|P − 0.5|) × 2
      compactness  ← 1 − min(|Canny(Mask)| / (√|Mask| × 4.2), 1)
      confidence   ← clamp(0.55×separability + 0.45×compactness, 0.42, 0.97) × 100

      priority ← { Low→P4, Moderate→P3, High→P2, Critical→P1 }[severity]

  9.  // ---- VISUAL ARTEFACTS ----
      Overlay ← Blend(I, ColourFill(Mask, severity_colour), α = 0.38)
                + ContourTrace + RankedBoundingBoxes + SeverityBanner
      Heatmap ← Blend(Grayscale(I), ApplyColourMap(P, JET), 0.45 : 0.55)
      Write(Overlay, Heatmap, Mask)

 10.  // ---- OPTIONAL CHANGE DETECTION ----
      IF  B ≠ NULL  THEN
          Mask_b ← Segment(Resize(B, size(I)))
          NewWater ← Mask AND (NOT Mask_b)
          newly_flooded_pct ← |NewWater| / (H×W) × 100
      END IF

 11.  Remarks         ← Compose(severity, flooded_pct, Regions, Assets, damage_level)
      Recommendations ← Playbook[severity] ⊕ AssetSpecificActions(Assets)

 12.  A ← Persist(user_id, M, all metrics, artefact paths)
      RETURN A
END
```

### 14.2 Sub-algorithm — three-cue water probability

```
ALGORITHM  ThreeCueWaterProbability
INPUT      I' : preprocessed BGR image
OUTPUT     P  : per-pixel water probability ∈ [0,1]

BEGIN
  // ---- Cue A : spectral water index ----
  // True-colour imagery has no NIR band, so the normalised blue−red
  // difference substitutes for NDWI. Water absorbs red strongly and
  // reflects blue, so clear water scores high.
  ndwi_rgb ← (B − R) / (B + R + ε)
  cue_A    ← clamp((ndwi_rgb + 0.25) / 0.5, 0, 1)

  // ---- Cue B : turbidity colour gate ----
  // Real floodwater is brown and silt-laden, not blue. Cue A alone misses
  // inundated farmland and streets entirely.
  H,S,V  ← RGBtoHSV(I')
  hue    ← exp(−(H − 22)² / (2 × 26²))       // brown/olive band
  sat    ← clamp((110 − S) / 110, 0, 1)       // muted saturation
  val    ← exp(−(V − 118)² / (2 × 62²))       // mid brightness
  cue_B  ← hue × sat × val

  // ---- Cue C : texture smoothness ----
  // Water is optically flat; vegetation, rooftops and rubble are not.
  // This is the strongest discriminator in true-colour imagery, which is
  // why it carries the highest fusion weight.
  G      ← Grayscale(I')
  μ      ← BoxBlur(G, 11×11)
  σ      ← √(BoxBlur(G², 11×11) − μ²)
  cue_C  ← exp(−σ / 12)

  // ---- Weighted fusion ----
  P ← 0.30·cue_A + 0.25·cue_B + 0.45·cue_C

  // ---- Physical vetoes ----
  P[V > 232] ← P × 0.25      // clouds and bright rooftops are not water
  P[S > 165] ← P × 0.30      // vivid vegetation and painted roofs are not water

  RETURN clamp(P, 0, 1)
END
```

### 14.3 Complexity analysis

Let *N = H × W* be the number of pixels after the 1024-px resize cap.

| Stage | Operation | Complexity |
|---|---|---|
| Preprocessing | CLAHE + bilateral filter | O(N) |
| Cue A | Element-wise channel arithmetic | O(N) |
| Cue B | HSV conversion + Gaussian weighting | O(N) |
| Cue C | Box-blur based local variance (integral image) | O(N) |
| Fusion | Weighted sum | O(N) |
| Otsu | 256-bin histogram scan | O(N + 256) |
| Morphology | Ellipse structuring element, k ≤ 13 | O(N·k²), k constant → O(N) |
| Connected components | Two-pass union-find | O(N·α(N)) ≈ O(N) |
| Contour extraction | Border following | O(N) |
| YOLOv8 inference | Fixed-size CNN forward pass | O(1) w.r.t. N |
| **Total** | | **O(N)** — linear in pixel count |

Because the longest edge is capped at 1024, *N* is bounded above by roughly
10⁶ pixels regardless of upload resolution, giving a **predictable
sub-three-second runtime** on commodity CPU hardware.

---

## 15. Module Description

| Module | File | Responsibility |
|---|---|---|
| **Application / Routing** | `app.py` | HTTP routing, session management, upload validation, error handling. Deliberately thin — contains no domain logic. |
| **CV Engine** | `model/flood_detector.py` | The entire computer vision pipeline: preprocessing, segmentation, asset detection, severity grading, artefact rendering, change detection. |
| **Persistence** | `database/db.py` | Schema definition, connection management, user CRUD, analysis CRUD, dashboard aggregation queries. |
| **Reporting** | `utils/report_generator.py` | ReportLab PDF composition: header, metrics, imagery, zone table, playbook, sign-off. |
| **Presentation** | `templates/*.html` | Jinja2 templates: base layout, login, dashboard, upload, result, history, report, error. |
| **Styling** | `static/css/style.css` | Design tokens, dual-theme system, all component styles. |
| **Client behaviour** | `static/js/main.js` | Theme persistence, sidebar drawer, drag-drop, progress overlay, Chart.js config, comparison slider, depth gauge. |
| **Testing** | `tests/test_pipeline.py` | Unit tests for classifier, damage index, segmentation contract and change detection. |

---

## 16. Testing

### 16.1 Strategy

Testing was carried out at three levels. The CV engine is tested against
**synthetically generated scenes with a known water fraction**, which gives
a ground truth that real imagery cannot provide without manual annotation.

### 16.2 Unit test results — CV engine

| # | Test case | Method | Expected | Result |
|---|---|---|---|---|
| U1 | Severity band boundaries | `classify_severity` at 0, 7.9, 8.0, 21.9, 22.0, 44.9, 45.0, 100 | Correct band at every boundary | **PASS** |
| U2 | Bands contiguous | Upper bound of band *i* equals lower bound of band *i+1* | No gaps in the scale | **PASS** |
| U3 | Damage index bounded | Extreme inputs (99% flood, 30 zones, 50 assets) | 0 ≤ score ≤ 100 | **PASS** |
| U4 | Damage monotonic in extent | Compare score at 5% vs 50% | Higher extent → higher score | **PASS** |
| U5 | Damage levels ordered | Scores 10/30/55/80 | Minimal/Moderate/Significant/Catastrophic | **PASS** |
| U6 | Large flood detected | Synthetic scene, 45% water | Detected > 20%, severity High or Critical | **PASS** |
| U7 | Output contract complete | Verify all 17 required keys present | No missing keys | **PASS** |
| U8 | Artefacts written to disk | Check overlay, heatmap, mask files | All three exist | **PASS** |
| U9 | Confidence in valid range | Any input | 0 ≤ confidence ≤ 100 | **PASS** |
| U10 | Extent monotonic | 12% vs 55% synthetic water | Measured extent rises with actual | **PASS** |
| U11 | Corrupt file rejected | Text file renamed to `.jpg` | Raises `ValueError` | **PASS** |
| U12 | Change detection isolates new water | Before 8%, after 50% | `newly_flooded_pct` > 0, after > before | **PASS** |

**Result: 12/12 passed** (`python -m tests.test_pipeline`)

### 16.3 Integration test results — web application

| # | Test case | Input | Expected | Result |
|---|---|---|---|---|
| I1 | Unauthenticated access blocked | `GET /dashboard` without session | 302 → `/login?next=/dashboard` | **PASS** |
| I2 | Login page renders | `GET /login` | 200, form present | **PASS** |
| I3 | Wrong password rejected | admin / wrong | Error flash, no session | **PASS** |
| I4 | Valid login succeeds | admin / admin123 | 200, dashboard rendered | **PASS** |
| I5 | Upload page renders | `GET /upload` | 200, dropzone present | **PASS** |
| I6 | Full analysis with comparison | POST image + pre-event image | 200, result page, both masks computed | **PASS** |
| I7 | Dashboard populated after analysis | `GET /dashboard` | Charts render with data | **PASS** |
| I8 | History listing | `GET /history` | 200, records listed | **PASS** |
| I9 | History search filter | `GET /history?q=Kuttanad` | Only matching records | **PASS** |
| I10 | Result page renders | `GET /result/1` | 200, all sections present | **PASS** |
| I11 | HTML report renders | `GET /report/1` | 200, printable layout | **PASS** |
| I12 | PDF generated and valid | `GET /report/1/pdf` | 200, `application/pdf`, magic bytes `%PDF` | **PASS** |
| I13 | JSON API returns stats | `GET /api/stats` | Valid JSON with aggregates | **PASS** |
| I14 | 404 for nonexistent record | `GET /result/9999` | 404 error page | **PASS** |

**Result: 14/14 passed**

### 16.4 Security test results

| # | Test case | Attack vector | Mitigation | Result |
|---|---|---|---|---|
| S1 | Insecure Direct Object Reference | User B requests `/result/1` belonging to User A | `WHERE id = ? AND user_id = ?` scoping in the query itself | **404 — BLOCKED** |
| S2 | Path traversal via filename | Upload named `../../etc/passwd.jpg` | `secure_filename()` + UUID prefix | **SANITISED** |
| S3 | Password storage | Inspect `users` table | PBKDF2 hash via `generate_password_hash` | **NO PLAINTEXT** |
| S4 | Open redirect | `/login?next=https://evil.com` | `next` accepted only if it starts with a single `/` | **BLOCKED** |
| S5 | Oversized upload | 20 MB file | `MAX_CONTENT_LENGTH` → 413 handler | **REJECTED** |
| S6 | Malicious file type | `.exe` renamed to `.jpg` | Extension whitelist + `cv2.imread` returns `None` → `ValueError` | **REJECTED** |
| S7 | Filename collision overwrite | Two users upload `image.jpg` | UUID prefix per upload | **NO COLLISION** |
| S8 | SQL injection | `' OR 1=1 --` in search field | Parameterised queries throughout | **NO INJECTION** |

### 16.5 UI / compatibility testing

| Test | Method | Result |
|---|---|---|
| Dark theme rendering | Chromium 1440×960, all pages | **PASS** |
| Light theme rendering | Toggle + reload, all pages | **PASS** |
| Theme persists across reload | `localStorage` check | **PASS** |
| No flash of wrong theme | Inline pre-paint script | **PASS** |
| Responsive — tablet | 768 px viewport | **PASS** — sidebar collapses to drawer |
| Responsive — mobile | 375 px viewport | **PASS** — cards stack, tables scroll |
| Charts follow theme change | Rebuild on toggle | **PASS** |
| Comparison slider | Mouse and touch drag | **PASS** |
| Keyboard focus visible | Tab through all controls | **PASS** |
| Reduced motion respected | `prefers-reduced-motion` | **PASS** |
| Print stylesheet | Print preview of report | **PASS** — nav hidden |

### 16.6 Performance

| Metric | Value |
|---|---|
| Mean analysis time (1024 px, CPU only) | 0.8 – 2.4 s |
| PDF generation time | ~0.6 s |
| Dashboard load (200 records) | < 200 ms |
| Peak memory during inference | ~180 MB (OpenCV path) |
| Concurrent users tested | 5 (Flask dev server) |

---

## 17. Results and Discussion

### 17.1 Observed behaviour

On synthetic scenes with a known water fraction, measured extent tracks
ground truth monotonically and lands within the correct severity band in
every test case. The texture cue proved decisive: disabling it during
development caused dry brown farmland to be misclassified as floodwater,
since its colour signature is nearly identical to turbid water. Local
standard deviation separates the two reliably because floodwater is
optically flat while ploughed or vegetated land is not.

### 17.2 Confidence calibration

The confidence score is deliberately clamped to the range 42–97%. Reporting
either 0% or 100% certainty would be misleading — a purely classical CV
pipeline operating on true-colour imagery cannot be certain, and an
operator who sees "100% confident" will stop verifying. The clamp is an
honesty constraint, not a cosmetic one.

### 17.3 Where the system performs well

- Large contiguous inundation with clear water/land boundaries
- Turbid brown floodwater over farmland and settlements
- Nadir (top-down) captures with consistent illumination
- Before/after pairs, where differencing removes permanent water bodies

### 17.4 Where it degrades

- Cloud cover over the flood plain (optical imagery cannot see through cloud)
- Deep shadow cast by tall buildings, which mimics water's low texture
- Very dark asphalt surfaces, which share water's smoothness and low saturation
- Oblique captures, where perspective distorts the area-percentage relationship

---

## 18. Limitations

1. **Percentage is frame-relative, not absolute.** The system reports the
   share of the *visible frame* under water, not square kilometres. Absolute
   area requires georeferencing metadata (GSD, altitude, or a GeoTIFF
   coordinate reference system), which is not currently parsed.

2. **No depth estimation.** Flood depth is the strongest predictor of
   structural damage, and monocular RGB imagery cannot recover it.

3. **Classical fallback is unsupervised.** Without fine-tuned weights the
   pipeline uses hand-tuned thresholds rather than learned features, so it
   cannot adapt to unusual terrain without manual retuning.

4. **Optical dependence.** Cloud cover — common during the very weather
   events that cause flooding — blocks detection entirely. SAR would solve
   this but requires a different data pipeline.

5. **COCO asset classes only.** The stock detector recognises vehicles,
   boats and people, but not buildings, croplands or infrastructure, which
   limits the granularity of the damage index.

6. **Single-image analysis.** There is no mosaicking, so a district-scale
   assessment requires processing frames individually.

7. **Development server.** Flask's built-in server is single-threaded and
   unsuitable for production load; a WSGI server would be required.

---

## 19. Future Scope

### Near term
1. **Train a dedicated flood segmentation model** on FloodNet or Sen1Floods11
   and drop the weights into `model/weights/` — the architecture already
   supports this with no code change.
2. **Parse GeoTIFF metadata** to convert frame-relative percentages into
   absolute square kilometres.
3. **Interactive map integration** (Leaflet/Folium) to plot assessments
   geographically.
4. **Multi-image batch processing** with a job queue for district-scale runs.

### Medium term
5. **SAR (Sentinel-1) integration** for cloud-penetrating detection during
   active weather events.
6. **Flood depth estimation** via monocular depth networks combined with
   digital elevation models.
7. **Building footprint segmentation** to count affected structures directly
   rather than inferring damage from vehicle counts.
8. **Automated satellite ingestion** from the Sentinel Hub or Bhuvan APIs,
   triggered by rainfall thresholds.
9. **Time-series flood progression** tracking across a sequence of captures
   to model spread rate and forecast the next-affected zone.

### Long term
10. **Mobile application** for field officers to capture and assess on site.
11. **Real-time drone stream processing** with on-board inference.
12. **Integration with NDMA/SDMA dispatch systems** so a P1 grading
    automatically raises an alert.
13. **Economic damage estimation** by joining flood extent with cadastral
    land-value and crop-insurance data.
14. **Multi-hazard extension** to wildfire, landslide and cyclone damage
    using the same architecture.

---

## 20. Conclusion

FloodScope AI demonstrates that a practically useful flood damage assessment
system can be built without exotic sensors, GPU clusters, or expensive
commercial licences. By fusing three complementary computer vision cues —
a spectral water index, a turbidity colour gate, and a texture-smoothness
measure — the system segments floodwater from ordinary true-colour imagery
that NDWI-based methods cannot process at all.

The project's most important design decision was **graceful degradation**:
the application produces a complete, correct result whether or not deep
learning weights are available. This makes it reproducible on any machine
and removes the single largest barrier to a system like this actually being
deployed by a district office.

Equally important is the recognition that **extent is not damage**. By
weighting exposed assets and spatial fragmentation alongside flooded area,
and by excluding permanent water bodies through before/after differencing,
the system reports the figure a damage assessor actually needs rather than
the one that is easiest to compute.

The result reduces per-frame assessment time from 20–45 minutes to under
three seconds, replaces subjective prose with a ranked four-band scale and a
P1–P4 dispatch code, and delivers a formatted PDF report ready for
submission to an emergency operations centre — through a browser interface
that requires no GIS training to operate.

All 12 unit tests, 14 integration tests and 8 security tests pass. The
architecture separates the CV engine from the web layer cleanly enough that
the engine can be tested, replaced, or reused independently — which is what
makes the future scope items above realistic extensions rather than
rewrites.

---

## 21. References

1. McFeeters, S. K. (1996). *The use of the Normalized Difference Water Index
   (NDWI) in the delineation of open water features.* International Journal
   of Remote Sensing, 17(7), 1425–1432.
2. Otsu, N. (1979). *A Threshold Selection Method from Gray-Level Histograms.*
   IEEE Transactions on Systems, Man, and Cybernetics, 9(1), 62–66.
3. Zuiderveld, K. (1994). *Contrast Limited Adaptive Histogram Equalization.*
   Graphics Gems IV, 474–485.
4. Tomasi, C., & Manduchi, R. (1998). *Bilateral filtering for gray and color
   images.* Proceedings of the IEEE ICCV, 839–846.
5. Suzuki, S., & Abe, K. (1985). *Topological structural analysis of digitized
   binary images by border following.* CVGIP, 30(1), 32–46.
6. Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLOv8.*
   https://github.com/ultralytics/ultralytics
7. Rahnemoonfar, M., et al. (2021). *FloodNet: A High Resolution Aerial
   Imagery Dataset for Post Flood Scene Understanding.* IEEE Access, 9.
8. Bonafilia, D., et al. (2020). *Sen1Floods11: A georeferenced dataset to
   train and test deep learning flood algorithms for Sentinel-1.* CVPR
   Workshops.
9. Bradski, G. (2000). *The OpenCV Library.* Dr. Dobb's Journal of Software
   Tools.
10. National Disaster Management Authority, India. *National Disaster
    Management Guidelines: Management of Floods.* NDMA, 2008.
11. Grinberg, M. (2018). *Flask Web Development*, 2nd Edition. O'Reilly Media.

---

*FloodScope AI — Computer Vision & Artificial Intelligence Internship Project*
*Arborvitae.ai*
