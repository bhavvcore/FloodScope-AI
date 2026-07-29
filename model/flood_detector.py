"""
==============================================================================
 FloodScope AI  |  model/flood_detector.py
==============================================================================
 Core Computer Vision engine for flood extent segmentation and severity
 grading from satellite / aerial / drone imagery.

 The engine runs a TWO-STAGE hybrid pipeline:

   Stage 1 - WATER SEGMENTATION (pixel level)
       Produces a per-pixel probability map of standing water.
       * Primary path : a YOLOv8-seg model fine-tuned on flood imagery
                        (drop weights into model/weights/flood_yolov8_seg.pt)
       * Fallback path: a deterministic multi-cue OpenCV pipeline that fuses
                        a spectral water index, HSV colour gating and a
                        texture-smoothness cue. This keeps the application
                        fully functional with zero downloads, which is what
                        makes the project reproducible on any machine.

   Stage 2 - EXPOSED ASSET DETECTION (object level)
       A stock YOLOv8 detector locates vehicles, boats, people and other
       COCO assets. Any asset whose footprint overlaps the water mask is
       flagged as "submerged/at-risk" and feeds the damage score.
       COCO has no "flood" class, so we deliberately use YOLO for what it is
       genuinely good at rather than pretending otherwise.

 The two stages are fused into: flooded area %, confidence, severity class,
 damage score, emergency priority, remarks and response recommendations.

 Author : AI/CV Intern - Arborvitae.ai
==============================================================================
"""

import os
import cv2
import numpy as np
from datetime import datetime

# ---------------------------------------------------------------------------
# Optional dependency: ultralytics (YOLOv8).
# The app must never crash if it is missing - it simply drops to the
# classical CV path. This "graceful degradation" is intentional.
# ---------------------------------------------------------------------------
try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except Exception:                                    # pragma: no cover
    ULTRALYTICS_AVAILABLE = False


# ---------------------------------------------------------------------------
# Tunable constants  (kept at module level so they are easy to justify/defend
# in a viva and easy to re-tune without hunting through the code)
# ---------------------------------------------------------------------------

# Severity thresholds expressed as % of the frame covered by water.
SEVERITY_BANDS = [
    (0.0,  8.0,  "Low"),
    (8.0,  22.0, "Moderate"),
    (22.0, 45.0, "High"),
    (45.0, 100.1, "Critical"),
]

# BGR colours for each severity class (OpenCV uses BGR, not RGB).
SEVERITY_BGR = {
    "Low":      (196, 214, 53),    # signal teal
    "Moderate": (78, 193, 242),    # amber
    "High":     (62, 115, 242),    # orange
    "Critical": (90, 66, 232),     # crimson
}

# Emergency priority mapping (what the control room actually acts on).
PRIORITY_MAP = {
    "Low":      "P4 - Monitor",
    "Moderate": "P3 - Elevated",
    "High":     "P2 - Urgent",
    "Critical": "P1 - Immediate",
}

# COCO classes that represent assets worth counting in a flood scene.
ASSET_CLASSES = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus",
    6: "train", 7: "truck", 8: "boat",
}

# Longest edge the image is resized to before processing. Keeps inference
# time predictable and memory bounded regardless of upload resolution.
MAX_EDGE = 1024


class FloodDetector:
    """
    Encapsulates the whole inference pipeline.

    A single instance is created once at Flask start-up and reused for every
    request, so model weights are loaded exactly once (loading a YOLO model
    per request would add seconds of latency to each upload).
    """

    def __init__(self, weights_dir=None, conf_threshold=0.35):
        self.conf_threshold = conf_threshold
        self.weights_dir = weights_dir or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "weights"
        )
        self.seg_model = None       # flood-specific segmentation model
        self.det_model = None       # generic asset detector
        self.backend = "opencv-hybrid"
        self._load_models()

    # ------------------------------------------------------------------ #
    #  MODEL LOADING
    # ------------------------------------------------------------------ #
    def _load_models(self):
        """Attempt to load YOLO weights; fall back silently if unavailable."""
        if not ULTRALYTICS_AVAILABLE:
            print("[FloodDetector] ultralytics not installed "
                  "-> using OpenCV hybrid pipeline.")
            return

        # 1) Custom flood segmentation weights (if the intern/user trained one)
        custom = os.path.join(self.weights_dir, "flood_yolov8_seg.pt")
        if os.path.exists(custom):
            try:
                self.seg_model = YOLO(custom)
                self.backend = "yolov8-seg (fine-tuned)"
                print(f"[FloodDetector] Loaded flood segmentation model: {custom}")
            except Exception as exc:                 # pragma: no cover
                print(f"[FloodDetector] Failed to load {custom}: {exc}")

        # 2) Stock detector for exposed-asset counting.
        #    'yolov8n.pt' auto-downloads on first use if there is internet;
        #    if that fails we simply skip asset detection.
        try:
            stock = os.path.join(self.weights_dir, "yolov8n.pt")
            self.det_model = YOLO(stock if os.path.exists(stock) else "yolov8n.pt")
            if self.backend == "opencv-hybrid":
                self.backend = "opencv-hybrid + yolov8n (assets)"
            print("[FloodDetector] Asset detector ready.")
        except Exception as exc:                     # pragma: no cover
            print(f"[FloodDetector] Asset detector unavailable ({exc}). "
                  "Continuing without it.")

    # ------------------------------------------------------------------ #
    #  IMAGE I/O HELPERS
    # ------------------------------------------------------------------ #
    @staticmethod
    def _read_and_resize(path):
        """Load an image from disk and cap its longest edge at MAX_EDGE."""
        image = cv2.imread(path)
        if image is None:
            raise ValueError(f"Unreadable or corrupt image file: {path}")

        h, w = image.shape[:2]
        scale = MAX_EDGE / float(max(h, w))
        if scale < 1.0:
            image = cv2.resize(image, (int(w * scale), int(h * scale)),
                               interpolation=cv2.INTER_AREA)
        return image

    @staticmethod
    def _preprocess(image):
        """
        Illumination normalisation.

        Satellite tiles vary wildly in exposure and haze. We equalise the
        L channel in LAB space with CLAHE so that colour thresholds behave
        consistently across a bright noon capture and an overcast one.
        A light bilateral filter then removes sensor noise while preserving
        the shoreline edges we care about.
        """
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab = cv2.merge([clahe.apply(l), a, b])
        balanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return cv2.bilateralFilter(balanced, d=7, sigmaColor=60, sigmaSpace=60)

    # ------------------------------------------------------------------ #
    #  STAGE 1a - CLASSICAL WATER SEGMENTATION
    # ------------------------------------------------------------------ #
    def _water_probability_opencv(self, image):
        """
        Fuse three independent cues into one 0..1 water probability map.

        Cue A - Spectral water index
            True-colour imagery has no NIR band, so we use a normalised
            difference of the blue and red channels:  (B - R) / (B + R).
            Water absorbs red strongly and reflects blue, so clear water
            scores high. This is the RGB analogue of NDWI.

        Cue B - Turbid-water colour gate
            Real floodwater is rarely blue; it is brown, silt-laden and
            desaturated. We gate HSV for low-saturation / mid-value pixels
            in the brown-grey hue band, which catches inundated farmland
            and streets that Cue A misses entirely.

        Cue C - Texture smoothness
            Water is optically flat. The local standard deviation of the
            grey image is near zero on water and high on vegetation,
            rooftops and rubble. We invert it into a smoothness score,
            which is what separates a flooded field from a dry brown one.

        The weighted sum is deliberately biased toward Cue C, because
        texture is the most reliable discriminator in true-colour imagery.
        """
        img = image.astype(np.float32)
        B, G, R = img[:, :, 0], img[:, :, 1], img[:, :, 2]

        # ---- Cue A : (B - R) / (B + R), rescaled from [-1,1] to [0,1] ----
        denom = (B + R) + 1e-6
        ndwi = (B - R) / denom
        cue_a = np.clip((ndwi + 0.25) / 0.5, 0, 1)

        # ---- Cue B : turbid / muddy water colour gate --------------------
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        H, S, V = hsv[:, :, 0].astype(np.float32), \
                  hsv[:, :, 1].astype(np.float32), \
                  hsv[:, :, 2].astype(np.float32)
        # Brown/olive/grey hues, muted saturation, mid brightness.
        muddy_hue = np.exp(-((H - 22.0) ** 2) / (2 * 26.0 ** 2))
        low_sat = np.clip((110.0 - S) / 110.0, 0, 1)
        mid_val = np.exp(-((V - 118.0) ** 2) / (2 * 62.0 ** 2))
        cue_b = muddy_hue * low_sat * mid_val

        # ---- Cue C : local texture smoothness ----------------------------
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        mean = cv2.blur(grey, (11, 11))
        sq_mean = cv2.blur(grey * grey, (11, 11))
        variance = np.clip(sq_mean - mean * mean, 0, None)
        std = np.sqrt(variance)
        cue_c = np.exp(-std / 12.0)          # 1.0 = perfectly flat

        # ---- Weighted fusion ---------------------------------------------
        prob = 0.30 * cue_a + 0.25 * cue_b + 0.45 * cue_c

        # Hard vetoes: very bright (clouds/roofs) or very saturated
        # (vivid vegetation, painted roofs) pixels cannot be water.
        prob[V > 232] *= 0.25
        prob[S > 165] *= 0.30

        prob = cv2.GaussianBlur(prob, (0, 0), sigmaX=3)
        return np.clip(prob, 0, 1).astype(np.float32)

    @staticmethod
    def _binarise(prob):
        """
        Convert the probability map into a clean binary mask.

        Otsu picks the threshold adaptively instead of us hard-coding one,
        but we clamp it into a sane band so an image with no water at all
        does not get half of it labelled as flood. Morphological opening
        then closing removes speckle and seals internal holes.
        """
        u8 = (prob * 255).astype(np.uint8)
        otsu_t, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh = int(np.clip(otsu_t, 118, 200))

        mask = (u8 >= thresh).astype(np.uint8) * 255
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=2)
        return mask

    @staticmethod
    def _drop_small_blobs(mask, min_area_ratio=0.0018):
        """
        Remove connected components too small to be a real flood polygon.
        Threshold is relative to frame area so it scales with resolution.
        """
        total = mask.shape[0] * mask.shape[1]
        min_area = max(140, int(total * min_area_ratio))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            (mask > 0).astype(np.uint8), connectivity=8)

        cleaned = np.zeros_like(mask)
        for i in range(1, n):                       # 0 is background
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                cleaned[labels == i] = 255
        return cleaned

    # ------------------------------------------------------------------ #
    #  STAGE 1b - YOLOv8 SEGMENTATION PATH
    # ------------------------------------------------------------------ #
    def _water_mask_yolo(self, image):
        """
        Run the fine-tuned segmentation model and union all predicted
        instance masks into a single water mask. Returns (mask, confidence)
        or (None, 0.0) if the model is absent or predicts nothing.
        """
        if self.seg_model is None:
            return None, 0.0

        results = self.seg_model.predict(
            image, conf=self.conf_threshold, verbose=False)
        if not results:
            return None, 0.0

        r = results[0]
        if r.masks is None or len(r.masks.data) == 0:
            return None, 0.0

        h, w = image.shape[:2]
        union = np.zeros((h, w), dtype=np.uint8)
        for m in r.masks.data.cpu().numpy():
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            union[m > 0.5] = 255

        confs = r.boxes.conf.cpu().numpy() if r.boxes is not None else []
        mean_conf = float(np.mean(confs)) if len(confs) else 0.75
        return union, mean_conf

    # ------------------------------------------------------------------ #
    #  STAGE 2 - EXPOSED ASSET DETECTION
    # ------------------------------------------------------------------ #
    def _detect_assets(self, image, water_mask):
        """
        Detect COCO assets and label each one as submerged or safe based on
        how much of its bounding box sits inside the water mask.
        """
        if self.det_model is None:
            return []

        try:
            results = self.det_model.predict(
                image, conf=0.30, verbose=False)
        except Exception:                            # pragma: no cover
            return []

        assets = []
        if not results or results[0].boxes is None:
            return assets

        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            if cls_id not in ASSET_CLASSES:
                continue

            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            x1, y1 = max(0, x1), max(0, y1)
            x2 = min(water_mask.shape[1] - 1, x2)
            y2 = min(water_mask.shape[0] - 1, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            patch = water_mask[y1:y2, x1:x2]
            overlap = float(np.count_nonzero(patch)) / patch.size

            assets.append({
                "label": ASSET_CLASSES[cls_id],
                "confidence": round(float(box.conf[0]), 3),
                "bbox": [x1, y1, x2, y2],
                "water_overlap": round(overlap, 3),
                "submerged": overlap >= 0.35,
            })
        return assets

    # ------------------------------------------------------------------ #
    #  REGION EXTRACTION
    # ------------------------------------------------------------------ #
    @staticmethod
    def _extract_regions(mask, prob, max_regions=12):
        """
        Turn the binary mask into a ranked list of flood polygons, each with
        its own bounding box and a per-region confidence taken as the mean
        probability inside that region.
        """
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        frame_area = mask.shape[0] * mask.shape[1]

        regions = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < 1:
                continue
            x, y, w, h = cv2.boundingRect(c)

            blob = np.zeros(mask.shape, dtype=np.uint8)
            cv2.drawContours(blob, [c], -1, 255, thickness=cv2.FILLED)
            region_conf = float(prob[blob > 0].mean()) if np.any(blob) else 0.0

            regions.append({
                "bbox": [int(x), int(y), int(x + w), int(y + h)],
                "area_px": int(area),
                "area_pct": round(area / frame_area * 100, 2),
                "confidence": round(region_conf, 3),
                "contour": c,
            })

        regions.sort(key=lambda r: r["area_px"], reverse=True)
        return regions[:max_regions]

    # ------------------------------------------------------------------ #
    #  SCORING & CLASSIFICATION
    # ------------------------------------------------------------------ #
    @staticmethod
    def classify_severity(flooded_pct):
        """Map flooded-area percentage onto the four-band severity scale."""
        for low, high, label in SEVERITY_BANDS:
            if low <= flooded_pct < high:
                return label
        return "Critical"

    @staticmethod
    def _damage_score(flooded_pct, regions, assets):
        """
        Composite 0-100 damage index.

        Extent alone is a poor proxy for damage: 30% of an empty river basin
        is far less costly than 15% of a dense settlement. So we combine

            60%  flooded extent          (how much is under water)
            25%  exposed assets          (what is under water)
            15%  fragmentation           (how scattered the flooding is,
                                          which drives response complexity)
        """
        extent = min(flooded_pct / 55.0, 1.0) * 60.0

        submerged = sum(1 for a in assets if a["submerged"])
        asset_term = min(submerged / 12.0, 1.0) * 25.0

        spread = min(len(regions) / 8.0, 1.0) * 15.0

        return round(min(extent + asset_term + spread, 100.0), 1)

    @staticmethod
    def _damage_level(score):
        """Human-readable damage band derived from the composite score."""
        if score < 20:
            return "Minimal"
        if score < 42:
            return "Moderate"
        if score < 68:
            return "Significant"
        return "Catastrophic"

    @staticmethod
    def _overall_confidence(prob, mask, backend, model_conf):
        """
        Confidence in the segmentation itself, built from two signals:

        * Separability - how decisively pixels fall on either side of the
          decision boundary. A map full of 0.5s means the model is unsure.
        * Boundary crispness - a real shoreline is a compact, smooth edge.
          A noisy, fragmented edge suggests the mask is chasing texture.

        When a trained YOLO model produced the mask, its own confidence is
        blended in and weighted heavily.
        """
        p = prob.flatten()
        separability = float(np.mean(np.abs(p - 0.5)) * 2)      # 0..1

        edges = cv2.Canny(mask, 60, 160)
        edge_px = float(np.count_nonzero(edges))
        area_px = float(np.count_nonzero(mask)) + 1.0
        compactness = 1.0 - min(edge_px / (area_px ** 0.5 * 4.2 + 1e-6), 1.0)

        base = 0.55 * separability + 0.45 * compactness
        if "yolov8-seg" in backend and model_conf > 0:
            base = 0.35 * base + 0.65 * model_conf

        # Clamp into a believable band - never report 0% or 100% certainty.
        return round(float(np.clip(base, 0.42, 0.97)) * 100, 1)

    # ------------------------------------------------------------------ #
    #  VISUALISATION
    # ------------------------------------------------------------------ #
    @staticmethod
    def render_overlay(image, mask, regions, severity):
        """
        Produce the annotated result image: a tinted flood mask, a traced
        shoreline, and a labelled bounding box per major flood polygon.
        """
        out = image.copy()
        colour = SEVERITY_BGR.get(severity, (196, 214, 53))

        # Semi-transparent fill over water.
        tint = np.zeros_like(out)
        tint[mask > 0] = colour
        out = cv2.addWeighted(out, 1.0, tint, 0.38, 0)

        # Shoreline trace.
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, colour, 2)

        # Ranked bounding boxes with labels.
        for i, r in enumerate(regions[:6], start=1):
            x1, y1, x2, y2 = r["bbox"]
            cv2.rectangle(out, (x1, y1), (x2, y2), colour, 2)

            label = f"Z{i}  {r['area_pct']:.1f}%  {r['confidence']*100:.0f}%"
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(out, (x1, max(0, y1 - th - 9)),
                          (x1 + tw + 10, y1), colour, -1)
            cv2.putText(out, label, (x1 + 5, max(11, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1,
                        cv2.LINE_AA)

        # Severity banner, top-left.
        banner = f"SEVERITY: {severity.upper()}"
        (bw, bh), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_DUPLEX, 0.7, 2)
        cv2.rectangle(out, (0, 0), (bw + 24, bh + 20), colour, -1)
        cv2.putText(out, banner, (12, bh + 8),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
        return out

    @staticmethod
    def render_heatmap(image, prob):
        """
        Inundation-intensity heatmap. The probability map is colour-mapped
        with JET and blended over a desaturated base so the operator can see
        which zones are confidently flooded versus marginal.
        """
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        base = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
        hm = cv2.applyColorMap((prob * 255).astype(np.uint8), cv2.COLORMAP_JET)
        return cv2.addWeighted(base, 0.45, hm, 0.55, 0)

    # ------------------------------------------------------------------ #
    #  NARRATIVE OUTPUT
    # ------------------------------------------------------------------ #
    @staticmethod
    def build_remarks(severity, flooded_pct, regions, assets, damage_level):
        """Compose the plain-language AI remark shown on the result page."""
        submerged = sum(1 for a in assets if a["submerged"])
        zone_word = "zone" if len(regions) == 1 else "zones"

        head = {
            "Low": (f"Limited inundation detected across {flooded_pct:.1f}% of the "
                    f"observed frame. Water is confined to {len(regions)} {zone_word} "
                    f"and is consistent with localised waterlogging rather than "
                    f"widespread flooding."),
            "Moderate": (f"Moderate flooding covers {flooded_pct:.1f}% of the frame "
                         f"across {len(regions)} {zone_word}. Low-lying access routes "
                         f"are likely affected and the situation warrants active "
                         f"monitoring."),
            "High": (f"Extensive flooding identified over {flooded_pct:.1f}% of the "
                     f"frame spanning {len(regions)} {zone_word}. Contiguous water "
                     f"bodies indicate breached drainage or river overflow with "
                     f"probable structural exposure."),
            "Critical": (f"Severe, widespread inundation covering {flooded_pct:.1f}% "
                         f"of the frame across {len(regions)} {zone_word}. The scene "
                         f"is consistent with major embankment failure or sustained "
                         f"extreme rainfall."),
        }[severity]

        if submerged:
            head += (f" Object detection flags {submerged} asset(s) "
                     f"within the inundated footprint.")

        head += f" Composite damage assessment: {damage_level}."
        return head

    @staticmethod
    def build_recommendations(severity, assets):
        """
        Response playbook keyed to severity. Written as concrete actions an
        operations desk can dispatch, not generic safety advice.
        """
        playbook = {
            "Low": [
                "Maintain routine satellite revisit; no field deployment required.",
                "Notify municipal drainage cell to clear affected storm inlets.",
                "Issue advisory to local traffic control for waterlogged stretches.",
                "Re-image the area in 12 hours to confirm recession.",
            ],
            "Moderate": [
                "Place the nearest NDRF/SDRF section on standby alert.",
                "Pre-position 2-3 rescue boats and pump sets at the ward office.",
                "Open one relief shelter and stock 48 hours of dry rations.",
                "Broadcast SMS advisories to residents in low-lying wards.",
                "Reduce satellite revisit interval to 6 hours.",
            ],
            "High": [
                "Deploy rescue teams immediately to the largest inundation zone.",
                "Begin phased evacuation of ground-floor and low-lying residences.",
                "Establish a medical post and 3+ relief camps outside the flood line.",
                "Isolate electrical feeders serving submerged sectors.",
                "Request aerial reconnaissance for zones obscured by cloud cover.",
                "Activate the district Emergency Operations Centre.",
            ],
            "Critical": [
                "Declare a disaster emergency and activate the State EOC.",
                "Order full evacuation of all identified inundation zones.",
                "Request military/NDRF air support for stranded-population extraction.",
                "Airdrop supplies to zones with no viable ground access.",
                "Shut down electricity and gas distribution across the flood footprint.",
                "Stand up mass-casualty triage and a missing-persons registry.",
                "Assess upstream dam and embankment integrity as a priority task.",
            ],
        }
        recs = list(playbook[severity])

        submerged = [a for a in assets if a["submerged"]]
        if any(a["label"] == "person" for a in submerged):
            recs.insert(0, "PERSONS DETECTED IN WATER - dispatch swift-water "
                           "rescue as the immediate first action.")
        if any(a["label"] in ("car", "truck", "bus") for a in submerged):
            recs.append("Coordinate vehicle recovery and close submerged "
                        "carriageways to through traffic.")
        return recs

    # ------------------------------------------------------------------ #
    #  PUBLIC ENTRY POINT
    # ------------------------------------------------------------------ #
    def analyze(self, image_path, result_dir, stem):
        """
        Run the full pipeline on one image.

        Args:
            image_path : path to the uploaded image
            result_dir : directory where annotated outputs are written
            stem       : filename stem used for the generated artefacts

        Returns:
            dict with every metric and artefact path the UI/report needs.
        """
        started = datetime.now()

        image = self._read_and_resize(image_path)
        prepped = self._preprocess(image)

        # ---- Stage 1: water segmentation --------------------------------
        mask, model_conf = self._water_mask_yolo(prepped)
        if mask is None:
            prob = self._water_probability_opencv(prepped)
            mask = self._binarise(prob)
            model_conf = 0.0
        else:
            # Derive a smooth probability map from the YOLO mask so the
            # heatmap and confidence maths work identically on both paths.
            prob = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 6)

        mask = self._drop_small_blobs(mask)

        # ---- Metrics ----------------------------------------------------
        total_px = mask.shape[0] * mask.shape[1]
        flooded_px = int(np.count_nonzero(mask))
        flooded_pct = round(flooded_px / total_px * 100, 2)

        regions = self._extract_regions(mask, prob)
        assets = self._detect_assets(prepped, mask)

        severity = self.classify_severity(flooded_pct)
        confidence = self._overall_confidence(prob, mask, self.backend, model_conf)
        damage_score = self._damage_score(flooded_pct, regions, assets)
        damage_level = self._damage_level(damage_score)

        # ---- Visual artefacts -------------------------------------------
        os.makedirs(result_dir, exist_ok=True)
        overlay_name = f"{stem}_overlay.jpg"
        heatmap_name = f"{stem}_heatmap.jpg"
        mask_name = f"{stem}_mask.jpg"

        cv2.imwrite(os.path.join(result_dir, overlay_name),
                    self.render_overlay(image, mask, regions, severity),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(os.path.join(result_dir, heatmap_name),
                    self.render_heatmap(image, prob),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(os.path.join(result_dir, mask_name), mask)

        elapsed = (datetime.now() - started).total_seconds()

        # Strip the raw contour arrays - they are not JSON serialisable.
        for r in regions:
            r.pop("contour", None)

        return {
            "flooded_percent": flooded_pct,
            "severity": severity,
            "confidence": confidence,
            "damage_score": damage_score,
            "damage_level": damage_level,
            "priority": PRIORITY_MAP[severity],
            "region_count": len(regions),
            "regions": regions,
            "assets": assets,
            "submerged_assets": sum(1 for a in assets if a["submerged"]),
            "remarks": self.build_remarks(
                severity, flooded_pct, regions, assets, damage_level),
            "recommendations": self.build_recommendations(severity, assets),
            "overlay_image": overlay_name,
            "heatmap_image": heatmap_name,
            "mask_image": mask_name,
            "backend": self.backend,
            "processing_time": round(elapsed, 2),
            "image_width": int(image.shape[1]),
            "image_height": int(image.shape[0]),
        }

    # ------------------------------------------------------------------ #
    #  BONUS - BEFORE / AFTER CHANGE DETECTION
    # ------------------------------------------------------------------ #
    def compare(self, before_path, after_path, result_dir, stem):
        """
        Quantify newly inundated area between a pre-event and post-event
        image of the same location.

        Both frames are segmented independently, then aligned to a common
        size and differenced. Pixels that are water in 'after' but not in
        'before' constitute the newly flooded area - which is the number a
        damage assessor actually reports, since permanent rivers and lakes
        must not be counted as flood damage.
        """
        before = self._read_and_resize(before_path)
        after = self._read_and_resize(after_path)

        # Align 'before' to 'after' geometry.
        h, w = after.shape[:2]
        before = cv2.resize(before, (w, h), interpolation=cv2.INTER_AREA)

        m_before = self._drop_small_blobs(
            self._binarise(self._water_probability_opencv(self._preprocess(before))))
        prob_after = self._water_probability_opencv(self._preprocess(after))
        m_after = self._drop_small_blobs(self._binarise(prob_after))

        # New water = after AND NOT before.
        new_water = cv2.bitwise_and(m_after, cv2.bitwise_not(m_before))
        new_water = self._drop_small_blobs(new_water)

        total = h * w
        pct_before = round(np.count_nonzero(m_before) / total * 100, 2)
        pct_after = round(np.count_nonzero(m_after) / total * 100, 2)
        pct_new = round(np.count_nonzero(new_water) / total * 100, 2)

        # Render the change map: existing water in blue, new flooding in red.
        change = after.copy()
        tint = np.zeros_like(change)
        tint[m_before > 0] = (200, 140, 60)      # steady-state water
        tint[new_water > 0] = (90, 66, 232)      # newly flooded
        change = cv2.addWeighted(change, 1.0, tint, 0.45, 0)

        os.makedirs(result_dir, exist_ok=True)
        change_name = f"{stem}_change.jpg"
        cv2.imwrite(os.path.join(result_dir, change_name), change,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])

        return {
            "water_before_pct": pct_before,
            "water_after_pct": pct_after,
            "newly_flooded_pct": pct_new,
            "change_image": change_name,
            "severity": self.classify_severity(pct_new),
        }
