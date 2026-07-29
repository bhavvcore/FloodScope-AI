"""
==============================================================================
 FloodScope AI  |  tests/test_pipeline.py
==============================================================================
 Unit tests for the CV engine and the severity classifier.

 Because the segmentation logic lives in model/flood_detector.py rather than
 inside a Flask view, it can be tested directly without starting a server -
 which is exactly why the code was separated that way.

 Run:  python -m tests.test_pipeline      (from the project root)
==============================================================================
"""

import os
import sys
import unittest
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.flood_detector import FloodDetector, SEVERITY_BANDS


def synthetic_scene(flood_fraction=0.35, size=(560, 840)):
    """
    Build a synthetic aerial scene: textured dry terrain on top, a smooth
    turbid water body filling the given fraction from the bottom.

    Synthetic input gives the tests a known ground truth, so we can assert
    that measured extent lands near the value we painted in.
    """
    h, w = size

    # Dry land: textured olive/brown with high-frequency noise
    scene = np.zeros((h, w, 3), dtype=np.uint8)
    scene[:, :] = (58, 96, 84)
    noise = np.random.normal(0, 26, (h, w, 3))
    scene = np.clip(scene.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # Scatter rooftops / field boundaries so the texture cue has something
    # to reject.
    for _ in range(120):
        x, y = np.random.randint(0, w - 30), np.random.randint(0, h - 30)
        cv2.rectangle(scene, (x, y), (x + np.random.randint(8, 28),
                                      y + np.random.randint(8, 28)),
                      tuple(int(v) for v in np.random.randint(70, 190, 3)), -1)

    # Water: smooth, desaturated, muddy brown, almost no texture
    flood_h = int(h * flood_fraction)
    water = np.zeros((flood_h, w, 3), dtype=np.uint8)
    water[:, :] = (118, 122, 116)
    water = cv2.GaussianBlur(water, (0, 0), 5)
    scene[h - flood_h:, :] = water

    return scene


class TestSeverityClassifier(unittest.TestCase):
    """The severity bands must be contiguous, ordered and total-covering."""

    def setUp(self):
        self.det = FloodDetector.__new__(FloodDetector)   # no model loading

    def test_band_boundaries(self):
        cases = [(0.0, "Low"), (7.9, "Low"), (8.0, "Moderate"),
                 (21.9, "Moderate"), (22.0, "High"), (44.9, "High"),
                 (45.0, "Critical"), (100.0, "Critical")]
        for pct, expected in cases:
            with self.subTest(pct=pct):
                self.assertEqual(FloodDetector.classify_severity(pct), expected)

    def test_bands_are_contiguous(self):
        for i in range(len(SEVERITY_BANDS) - 1):
            self.assertEqual(SEVERITY_BANDS[i][1], SEVERITY_BANDS[i + 1][0],
                             "Severity bands must not leave a gap")


class TestDamageScore(unittest.TestCase):
    """The damage index must be bounded and monotonic in flood extent."""

    def test_bounded(self):
        score = FloodDetector._damage_score(
            99.0, [{"area_px": 1}] * 30,
            [{"submerged": True}] * 50)
        self.assertLessEqual(score, 100.0)
        self.assertGreaterEqual(score, 0.0)

    def test_monotonic_in_extent(self):
        low = FloodDetector._damage_score(5.0, [], [])
        high = FloodDetector._damage_score(50.0, [], [])
        self.assertGreater(high, low)

    def test_levels_ordered(self):
        self.assertEqual(FloodDetector._damage_level(10), "Minimal")
        self.assertEqual(FloodDetector._damage_level(30), "Moderate")
        self.assertEqual(FloodDetector._damage_level(55), "Significant")
        self.assertEqual(FloodDetector._damage_level(80), "Catastrophic")


class TestSegmentation(unittest.TestCase):
    """End-to-end run on synthetic scenes with a known water fraction."""

    @classmethod
    def setUpClass(cls):
        cls.det = FloodDetector()
        cls.tmp = tempfile.mkdtemp()

    def _run(self, fraction):
        scene = synthetic_scene(fraction)
        path = os.path.join(self.tmp, f"scene_{int(fraction*100)}.jpg")
        cv2.imwrite(path, scene)
        return self.det.analyze(path, self.tmp, f"t{int(fraction*100)}")

    def test_detects_large_flood(self):
        res = self._run(0.45)
        self.assertGreater(res["flooded_percent"], 20,
                           "A scene that is 45% water should not read as dry")
        self.assertIn(res["severity"], ("High", "Critical"))

    def test_output_contract(self):
        """Every key the UI and the PDF depend on must be present."""
        res = self._run(0.30)
        required = ["flooded_percent", "severity", "confidence", "damage_score",
                    "damage_level", "priority", "region_count", "regions",
                    "assets", "submerged_assets", "remarks", "recommendations",
                    "overlay_image", "heatmap_image", "mask_image", "backend",
                    "processing_time"]
        for key in required:
            self.assertIn(key, res, f"Missing output key: {key}")

    def test_artefacts_written(self):
        res = self._run(0.25)
        for key in ("overlay_image", "heatmap_image", "mask_image"):
            self.assertTrue(os.path.exists(os.path.join(self.tmp, res[key])),
                            f"{key} was not written to disk")

    def test_confidence_in_range(self):
        res = self._run(0.35)
        self.assertGreaterEqual(res["confidence"], 0.0)
        self.assertLessEqual(res["confidence"], 100.0)

    def test_extent_increases_with_water(self):
        small = self._run(0.12)["flooded_percent"]
        large = self._run(0.55)["flooded_percent"]
        self.assertGreater(large, small,
                           "Measured extent must rise with actual water area")

    def test_rejects_corrupt_file(self):
        bad = os.path.join(self.tmp, "notanimage.jpg")
        with open(bad, "w") as fh:
            fh.write("this is not an image")
        with self.assertRaises(ValueError):
            self.det.analyze(bad, self.tmp, "bad")


class TestChangeDetection(unittest.TestCase):
    """Before/after differencing must isolate newly flooded area."""

    @classmethod
    def setUpClass(cls):
        cls.det = FloodDetector()
        cls.tmp = tempfile.mkdtemp()

    def test_new_water_detected(self):
        before = os.path.join(self.tmp, "before.jpg")
        after = os.path.join(self.tmp, "after.jpg")
        cv2.imwrite(before, synthetic_scene(0.08))
        cv2.imwrite(after, synthetic_scene(0.50))

        res = self.det.compare(before, after, self.tmp, "cmp")
        self.assertGreater(res["water_after_pct"], res["water_before_pct"])
        self.assertGreater(res["newly_flooded_pct"], 0)
        self.assertTrue(os.path.exists(
            os.path.join(self.tmp, res["change_image"])))


if __name__ == "__main__":
    unittest.main(verbosity=2)
