import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from app_config import AppConfig
from color_presets import BUILTIN_PALETTES, get_palette
from effect_presets import PRESETS
from hand_geometry import distance, hand_anchor
from handy_eff import EFFECT_REGISTRY, EFFECTS, apply_effect, build_parser
from make_contact_sheet import demo_scene, get_source
from session_store import load_session, save_session


class AppConfigTests(unittest.TestCase):
    def test_defaults_are_valid(self):
        config = AppConfig()
        self.assertGreater(config.camera_index, -1)
        self.assertGreater(config.frame_width, 0)
        self.assertGreater(config.frame_height, 0)
        self.assertGreater(config.effect_work_resolution, 0)


class HandGeometryTests(unittest.TestCase):
    def test_distance(self):
        a = SimpleNamespace(x=0.0, y=0.0)
        b = SimpleNamespace(x=3.0, y=4.0)
        self.assertAlmostEqual(distance(a, b), 5.0)

    def test_hand_anchor_uses_expected_landmarks(self):
        landmarks = [SimpleNamespace(x=0.0, y=0.0) for _ in range(21)]
        landmarks[0] = SimpleNamespace(x=0.0, y=0.0)
        landmarks[5] = SimpleNamespace(x=3.0, y=4.0)
        landmarks[8] = SimpleNamespace(x=6.0, y=8.0)
        landmarks[4] = SimpleNamespace(x=9.0, y=12.0)

        index_tip, thumb_tip, span = hand_anchor(landmarks)

        self.assertIs(index_tip, landmarks[8])
        self.assertIs(thumb_tip, landmarks[4])
        self.assertGreater(span, 4.99)


class EffectTests(unittest.TestCase):
    def setUp(self):
        yy, xx = np.mgrid[0:40, 0:60]
        base = np.zeros((40, 60, 3), dtype=np.uint8)
        base[..., 0] = xx * 3
        base[..., 1] = yy * 5
        base[..., 2] = 100
        self.patch = base

    def test_effect_registry_is_not_empty(self):
        self.assertGreater(len(EFFECTS), 0)
        self.assertEqual(len(EFFECT_REGISTRY), len(EFFECTS))

    def test_every_effect_returns_matching_bgr_image(self):
        for name, effect in EFFECTS:
            with self.subTest(effect=name):
                result = apply_effect(effect, self.patch)
                self.assertEqual(result.shape, self.patch.shape)
                self.assertEqual(result.dtype, np.uint8)

    def test_named_palettes_exist(self):
        self.assertIn("default", BUILTIN_PALETTES)
        self.assertIn("sunset", BUILTIN_PALETTES)
        self.assertIn("ocean", BUILTIN_PALETTES)
        self.assertIn("comic", get_palette("ocean"))


class ContactSheetTests(unittest.TestCase):
    def test_demo_scene_has_expected_shape(self):
        scene = demo_scene(320, 240)
        self.assertEqual(scene.shape, (240, 320, 3))
        self.assertEqual(scene.dtype, np.uint8)

    def test_missing_image_falls_back_to_demo_scene(self):
        scene = get_source("missing-test-image.jpg")
        self.assertEqual(scene.shape, demo_scene().shape)


class PresetAndSessionTests(unittest.TestCase):
    def test_presets_reference_valid_effects(self):
        effect_names = {name for name, _ in EFFECTS}
        for preset_name, effect_name, strength in PRESETS:
            with self.subTest(preset=preset_name):
                self.assertIn(effect_name, effect_names)
                self.assertGreaterEqual(strength, 0.0)
                self.assertLessEqual(strength, 1.0)

    def test_session_round_trip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "session.json")
            payload = {"effect": "comic", "strength": 0.75, "palette": "ocean"}
            save_session(path, payload)
            loaded = load_session(path)
            self.assertEqual(loaded, payload)

    def test_session_rejects_non_object_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "bad.json")
            with open(path, "w", encoding="utf-8") as f:
                f.write("[1, 2, 3]")
            with self.assertRaises(ValueError):
                load_session(path)

    def test_cli_parser_defaults(self):
        args = build_parser().parse_args([])
        self.assertEqual(args.camera, 0)
        self.assertEqual(args.width, 960)
        self.assertEqual(args.height, 540)
        self.assertEqual(args.palette, "default")

    def test_effects_handle_odd_dimensions(self):
        odd_patch = np.full((37, 53, 3), 128, dtype=np.uint8)
        for name, effect in EFFECTS:
            with self.subTest(effect=name):
                result = apply_effect(effect, odd_patch)
                self.assertEqual(result.shape, odd_patch.shape)
                self.assertEqual(result.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
