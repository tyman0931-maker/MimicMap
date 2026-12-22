import struct
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from mimicmap.engine import Engine
from mimicmap.headzero import HeadZero
from mimicmap.hybrid import HybridDiagnosticSource, HybridFusionSource, parse_openseeface_packet
from mimicmap.runtime_paths import app_resource_dir


ROOT = Path(__file__).resolve().parents[1]


class ProfileTests(unittest.TestCase):
    def test_source_resources(self):
        for name in ('profile.json', 'feather.ico', 'face_landmarker.task'):
            self.assertTrue((app_resource_dir() / name).is_file(), name)

    def test_asymmetric_brows_across_profiles(self):
        for profile in ('profile.json', 'profile_rei.json', 'profile_vts.json'):
            prefix = 'MM_' if profile == 'profile_vts.json' else ''
            for up, down in (('Left', 'Right'), ('Right', 'Left')):
                with self.subTest(profile=profile, up=up):
                    engine = Engine.from_file(ROOT / profile)
                    result = engine.run({'browOuterUp' + up: 0.8, 'browDown' + down: 0.6},
                                        sensitivities={'brows': 25})
                    self.assertAlmostEqual(result[prefix + 'BrowOuterUp' + up], 0.4)
                    self.assertAlmostEqual(result[prefix + 'BrowDown' + down], 0.3)
                    self.assertEqual(result[prefix + 'BrowOuterUp' + down], 0)
                    self.assertEqual(result[prefix + 'BrowDown' + up], 0)
                    if not prefix:
                        self.assertGreater(result['Brow' + up + 'Y'], 0.5)
                        self.assertLess(result['Brow' + down + 'Y'], 0.5)

    def test_legacy_and_raw_inputs_are_preserved(self):
        values = Engine.from_file(ROOT / 'profile.json').run({
            'browDownL': 0.2, 'browDownLeft': 0.8, 'jawOpen': 0.7,
            'blendshapeJawOpen': 0.55, 'mouthPress': 0.1, 'mouthPressLeft': 0.6,
        })
        self.assertEqual(values['BrowDownLeft'], 0.2)
        self.assertEqual(values['jawOpen'], 0.55)
        self.assertEqual(values['MouthPress'], 0.1)

    def test_other_face_signals(self):
        values = Engine.from_file(ROOT / 'profile.json').run({
            'eyeWideLeft': 0.7, 'cheekSquintRight': 0.6, 'jawOpen': 0.8,
            'jawLeft': 0.3, 'mouthFrownRight': 0.5, 'mouthSmileLeft': 0.4,
            'mouthPressLeft': 0.8, 'mouthRollLower': 0.6, 'mouthStretchRight': 0.6,
            'mouthDimpleLeft': 0.4, 'mouthUpperUpLeft': 1, 'mouthLowerDownRight': 1,
        })
        for name, expected in {
            'EyeWideLeft': 0.7, 'CheekSquintRight': 0.6, 'jawOpen': 0.8,
            'JawSide': -0.3, 'MouthCornerRight': -0.5, 'MouthCornerLeft': 0.4,
            'MouthPress': 0.4, 'MouthRoll': 0.3, 'MouthStretch': 0.3, 'MouthDimple': 0.2,
            'MouthUpperLipRaise': (0.5 - 0.04) / 0.96, 'MouthLowerLipDrop': (0.5 - 0.04) / 0.96,
        }.items():
            self.assertAlmostEqual(values[name], expected, msg=name)


class HybridTests(unittest.TestCase):
    def setUp(self):
        # Run the real read/fusion path without a camera or external tracker process.
        with patch.object(HybridDiagnosticSource, '__init__', return_value=None):
            self.source = HybridFusionSource()
        self.source.primary = Mock(calibration_status={}, calibration_progress=1.0)
        self.source.primary.read.return_value = {
            'browOuterUpLeft': 0.05, 'browOuterUpRight': 0.65, 'browInnerUp': 0.15,
            'browDownLeft': 0.6, 'browDownRight': 0.0,
        }
        self.source._last_timestamp = None
        self.source.head_zero = HeadZero(('osf_head_roll',), frames=1)
        self.source.bridge = Mock(error=None)
        self.packet = dict(success=True, timestamp=1.0, confidence=0.95, head_roll=0.0,
                           eyebrow_up_down_left=0.8, eyebrow_up_down_right=-0.55)
        self.source.bridge.latest_rx = self.packet, time.monotonic()

    def test_packet_to_profile(self):
        packet = bytearray(1785)
        struct.pack_into('<d', packet, 0, 1.0)
        struct.pack_into('<ffB', packet, 20, 1.0, 1.0, 1)
        struct.pack_into('<68f', packet, 73, *([0.95] * 68))
        # Brow height is the fourth and seventh of the 14 feature floats.
        struct.pack_into('<f', packet, 1729 + 3 * 4, 0.8)
        struct.pack_into('<f', packet, 1729 + 6 * 4, -0.55)
        self.source.bridge.latest_rx = parse_openseeface_packet(packet), time.monotonic()
        self.source.set_brow_filter_settings(0.0, 0.0)
        outputs = Engine.from_file(ROOT / 'profile.json').run(self.source.read())
        self.assertAlmostEqual(outputs['BrowOuterUpLeft'], 0.8)
        self.assertAlmostEqual(outputs['BrowDownRight'], 0.55)
        self.assertAlmostEqual(outputs['BrowLeftY'], 0.7)
        self.assertAlmostEqual(outputs['BrowRightY'], 0.225)

    def test_fallback_keeps_current_mediapipe_values(self):
        self.source.set_brow_filter_settings(0.0, 0.0)
        for change in ({'success': False}, {'confidence': 0.45}, {'head_roll': 30.0},
                       {'eyebrow_up_down_left': float('nan')}, None):
            with self.subTest(change=change):
                self.source.bridge.latest_rx = self.packet, time.monotonic()
                active = self.source.read()
                self.assertEqual(active['browOuterUpLeft'], 0.8)
                self.assertEqual(active['browDownRight'], 0.55)
                self.assertTrue(active['hybrid_brows_openseeface'])
                self.source.bridge.latest_rx = (dict(self.packet, **change), time.monotonic()) if change else None
                fallback = self.source.read()
                self.assertFalse(fallback['hybrid_brows_openseeface'])
                for key, value in self.source.primary.read.return_value.items():
                    self.assertEqual(fallback[key], value, key)

    def test_filter_advances_once_per_packet_and_resets_after_timeout(self):
        first = self.source.read()['browOuterUpLeft']
        self.assertGreater(first, 0)
        self.assertEqual(self.source.read()['browOuterUpLeft'], first)
        self.source.bridge.latest_rx = dict(self.packet, timestamp=2.0), time.monotonic()
        self.assertGreater(self.source.read()['browOuterUpLeft'], first)
        self.source.bridge.latest_rx = self.packet, time.monotonic() - 1
        self.assertEqual(self.source.read()['browDownLeft'], 0.6)
        self.source.bridge.latest_rx = dict(self.packet, timestamp=3.0, eyebrow_up_down_left=-0.8), time.monotonic()
        self.assertAlmostEqual(self.source.read()['browDownLeft'], first)


if __name__ == '__main__':
    unittest.main()
