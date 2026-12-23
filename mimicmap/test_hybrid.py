import struct
import time
from pathlib import Path

import numpy as np

from mimicmap.engine import Engine
from mimicmap.headzero import HeadZero
from mimicmap.hybrid import (
    HybridFusionSource,
    OpenSeeFaceBridge,
    _BrowSignalFilter,
    _use_openseeface_brows,
    parse_openseeface_packet,
    _couple_brows_to_blinks,
)
from mimicmap.sources import MediaPipeSource

PROFILE = Path(__file__).resolve().parent / "profile.json"


def test_parse_openseeface_packet():
    packet = bytearray(1785)
    struct.pack_into('<d', packet, 0, 1234.5)
    struct.pack_into('<i', packet, 8, 7)
    struct.pack_into('<ff', packet, 12, 640.0, 360.0)
    struct.pack_into('<ff', packet, 20, 0.9, 0.8)
    struct.pack_into('<B', packet, 28, 1)
    struct.pack_into('<f', packet, 29, 0.12)
    struct.pack_into('<4f', packet, 33, 0.0, 0.0, 0.0, 1.0)
    struct.pack_into('<3f', packet, 49, 5.0, 10.0, -20.0)
    struct.pack_into('<3f', packet, 61, 1.0, 2.0, 3.0)
    confidences = [0.75] * 68
    confidences[66], confidences[67] = 0.9, 0.8
    struct.pack_into('<68f', packet, 73, *confidences)
    landmarks = [0.0] * 136
    landmarks[132], landmarks[133] = 123.0, 234.0
    struct.pack_into('<136f', packet, 345, *landmarks)
    features = [0.5] * 14
    features[3] = -0.6
    features[6] = 0.8
    struct.pack_into('<14f', packet, 1729, *features)
    parsed = parse_openseeface_packet(bytes(packet))
    assert parsed is not None
    assert parsed['face_id'] == 7
    assert parsed['success'] is True
    assert abs(parsed['confidence'] - sum(confidences) / len(confidences)) < 1e-6
    assert (parsed['head_pitch'], parsed['head_yaw'], parsed['head_roll']) == (5.0, 10.0, -20.0)
    assert parsed['mouth_open'] == 0.5
    assert abs(parsed['eye_open_left'] - 0.8) < 1e-6
    assert abs(parsed['eyebrow_up_down_left'] + 0.6) < 1e-6
    assert abs(parsed['eyebrow_up_down_right'] - 0.8) < 1e-6
    assert parsed["landmarks"][66] == (123.0, 234.0)
    assert abs(parsed["landmark_confidence"][66] - 0.9) < 1e-6


def test_openseeface_brow_direction_is_inverted_for_vts():
    result = {
        "browInnerUp": 0.9,
        "browOuterUpLeft": 0.9,
        "browOuterUpRight": 0.9,
        "browDownLeft": 0.9,
        "browDownRight": 0.9,
    }
    _use_openseeface_brows(result, {
        "success": True,
        "confidence": 0.8,
        "eyebrow_up_down_left": -0.75,
        "eyebrow_up_down_right": 0.5,
    })

    assert result["hybrid_brows_openseeface"] == 1.0
    assert result["browOuterUpLeft"] == 0.0
    assert result["browDownLeft"] == 0.75
    assert result["browOuterUpRight"] == 0.5
    assert result["browDownRight"] == 0.0
    assert result["osf_brow_left_raw"] == -0.75
    assert result["osf_brow_right_raw"] == 0.5
    assert result["osf_brow_left"] == -0.75
    assert result["osf_brow_right"] == 0.5
    outputs = Engine.from_file(PROFILE).run(result)
    assert outputs["BrowLeftY"] < 0.5
    assert outputs["BrowRightY"] > 0.5


def test_brow_profiles_preserve_independent_openseeface_range():
    for profile in (PROFILE, PROFILE.with_name("profile_rei.json")):
        for left, right in ((1, 0), (0, 1), (1, 1), (0, 0), (-1, 0.5)):
            inputs = {}
            _use_openseeface_brows(inputs, {
                "success": True, "confidence": 1.0,
                "eyebrow_up_down_left": left, "eyebrow_up_down_right": right,
            })
            outputs = Engine.from_file(profile).run(inputs)
            assert outputs["BrowLeftY"] == 0.5 + 0.5 * left
            assert outputs["BrowRightY"] == 0.5 + 0.5 * right


def test_brow_profiles_keep_mediapipe_inner_raise_on_fallback():
    for profile in (PROFILE, PROFILE.with_name("profile_rei.json")):
        outputs = Engine.from_file(profile).run({"browInnerUp": 1.0})
        assert outputs["BrowLeftY"] == outputs["BrowRightY"] == 0.75


def test_head_roll_over_limit_rejects_openseeface_brows():
    packet = {
        "success": True,
        "confidence": 0.8,
        "eyebrow_up_down_left": 0.8,
        "eyebrow_up_down_right": 0.8,
    }
    neutral = {}
    tilted = {}

    _use_openseeface_brows(
        neutral, packet, _BrowSignalFilter(deadzone=0.0, smoothing=0.0),
        head_roll=0.0,
    )
    _use_openseeface_brows(
        tilted, packet, _BrowSignalFilter(deadzone=0.0, smoothing=0.0),
        head_roll=30.0,
    )

    assert neutral["osf_brow_left"] == 0.8
    assert tilted["hybrid_brows_openseeface"] == 0.0
    assert "browOuterUpLeft" not in tilted
    assert "browDownLeft" not in tilted


def test_brow_filter_suppresses_jitter_and_smooths_large_changes():
    signal_filter = _BrowSignalFilter(deadzone=0.12, smoothing=0.65)
    for _ in range(10):
        assert signal_filter.apply(0.1, -0.1) == (0.0, 0.0)

    signal_filter.reset()
    first = signal_filter.apply(0.8, -0.8)
    second = signal_filter.apply(0.8, -0.8)
    assert 0.0 < first[0] < second[0] < 0.8
    assert -0.8 < second[1] < first[1] < 0.0

    signal_filter.configure(0.0, 0.0)
    assert signal_filter.apply(0.4, -0.2) == (0.4, -0.2)


def test_brow_filter_applies_right_gain_before_deadzone_without_changing_left():
    signal_filter = _BrowSignalFilter(
        deadzone=0.12, smoothing=0.0, right_gain=2.0
    )

    left, right = signal_filter.apply(0.1, 0.1)

    assert left == 0.0
    assert right > 0.0


def test_brows_couple_weakly_to_blinks():
    result = {
        "eyeBlinkLeft": 1.0,
        "eyeBlinkRight": 1.0,
        "browOuterUpLeft": 0.8,
        "browDownLeft": 0.1,
        "browOuterUpRight": 0.7,
        "browDownRight": 0.2,
    }

    _couple_brows_to_blinks(result)

    assert result["browDownLeft"] == 0.25
    assert result["browOuterUpLeft"] == 0.68
    assert result["browDownRight"] == 0.35
    assert result["browOuterUpRight"] == 0.595


def test_brow_filter_applies_independent_left_and_right_gains():
    signal_filter = _BrowSignalFilter(
        deadzone=0.0, smoothing=0.0, left_gain=2.0, right_gain=0.5
    )

    left, right = signal_filter.apply(0.2, 0.4)

    assert left == 0.4
    assert right == 0.2


def test_brow_filter_limits_large_jerks_and_weak_sign_changes():
    signal_filter = _BrowSignalFilter(
        deadzone=0.0, smoothing=0.0,
    )
    signal_filter.apply(0.8, 0.0)

    signal_filter.smoothing = 0.65
    strong = signal_filter.apply(-0.8, 0.0)
    weak = (0.0, 0.0)
    for _ in range(10):
        weak = signal_filter.apply(-0.1, 0.0)

    assert strong[0] <= 0.68
    assert abs(weak[0]) <= 0.12


def test_source_calibration_status_reports_progress_and_completion():
    source = object.__new__(MediaPipeSource)
    source.head_zero = HeadZero(("headYaw",), frames=2)
    source.head_zero.samples.append([0.0])
    source.calibration_progress = 0.5
    source._cheek_baseline = None
    source._mouth_calibration = [0.08]
    source._mouth_closed_baseline = None

    status = source.calibration_status

    assert status["head"] == {"progress": 0.5, "ready": False}
    assert status["cheeks"] == {"progress": 0.5, "ready": False}
    assert status["mouth"] == {"progress": 1 / 30, "ready": False}


def test_fusion_calibration_status_tracks_each_source_independently():
    source = object.__new__(HybridFusionSource)
    source.primary = type(
        "Primary",
        (),
        {"calibration_status": {"head": {"progress": 1.0, "ready": True}}},
    )()
    source.head_zero = HeadZero(("osf_head_yaw",), frames=2)
    source.head_zero.samples.append([0.0])
    source.fusion = type(
        "Fusion",
        (),
        {
            "status": {
                "verified": {
                    "openseeface": {
                        "headYaw": True,
                        "headPitch": True,
                        "headRoll": False,
                    },
                    "eyetracker": {"gazeX": True, "gazeY": False},
                }
            }
        },
    )()

    status = source.calibration_status

    assert status["openseeface"]["head"] == {
        "progress": 0.5,
        "ready": False,
    }
    assert status["fusion"]["openseeface_head"] == {
        "progress": 2 / 3,
        "complete": 2,
        "total": 3,
        "ready": False,
    }
    assert status["fusion"]["openseeface_gaze"] == {
        "progress": 0.5,
        "complete": 1,
        "total": 2,
        "ready": False,
    }


def test_brow_diagnostics_keep_raw_signal_when_filter_suppresses_it():
    result = {}
    _use_openseeface_brows(
        result,
        {
            "success": True,
            "confidence": 0.8,
            "eyebrow_up_down_left": 0.05,
            "eyebrow_up_down_right": -0.07,
        },
        _BrowSignalFilter(deadzone=0.12, smoothing=0.0),
    )

    assert result["osf_brow_left_raw"] == 0.05
    assert result["osf_brow_right_raw"] == -0.07
    assert result["osf_brow_left"] == 0.0
    assert result["osf_brow_right"] == 0.0


def test_openseeface_brows_neutral_until_tracker_is_confident():
    result = {"browOuterUpLeft": 1.0, "browDownRight": 1.0}
    _use_openseeface_brows(result, {
        "success": True,
        "confidence": 0.4,
        "eyebrow_up_down_left": -1.0,
        "eyebrow_up_down_right": 1.0,
    })
    assert result["hybrid_brows_openseeface"] == 0.0
    assert result["browOuterUpLeft"] == 1.0
    assert result["browDownRight"] == 1.0


def test_low_confidence_openseeface_brows_are_rejected():
    result = {}
    signal_filter = _BrowSignalFilter(deadzone=0.0, smoothing=0.0)
    signal_filter.apply(0.8, -0.8)
    _use_openseeface_brows(result, {
        "success": True,
        "confidence": 0.69,
        "eyebrow_up_down_left": -1.0,
        "eyebrow_up_down_right": 1.0,
    }, signal_filter)
    assert result["hybrid_brows_openseeface"] == 0.0
    assert "browOuterUpLeft" not in result
    assert "browDownRight" not in result
    assert signal_filter.left == 0.0
    assert signal_filter.right == 0.0


def test_mediapipe_source_runs_mouth_color_tongue_tracker():
    class TongueTracker:
        def update(self, frame, landmarks, jaw_open):
            assert frame == "camera frame"
            assert landmarks == "face landmarks"
            assert jaw_open == 0.5
            return 0.8, 0.7, True

    source = MediaPipeSource.__new__(MediaPipeSource)
    source.frame = "camera frame"
    source.landmarks = "face landmarks"
    source._tongue_tracker = TongueTracker()

    values = {"jawOpen": 0.5}
    source._add_tongue_signal(values)

    assert values["tongueOut"] == 1.0
    assert values["tongueConfidence"] == 0.7
    assert values["tongueColorScore"] == 0.8
    assert values["tongueTrackerLoaded"] == 1.0
    assert source.tongue_tracking_ms >= 0.0


def test_mediapipe_source_reports_tongue_tracker_diagnostics():
    source = MediaPipeSource.__new__(MediaPipeSource)
    source.frame = "camera frame"
    source.landmarks = "face landmarks"

    class TongueTracker:
        def update(self, frame, landmarks, jaw_open):
            return 0.0, 0.0, False

    source._tongue_tracker = TongueTracker()
    values = {"jawOpen": 0.5}

    source._add_tongue_signal(values)

    assert values["tongueOut"] == 0.0
    assert values["tongueConfidence"] == 0.0
    assert values["tongueColorScore"] == 0.0
    assert values["tongueTrackerLoaded"] == 1.0
    assert source.tongue_tracking_ms >= 0.0


def test_reject_bad_packet_size():
    assert parse_openseeface_packet(b'bad') is None


def test_head_zero_handles_wraparound():
    zero = HeadZero(("a",), frames=2)
    zero.apply({"a": 179.0})
    assert abs(zero.apply({"a": -179.0})["a"] - 1.0) < 1e-6
    assert abs(zero.apply({"a": -170.0})["a"] - 10.0) < 1e-6


def test_slow_openseeface_does_not_block_camera(tmp_path):
    (tmp_path / "facetracker.py").write_text("import time; time.sleep(30)")
    bridge = OpenSeeFaceBridge(tmp_path)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    started = time.monotonic()
    for _ in range(20):
        bridge.submit(frame)
    assert time.monotonic() - started < 1.0
    bridge.close()
    assert not bridge._writer.is_alive()
