import math
import time

from mimicmap.fusion import (
    FusionConfig, FusionEngine, Obs, SourceProfile, CHANNELS, HEAD_CHANNELS, _default_profiles,
)
from mimicmap.hybrid import HybridDiagnosticSource, HybridFusionSource
from mimicmap.eyetracker import IRIS_POINTS, blendshape_gaze, iris_gaze
from mimicmap.headzero import HeadZero

DT = 1 / 30


def _head(t):
    # две частоты на ось, чтобы корреляция по сдвигу не была периодически неоднозначной
    return {
        "headYaw": 20 * math.sin(2 * math.pi * 0.37 * t) + 6 * math.sin(2 * math.pi * 0.91 * t),
        "headPitch": 12 * math.sin(2 * math.pi * 0.29 * t + 1) + 4 * math.sin(2 * math.pi * 1.1 * t),
        "headRoll": 9 * math.sin(2 * math.pi * 0.43 * t + 2) + 3 * math.sin(2 * math.pi * 0.77 * t),
    }


def _trusted_config(**kwargs):
    profiles = _default_profiles()
    profiles["openseeface"].auto_sync = False
    return FusionConfig(profiles=profiles, smooth=False, **kwargs)


def test_falls_back_to_mediapipe_when_osf_missing():
    engine = FusionEngine(_trusted_config())
    out = engine.update(1.0, {"mediapipe": {"headYaw": Obs(12.0, 1.0, 1.0)}, "openseeface": {}})
    assert out == {"headYaw": 12.0}


def test_osf_head_is_ignored_until_sign_is_verified():
    engine = FusionEngine(FusionConfig(smooth=False))   # auto_sync=True у OpenSeeFace
    out = engine.update(1.0, {"mediapipe": {"headYaw": Obs(10.0, 1.0, 1.0)},
                              "openseeface": {"headYaw": Obs(-10.0, 1.0, 1.0)}})
    assert out["headYaw"] == 10.0


def test_low_quality_osf_has_no_influence():
    engine = FusionEngine(_trusted_config())
    out = engine.update(1.0, {"mediapipe": {"headYaw": Obs(10.0, 1.0, 1.0)},
                              "openseeface": {"headYaw": Obs(14.0, 0.0, 1.0)}})
    assert out["headYaw"] == 10.0


def test_equal_sources_are_averaged():
    engine = FusionEngine(_trusted_config())
    out = engine.update(1.0, {"mediapipe": {"headYaw": Obs(10.0, 1.0, 1.0)},
                              "openseeface": {"headYaw": Obs(14.0, 1.0, 1.0)}})
    assert abs(out["headYaw"] - 12.0) < 1e-6


def test_disagreeing_source_gets_less_weight():
    engine = FusionEngine(_trusted_config())
    out = engine.update(1.0, {"mediapipe": {"headYaw": Obs(10.0, 1.0, 1.0)},
                              "openseeface": {"headYaw": Obs(60.0, 1.0, 1.0)}})
    assert 15.0 < out["headYaw"] < 25.0   # без штрафа было бы 35


def test_stale_osf_is_dropped():
    engine = FusionEngine(_trusted_config())
    engine.update(1.0, {"mediapipe": {"headYaw": Obs(10.0, 1.0, 1.0)},
                        "openseeface": {"headYaw": Obs(50.0, 1.0, 1.0)}})
    out = engine.update(2.0, {"mediapipe": {"headYaw": Obs(10.0, 1.0, 2.0)}, "openseeface": {}})
    assert out["headYaw"] == 10.0


def test_angle_blend_across_wraparound():
    engine = FusionEngine(_trusted_config())
    out = engine.update(1.0, {"mediapipe": {"headYaw": Obs(179.0, 1.0, 1.0)},
                              "openseeface": {"headYaw": Obs(-179.0, 1.0, 1.0)}})
    assert abs(abs(out["headYaw"]) - 180.0) < 1e-6


def test_auto_sign_and_latency_detection():
    """OpenSeeFace: инвертированный знак и задержка 0.10 с -> движок должен это найти."""
    true_lag = 0.10
    engine = FusionEngine(FusionConfig(smooth=False))
    errors = []
    for i in range(int(20 / DT)):
        t = i * DT
        mp = {ch: Obs(v, 1.0, t) for ch, v in _head(t).items()}
        # пакет пришёл в момент t, а в нём кадр, снятый true_lag секунд назад
        osf = {ch: Obs(-v, 1.0, t) for ch, v in _head(t - true_lag).items()}
        out = engine.update(t, {"mediapipe": mp, "openseeface": osf})
        if t > 15:
            errors.append(abs(out["headYaw"] - _head(t)["headYaw"]))
    status = engine.status
    for ch in HEAD_CHANNELS:
        assert status["sign"]["openseeface"][ch] == -1, ch
        assert status["verified"]["openseeface"][ch]
    assert abs(status["latency"]["openseeface"] - true_lag) < 0.03
    assert max(errors) < 3.0   # слитая голова не уехала от истины


def test_moment_matching_rescales_osf_mouth():
    engine = FusionEngine(_trusted_config())
    for i in range(300):
        t = i * DT
        jaw = max(0.0, math.sin(2 * math.pi * 0.5 * t)) ** 2
        engine.update(t, {"mediapipe": {"jawOpen": Obs(jaw, 1.0, t)},
                          "openseeface": {"jawOpen": Obs(2.0 * jaw + 0.3, 1.0, t)}})
    assert abs(engine.matchers["openseeface"]["jawOpen"].map(1.3) - 0.5) < 0.05
    assert set(engine.status["weights"]["jawOpen"]) == {"mediapipe", "openseeface"}


def test_osf_blend_channel_is_unused_until_scale_is_known():
    engine = FusionEngine(_trusted_config())
    out = engine.update(1.0, {"mediapipe": {"jawOpen": Obs(0.2, 1.0, 1.0)},
                              "openseeface": {"jawOpen": Obs(0.9, 1.0, 1.0)}})
    assert out["jawOpen"] == 0.2


def test_smoothing_reduces_jitter_but_follows_motion():
    engine = FusionEngine(FusionConfig())
    jitter, last = [], None
    for i in range(90):                      # голова неподвижна, шум +-0.5 градуса
        t = i * DT
        noise = 0.5 if i % 2 else -0.5
        last = engine.update(t, {"mediapipe": {"headYaw": Obs(noise, 1.0, t)}})["headYaw"]
        if i > 30:
            jitter.append(abs(last))
    assert max(jitter) < 0.4
    for i in range(90, 120):                 # резкий поворот на 40 градусов
        t = i * DT
        last = engine.update(t, {"mediapipe": {"headYaw": Obs(40.0, 1.0, t)}})["headYaw"]
    assert last > 36.0


def test_all_channels_are_declared():
    assert set(CHANNELS) == {"headYaw", "headPitch", "headRoll",
                             "eyeBlinkLeft", "eyeBlinkRight", "jawOpen", "cheekPuff",
                             "gazeX", "gazeY"}


def _fake_hybrid(swap_eyes=False, head_zero_ready=True):
    """HybridFusionSource без камеры и без процесса OpenSeeFace."""
    class _Primary:
        head_zero = HeadZero(("headYaw",), frames=1)

    source = object.__new__(HybridFusionSource)
    source.swap_eyes = swap_eyes
    source.primary = _Primary()
    source.head_zero = HeadZero(("osf_head_yaw",), frames=1)
    if head_zero_ready:
        source.primary.head_zero.zero = [0.0]
        source.head_zero.zero = [0.0]
    source.packet_at = 5.0
    source.landmarks = None
    source.debug = {"success": True, "confidence": 0.8, "pnp_error": 0.0}
    return source


def _result():
    return {"headYaw": 1.0, "headPitch": 2.0, "headRoll": 3.0,
            "eyeBlinkLeft": 0.1, "eyeBlinkRight": 0.2, "jawOpen": 0.3,
            "cheekPuff": 0.2, "blendshapeJawOpen": 0.3,
            "blendshapeCheekPuff": 0.2, "geometryJawOpen": 0.4,
            "geometryCheekPuff": 0.5, "pcTrackerCheekPuff": 0.7,
            "osf_head_yaw": -1.0, "osf_head_pitch": -2.0, "osf_head_roll": -3.0,
            "osf_eye_open_left": 0.9, "osf_eye_open_right": 0.7, "osf_mouth_open": 0.4,
            "eyeLookOutLeft": 0.6, "eyeLookInLeft": 0.0, "eyeLookInRight": 0.2, "eyeLookOutRight": 0.0,
            "eyeLookUpLeft": 0.1, "eyeLookUpRight": 0.1, "eyeLookDownLeft": 0.0, "eyeLookDownRight": 0.0}


def test_adapter_maps_osf_channels():
    obs = _fake_hybrid()._observations(_result(), time.monotonic())
    osf = obs["openseeface"]
    assert abs(osf["eyeBlinkLeft"].value - 0.1) < 1e-9    # 1 - открытость
    assert abs(osf["eyeBlinkRight"].value - 0.3) < 1e-9
    assert osf["jawOpen"].value == 0.4
    assert osf["headYaw"].value == -1.0 and osf["headYaw"].t == 5.0
    assert osf["headYaw"].quality == 1.0
    assert set(obs["mediapipe"]) == set(CHANNELS)
    assert obs["geometry"]["jawOpen"].value == 0.4
    assert obs["geometry"]["cheekPuff"].value == 0.5
    assert obs["pc_tracker"]["cheekPuff"].value == 0.7
    assert obs["mediapipe"]["jawOpen"].value == 0.3


def test_geometry_and_pc_tracker_are_fused_without_replacing_reference():
    engine = FusionEngine(FusionConfig(smooth=False))
    out = engine.update(1.0, {
        "mediapipe": {
            "jawOpen": Obs(0.2, 1.0, 1.0),
            "cheekPuff": Obs(0.1, 1.0, 1.0),
        },
        "geometry": {
            "jawOpen": Obs(0.8, 1.0, 1.0),
            "cheekPuff": Obs(0.5, 1.0, 1.0),
        },
        "pc_tracker": {"cheekPuff": Obs(0.9, 1.0, 1.0)},
    })

    assert 0.2 < out["jawOpen"] < 0.8
    assert 0.1 < out["cheekPuff"] < 0.9
    assert set(engine.status["weights"]["cheekPuff"]) == {
        "mediapipe", "geometry", "pc_tracker",
    }


def test_adapter_swap_eyes():
    osf = _fake_hybrid(swap_eyes=True)._observations(_result(), 0.0)["openseeface"]
    assert abs(osf["eyeBlinkLeft"].value - 0.3) < 1e-9
    assert abs(osf["eyeBlinkRight"].value - 0.1) < 1e-9


def test_adapter_skips_head_until_both_zeros_ready():
    obs = _fake_hybrid(head_zero_ready=False)._observations(_result(), 0.0)
    assert not set(HEAD_CHANNELS) & set(obs["mediapipe"])
    assert not set(HEAD_CHANNELS) & set(obs["openseeface"])
    assert "jawOpen" in obs["mediapipe"]


def test_adapter_ignores_failed_osf_packet():
    source = _fake_hybrid()
    source.debug = {"success": False, "confidence": 0.9}
    assert _fake_hybrid_obs(source)["openseeface"] == {}


def _fake_hybrid_obs(source):
    return source._observations(_result(), 0.0)


# ---- Eye Tracker (взгляд по радужке) ----

def _landmarks(iris_x=0.5, iris_y=0.5, openness=0.3):
    """478 точек: оба глаза шириной 0.1, радужка в долях ширины/высоты глаза."""
    points = [(0.0, 0.0, 0.0)] * IRIS_POINTS
    for corner_a, corner_b, upper, lower, iris, x0 in ((33, 133, 159, 145, 468, 0.3),
                                                      (362, 263, 386, 374, 473, 0.6)):
        width, height, top = 0.1, 0.1 * openness, 0.5
        points = list(points)
        points[corner_a], points[corner_b] = (x0, 0.5, 0.0), (x0 + width, 0.5, 0.0)
        points[upper], points[lower] = (x0 + width / 2, top, 0.0), (x0 + width / 2, top + height, 0.0)
        points[iris] = (x0 + iris_x * width, top + iris_y * height, 0.0)
    return points


def test_iris_gaze_center_and_directions():
    gx, gy, quality = iris_gaze(_landmarks())
    assert abs(gx) < 1e-6 and abs(gy) < 1e-6 and quality == 1.0
    gx, _, _ = iris_gaze(_landmarks(iris_x=0.8))
    assert abs(gx - 0.6) < 1e-6                      # вправо в кадре
    _, gy, _ = iris_gaze(_landmarks(iris_y=0.2))
    assert abs(gy - 0.6) < 1e-6                      # вверх


def test_iris_gaze_blink_and_missing_iris():
    assert iris_gaze(_landmarks(openness=0.1)) is None     # глаза закрыты
    assert iris_gaze([(0.0, 0.0, 0.0)] * 468) is None      # модель без радужки
    assert iris_gaze(None) is None
    _, _, quality = iris_gaze(_landmarks(openness=0.18))   # прищур: качество упало
    assert 0.0 < quality < 1.0


def test_blendshape_gaze_directions():
    x, y = blendshape_gaze({"eyeLookOutLeft": 0.6, "eyeLookInRight": 0.2, "eyeLookUpLeft": 0.4})
    assert abs(x - 0.4) < 1e-6 and abs(y - 0.2) < 1e-6
    assert blendshape_gaze({}) == (0.0, 0.0)


def test_adapter_builds_gaze_sources():
    source = _fake_hybrid()
    source.landmarks = _landmarks(iris_x=0.8)
    obs = source._observations(_result(), 0.0)
    assert abs(obs["eyetracker"]["gazeX"].value - 0.6) < 1e-6
    assert set(obs["mediapipe"]) == set(CHANNELS)
    assert abs(obs["mediapipe"]["gazeX"].value - 0.4) < 1e-6


def test_adapter_has_no_eyetracker_without_iris():
    assert _fake_hybrid()._observations(_result(), 0.0)["eyetracker"] == {}


def test_hybrid_preserves_tongue_model_and_defaults_when_missing(monkeypatch):
    source = _fake_hybrid()
    source.frame = object()
    source.fusion = FusionEngine(FusionConfig(smooth=False))
    sample = _result()
    monkeypatch.setattr(HybridDiagnosticSource, "read", lambda self: sample)
    result = source.read()
    assert result["jawOpen"] > 0.0
    assert result["tongueOut"] == 0.0
    sample["tongueOut"] = 0.65
    result = source.read()
    assert result["tongueOut"] == 0.65


def test_hybrid_maps_fused_gaze_to_existing_eye_outputs(monkeypatch):
    source = _fake_hybrid()
    source.frame = object()

    class _Fusion:
        status = {
            "latency": {"openseeface": 0.04},
            "sign": {
                "openseeface": {"headYaw": 1, "headPitch": 1, "headRoll": 1},
                "eyetracker": {"gazeX": 1},
            },
            "verified": {
                "openseeface": {"headYaw": True, "headPitch": True, "headRoll": True},
                "eyetracker": {"gazeX": True},
            },
        }

        def update(self, now, observations):
            return {"gazeX": 0.6, "gazeY": -0.4}

    source.fusion = _Fusion()
    monkeypatch.setattr(HybridDiagnosticSource, "read", lambda self: _result())

    result = source.read()

    assert result["eyeLookOutLeft"] == 0.6
    assert result["eyeLookInRight"] == 0.6
    assert result["eyeLookInLeft"] == 0.0
    assert result["eyeLookOutRight"] == 0.0
    assert result["eyeLookDownLeft"] == 0.4
    assert result["eyeLookDownRight"] == 0.4
    assert result["eyeLookUpLeft"] == 0.0
    assert result["eyeLookUpRight"] == 0.0


def test_hybrid_recalibrates_camera_and_fusion():
    source = _fake_hybrid()
    calls = []

    class _Primary:
        def reset_calibration(self):
            calls.append("primary")

    class _Fusion:
        def reset_tracking(self):
            calls.append("fusion")

    source.primary = _Primary()
    source.fusion = _Fusion()
    source.reset_calibration()
    assert calls == ["primary", "fusion"]
    assert source.head_zero.zero is None


def _gaze(t):
    return (0.6 * math.sin(2 * math.pi * 0.41 * t) + 0.2 * math.sin(2 * math.pi * 1.3 * t),
            0.5 * math.sin(2 * math.pi * 0.33 * t + 1) + 0.2 * math.sin(2 * math.pi * 0.97 * t))


def test_eyetracker_sign_and_scale_are_learned():
    """Радужка: знак инвертирован, шкала втрое меньше, со смещением -> движок должен привести к опорной."""
    engine = FusionEngine(FusionConfig(smooth=False))
    errors = []
    for i in range(int(30 / DT)):
        t = i * DT
        gx, gy = _gaze(t)
        out = engine.update(t, {
            "mediapipe": {"gazeX": Obs(gx, 1.0, t), "gazeY": Obs(gy, 1.0, t)},
            "eyetracker": {"gazeX": Obs(-(gx / 3 + 0.1), 1.0, t), "gazeY": Obs(-(gy / 3 + 0.1), 1.0, t)},
        })
        if t > 20:
            errors.append(abs(out["gazeX"] - gx))
    assert engine.sign["eyetracker"]["gazeX"] == -1
    assert engine.verified["eyetracker"]["gazeY"]
    assert set(engine.status["weights"]["gazeX"]) == {"mediapipe", "eyetracker"}
    assert max(errors) < 0.1


def test_eyetracker_is_ignored_until_verified():
    engine = FusionEngine(FusionConfig(smooth=False))
    out = engine.update(1.0, {"mediapipe": {"gazeX": Obs(0.2, 1.0, 1.0)},
                              "eyetracker": {"gazeX": Obs(-0.9, 1.0, 1.0)}})
    assert out["gazeX"] == 0.2


def test_eyetracker_quality_zero_blink_has_no_influence():
    config = FusionConfig(smooth=False)
    config.profiles["eyetracker"].auto_sync = False
    engine = FusionEngine(config)
    for i in range(120):                       # шкала выучивается, пока качество нормальное
        t = i * DT
        gx = _gaze(t)[0]
        engine.update(t, {"mediapipe": {"gazeX": Obs(gx, 1.0, t)},
                          "eyetracker": {"gazeX": Obs(gx, 1.0, t)}})
    t = 120 * DT
    out = engine.update(t, {"mediapipe": {"gazeX": Obs(0.1, 1.0, t)},
                            "eyetracker": {"gazeX": Obs(0.9, 0.0, t)}})
    assert out["gazeX"] == 0.1
