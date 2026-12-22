import math

from mimicmap.hybrid import (
    _mediapipe_brows_valid,
    _openseeface_brow_raw_state,
    _openseeface_brow_reject_reason,
    _use_openseeface_brows,
)


def test_brow_raw_state_distinguishes_missing_zero_invalid_and_valid():
    assert _openseeface_brow_raw_state({}) == "missing"
    assert _openseeface_brow_raw_state({
        "eyebrow_up_down_left": 0.0,
        "eyebrow_up_down_right": 0.0,
    }) == "zero"
    assert _openseeface_brow_raw_state({
        "eyebrow_up_down_left": float("nan"),
        "eyebrow_up_down_right": 0.1,
    }) == "invalid"
    assert _openseeface_brow_raw_state({
        "eyebrow_up_down_left": 0.1,
        "eyebrow_up_down_right": -0.2,
    }) == "valid"


def test_brow_reject_reason_priority_and_thresholds():
    packet = {
        "success": True,
        "confidence": 0.69,
        "eyebrow_up_down_left": 0.1,
        "eyebrow_up_down_right": -0.1,
    }
    assert _openseeface_brow_reject_reason(packet, head_roll=0.0) == "low_confidence"
    assert _openseeface_brow_reject_reason(packet, head_roll=25.0) == "unsafe_roll"
    assert _openseeface_brow_reject_reason(packet, head_roll=0.0, stale=True) == "stale"
    assert _openseeface_brow_reject_reason(
        packet, head_roll=0.0, process_error=True
    ) == "process_error"


def test_brow_reject_reason_missing_and_invalid_raw():
    assert _openseeface_brow_reject_reason({
        "success": True,
        "confidence": 0.8,
    }, head_roll=0.0) == "missing_raw"
    assert _openseeface_brow_reject_reason({
        "success": True,
        "confidence": 0.8,
        "eyebrow_up_down_left": math.inf,
        "eyebrow_up_down_right": 0.1,
    }, head_roll=0.0) == "invalid_raw"


def test_mediapipe_brow_validity_requires_all_finite_brow_channels():
    brows = {
        "browInnerUp": 0.1,
        "browOuterUpLeft": 0.2,
        "browOuterUpRight": 0.3,
        "browDownLeft": 0.0,
        "browDownRight": 0.0,
    }
    assert _mediapipe_brows_valid(brows)
    brows["browDownRight"] = math.nan
    assert not _mediapipe_brows_valid(brows)
    del brows["browDownRight"]
    assert not _mediapipe_brows_valid(brows)


def test_use_openseeface_brows_adds_diagnostics_without_changing_blendshape_result():
    result = {}
    packet = {
        "success": True,
        "confidence": 0.8,
        "eyebrow_up_down_left": -0.5,
        "eyebrow_up_down_right": 0.5,
    }
    _use_openseeface_brows(result, packet)

    assert result["hybrid_brows_openseeface"] == 1.0
    assert result["osf_brow_reject_reason"] == "none"
    assert result["osf_brow_raw_state"] == "valid"
    assert result["osf_brow_left_raw_valid"] is True
    assert result["osf_brow_right_raw_valid"] is True
