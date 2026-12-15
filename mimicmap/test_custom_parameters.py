import pytest

from mimicmap.custom_parameters import (
    compute_custom_outputs,
    normalize_custom_parameters,
)


def test_custom_parameter_uses_threshold_and_strength():
    parameters = normalize_custom_parameters([
        {
            "id": "ModelCheeks",
            "signal": "cheekPuff",
            "threshold": 25,
            "strength": 150,
        }
    ])

    outputs = compute_custom_outputs({"cheekPuff": 0.5}, parameters)

    assert outputs["ModelCheeks"] == pytest.approx(0.5)


def test_custom_parameter_is_zero_below_threshold_and_clamped():
    parameters = normalize_custom_parameters([
        {
            "id": "ModelTongue",
            "signal": "tongueOut",
            "threshold": 40,
            "strength": 200,
        }
    ])

    outputs = compute_custom_outputs({"tongueOut": 0.2}, parameters)
    assert outputs["ModelTongue"] == 0.0
    assert compute_custom_outputs({"tongueOut": 1.0}, parameters)["ModelTongue"] == 1.0


def test_custom_parameter_validation_rejects_reserved_ids_and_unknown_signals():
    with pytest.raises(ValueError, match="уже используется"):
        normalize_custom_parameters(
            [{"id": "MouthOpen", "signal": "jawOpen"}],
            reserved_ids={"MouthOpen"},
        )
    with pytest.raises(ValueError, match="Неизвестный сигнал"):
        normalize_custom_parameters(
            [{"id": "ModelParam", "signal": "not-a-signal"}]
        )
