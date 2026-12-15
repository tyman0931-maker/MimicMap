import math

from .sources import ARKIT_OUTPUT_NAMES

CUSTOM_SIGNAL_NAMES = tuple(sorted(set(ARKIT_OUTPUT_NAMES) | {"tongueOut"}))


def normalize_custom_parameters(parameters, reserved_ids=()):
    if not isinstance(parameters, list):
        raise ValueError("Список своих параметров должен быть массивом")

    reserved = set(reserved_ids)
    normalized = []
    seen = set(reserved)
    for item in parameters:
        if not isinstance(item, dict):
            raise ValueError("Каждый свой параметр должен быть объектом")
        parameter_id = item.get("id")
        signal = item.get("signal")
        if not isinstance(parameter_id, str) or not parameter_id.strip():
            raise ValueError("Укажи ID для каждого своего параметра")
        parameter_id = parameter_id.strip()
        if parameter_id in seen:
            raise ValueError(f"ID параметра уже используется: {parameter_id}")
        if signal not in CUSTOM_SIGNAL_NAMES:
            raise ValueError(f"Неизвестный сигнал для параметра {parameter_id}: {signal}")

        try:
            threshold = float(item.get("threshold", 20))
            strength = float(item.get("strength", 100))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Неверные настройки параметра {parameter_id}") from exc
        if not math.isfinite(threshold) or not 0 <= threshold <= 95:
            raise ValueError(f"Порог {parameter_id} должен быть от 0 до 95")
        if not math.isfinite(strength) or not 0 <= strength <= 200:
            raise ValueError(f"Сила {parameter_id} должна быть от 0 до 200")

        normalized.append({
            "id": parameter_id,
            "signal": signal,
            "threshold": threshold,
            "strength": strength,
        })
        seen.add(parameter_id)
    return normalized


def compute_custom_outputs(inputs, parameters):
    outputs = {}
    for parameter in parameters:
        raw = inputs.get(parameter["signal"], 0.0)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = 0.0
        if not math.isfinite(value):
            value = 0.0
        value = max(0.0, min(1.0, value))
        threshold = parameter["threshold"] / 100.0
        activated = max(0.0, (value - threshold) / (1.0 - threshold))
        outputs[parameter["id"]] = min(
            1.0, activated * parameter["strength"] / 100.0
        )
    return outputs
