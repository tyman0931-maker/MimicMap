"""Eye gaze tracking based on OpenSeeFace's pupil landmarks.

OpenSeeFace detects pupil centers with its own gaze model. Their positions are
normalized within each eye so Fusion can compare them with MediaPipe blendshapes.

Conventions: gazeX > 0 means looking right in the image; gazeY > 0 means up.
Values are in -1..1, with signs calibrated by Fusion against MediaPipe.
"""
from __future__ import annotations

import math

from .fusion import clamp

# (corners, upper lid, lower lid, pupil, openness field, confidence index)
_EYES = (
    ((36, 39), (37, 38), (40, 41), 66, "eye_open_right", 66),
    ((42, 45), (43, 44), (46, 47), 67, "eye_open_left", 67),
)
_MIN_EYE_OPEN = 0.3


def openseeface_gaze(packet):
    """Return pupil-based (gazeX, gazeY, quality), or None without reliable pupils."""
    if not packet:
        return None

    landmarks = packet.get("landmarks")
    confidences = packet.get("landmark_confidence")
    if landmarks is None or len(landmarks) < 68:
        return None
    if confidences is None or len(confidences) < 68:
        return None

    total_x = total_y = total_w = 0.0
    for corners, upper_lid, lower_lid, pupil, openness_key, confidence_index in _EYES:
        indices = (*corners, *upper_lid, *lower_lid, pupil)
        points = [landmarks[index] for index in indices]
        if not all(
            len(point) >= 2 and math.isfinite(float(point[0]))
            and math.isfinite(float(point[1]))
            for point in points
        ):
            continue

        corner_a, corner_b = (landmarks[index] for index in corners)
        if corner_a[0] <= corner_b[0]:
            left, right = corner_a, corner_b
        else:
            left, right = corner_b, corner_a
        dx, dy = right[0] - left[0], right[1] - left[1]
        width = math.hypot(dx, dy)
        if width < 1e-6:
            continue
        axis_x, axis_y = dx / width, dy / width
        normal_x, normal_y = -axis_y, axis_x

        def project(point):
            x, y = point[0] - left[0], point[1] - left[1]
            return x * axis_x + y * axis_y, x * normal_x + y * normal_y

        upper_v = sum(project(landmarks[index])[1] for index in upper_lid) / 2.0
        lower_v = sum(project(landmarks[index])[1] for index in lower_lid) / 2.0
        height = abs(lower_v - upper_v)
        pupil_u, pupil_v = project(landmarks[pupil])
        if height < 1e-6 or not all(
            math.isfinite(value)
            for value in (width, height, pupil_u, pupil_v, upper_v, lower_v)
        ):
            continue

        openness = clamp(float(packet.get(openness_key, 0.0)))
        confidence = clamp(float(confidences[confidence_index]))
        weight = clamp((openness - _MIN_EYE_OPEN) / (1.0 - _MIN_EYE_OPEN))
        weight *= confidence
        if weight <= 0.0:
            continue
        gx = (pupil_u / width - 0.5) * 2.0
        gy = ((upper_v + lower_v) / 2.0 - pupil_v) * 2.0 / height
        total_x += weight * gx
        total_y += weight * gy
        total_w += weight
    if total_w <= 0.0:
        return None
    return (clamp(total_x / total_w, -1.0, 1.0), clamp(total_y / total_w, -1.0, 1.0),
            clamp(total_w / len(_EYES)))


def blendshape_gaze(values):
    """Тот же взгляд по blendshape'ам MediaPipe (опорная оценка для сведения).

    Считается, что Left/Right в именах относятся к левому/правому глазу человека.
    Если это не так, знак не страшен: его подберёт движок.
    """
    def get(name):
        return values.get(name, 0.0)

    x = ((get("eyeLookOutLeft") - get("eyeLookInLeft"))
         + (get("eyeLookInRight") - get("eyeLookOutRight"))) / 2.0
    y = ((get("eyeLookUpLeft") + get("eyeLookUpRight"))
         - (get("eyeLookDownLeft") + get("eyeLookDownRight"))) / 2.0
    return clamp(x, -1.0, 1.0), clamp(y, -1.0, 1.0)
