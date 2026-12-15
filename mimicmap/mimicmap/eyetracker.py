"""Eye Tracker: взгляд по радужке (ландмарки MediaPipe 468-477), без отдельного железа.

Положение центра радужки относительно уголков и век глаза не зависит от поворота
головы в первом приближении, поэтому это независимая от blendshape'ов оценка взгляда.
Оба источника из одной модели MediaPipe, так что ошибки у них частично общие;
настоящая независимость появится с отдельным трекером глаз.

Соглашения: gazeX > 0 - радужка смещена к правому краю кадра, gazeY > 0 - вверх.
Диапазон -1..1. Знак относительно blendshape'ов движок подбирает сам.
"""
from __future__ import annotations

from .fusion import clamp

IRIS_POINTS = 478   # 468 точек лица + по 5 точек на радужку

# (уголок, уголок, веко сверху, веко снизу, центр радужки) - индексы face mesh
_EYES = (
    (33, 133, 159, 145, 468),    # глаз справа от человека
    (362, 263, 386, 374, 473),   # глаз слева от человека
)
_OPEN_MIN, _OPEN_FULL = 0.12, 0.24   # высота/ширина глаза: ниже - моргание, выше - уверенно открыт


def iris_gaze(landmarks):
    """(gazeX, gazeY, качество 0..1) по двум глазам или None, если радужки нет в модели."""
    if landmarks is None or len(landmarks) < IRIS_POINTS:
        return None
    total_x = total_y = total_w = 0.0
    for corner_a, corner_b, upper, lower, iris in _EYES:
        left, right = sorted((landmarks[corner_a][0], landmarks[corner_b][0]))
        width = right - left
        top, bottom = landmarks[upper][1], landmarks[lower][1]
        height = bottom - top
        if width < 1e-6 or height < 1e-6:
            continue
        weight = clamp((height / width - _OPEN_MIN) / (_OPEN_FULL - _OPEN_MIN))
        if weight <= 0.0:
            continue                                   # глаз закрыт: радужка не видна
        gx = ((landmarks[iris][0] - left) / width - 0.5) * 2.0
        gy = (0.5 - (landmarks[iris][1] - top) / height) * 2.0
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
