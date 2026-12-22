"""Калибровка «смотрю прямо»: запоминает обычное положение головы и вычитает его."""
import math


def _wrap(angle):
    return (angle + 180.0) % 360.0 - 180.0


class HeadZero:
    def __init__(self, keys, frames=30):
        self.keys, self.frames = tuple(keys), frames
        self.reset()

    def reset(self):
        self.samples, self.zero = [], None

    def apply(self, values):
        """Пока идёт калибровка, значения не меняются."""
        if not all(k in values for k in self.keys):
            return values
        if self.zero is None:
            self.samples.append([values[k] for k in self.keys])
            if len(self.samples) < self.frames:
                return values
            # круговое среднее: корректно и около +-180 градусов
            self.zero = [
                math.degrees(math.atan2(sum(math.sin(math.radians(a)) for a in column),
                                        sum(math.cos(math.radians(a)) for a in column)))
                for column in zip(*self.samples)
            ]
        for key, zero in zip(self.keys, self.zero):
            values[key] = _wrap(values[key] - zero)
        return values
