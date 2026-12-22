"""MimicMap Fusion Engine: несколько источников лица -> одна модель лица.

Что делает:
  * согласует оси и масштаб каналов с опорным источником (MediaPipe);
  * оценивает задержку источника и компенсирует её (короткая экстраполяция);
  * взвешивает источники: приоритет * качество * согласие с остальными;
  * сглаживает результат фильтром One Euro.

Модуль ничего не знает про камеру и сокеты: на вход идут наблюдения Obs,
на выход dict {канал: значение}. Поэтому новый источник (Eye Tracker,
3D Geometry) подключается добавлением SourceProfile и адаптера.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

HEAD_CHANNELS = ("headYaw", "headPitch", "headRoll")   # градусы
BLEND_CHANNELS = ("eyeBlinkLeft", "eyeBlinkRight", "jawOpen", "cheekPuff")  # 0..1
GAZE_CHANNELS = ("gazeX", "gazeY")                     # -1..1, взгляд
CHANNELS = HEAD_CHANNELS + BLEND_CHANNELS + GAZE_CHANNELS
SIGNED_CHANNELS = HEAD_CHANNELS + GAZE_CHANNELS   # ось источника может быть инвертирована
SCALED_CHANNELS = BLEND_CHANNELS + GAZE_CHANNELS  # шкалу приводим к опорному источнику
MIN_STD = {**{c: 3.0 for c in HEAD_CHANNELS}, **{c: 0.12 for c in GAZE_CHANNELS}}  # «двигается ли канал»


def wrap_angle(angle):
    return (angle + 180.0) % 360.0 - 180.0


def clamp(value, low=0.0, high=1.0):
    return max(low, min(high, value))


@dataclass
class Obs:
    """Одно наблюдение канала: значение, качество 0..1, время прихода (monotonic)."""
    value: float
    quality: float
    t: float


@dataclass
class SourceProfile:
    latency: float = 0.0     # начальная оценка задержки относительно опорного источника, с
    weights: dict = field(default_factory=lambda: {c: 1.0 for c in CHANNELS})
    sign: dict = field(default_factory=lambda: {c: 1 for c in SIGNED_CHANNELS})
    # True: знак осей головы и задержка подбираются автоматически по опорному источнику.
    # Пока знак не подтверждён, голова этого источника в результат не входит.
    auto_sync: bool = False
    auto_scale: bool = True


def _default_profiles():
    return {
        "mediapipe": SourceProfile(),
        "openseeface": SourceProfile(
            latency=0.06,
            weights={"headYaw": 1.0, "headPitch": 1.0, "headRoll": 1.0,
                     "eyeBlinkLeft": 0.6, "eyeBlinkRight": 0.6, "jawOpen": 0.5},
            auto_sync=True,
        ),
        # OpenSeeFace pupil tracking: gaze only; no weight in other channels
        "eyetracker": SourceProfile(
            weights={"gazeX": 1.0, "gazeY": 1.0}, auto_sync=True),
        "geometry": SourceProfile(
            weights={"jawOpen": 0.6, "cheekPuff": 0.6},
            auto_scale=False,
        ),
    }


@dataclass
class FusionConfig:
    reference: str = "mediapipe"
    profiles: dict = field(default_factory=_default_profiles)
    max_extrapolation: float = 0.08   # на сколько секунд вперёд можно «догонять» задержку
    max_age: float = 0.5              # старше этого наблюдение считается пропавшим
    disagree_head: float = 15.0       # градусов: больше - источники спорят
    disagree_blend: float = 0.5
    sync_period: float = 1.0          # как часто пересчитывать задержку и знаки
    smooth: bool = True


# (min_cutoff Гц, beta): подобрано «на глаз», нужно проверять на реальной камере
HEAD_FILTER = (2.5, 0.05)
BLEND_FILTER = (4.0, 0.7)
GAZE_FILTER = (3.0, 1.5)   # саккады быстрые, поэтому beta выше


def _limit(channel, value):
    """Держит значение в допустимом диапазоне канала."""
    if channel in HEAD_CHANNELS:
        return value
    return clamp(value, -1.0, 1.0) if channel in GAZE_CHANNELS else clamp(value)


class _Track:
    """Последние отсчёты одного канала одного источника."""

    def __init__(self, angle=False):
        self.items = deque(maxlen=6)   # (время прихода, значение, качество)
        self.angle = angle

    def push(self, t, value, quality):
        if self.items and t <= self.items[-1][0]:
            return False               # тот же пакет, повторно не берём
        self.items.append((t, value, quality))
        return True

    def at(self, now, latency, max_extrapolation, max_age):
        """Значение «на сейчас» с компенсацией задержки или None, если данные устарели."""
        if not self.items:
            return None
        t, value, quality = self.items[-1]
        if now - t > max_age:
            return None
        horizon = clamp((now - (t - latency)), 0.0, max_extrapolation)
        if horizon > 0.0 and len(self.items) >= 3:
            t0, v0, _ = self.items[-3]
            span = t - t0
            if span > 1e-3:
                delta = wrap_angle(value - v0) if self.angle else value - v0
                value += 0.5 * delta / span * horizon   # 0.5: осторожно, шум не раздуваем
        return value, quality


class OneEuro:
    """Фильтр One Euro: гасит дрожь на месте и почти не отстаёт на быстрых движениях."""

    def __init__(self, min_cutoff, beta, angle=False, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff, self.angle = min_cutoff, beta, d_cutoff, angle
        self.t = self.x = None
        self.dx = 0.0

    @staticmethod
    def _alpha(dt, cutoff):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, t, x):
        if self.t is None:
            self.t, self.x, self.dx = t, x, 0.0
            return x
        dt = max(t - self.t, 1e-3)
        delta = wrap_angle(x - self.x) if self.angle else x - self.x
        self.dx += self._alpha(dt, self.d_cutoff) * (delta / dt - self.dx)
        cutoff = self.min_cutoff + self.beta * abs(self.dx)
        self.x += self._alpha(dt, cutoff) * delta
        self.t = t
        return self.x


class _MomentMatcher:
    """Приводит шкалу источника к шкале опорного: совпадают среднее и разброс за ~10 с.

    Пока данных мало или канал почти не двигается, map() возвращает None,
    и такой канал в результат не входит (остаётся опорный источник).
    """

    def __init__(self, size=300, min_samples=90, min_std=0.03):
        self.ref, self.src = deque(maxlen=size), deque(maxlen=size)
        self.min_samples, self.min_std = min_samples, min_std

    def push_ref(self, value):
        self.ref.append(value)

    def push_src(self, value):
        self.src.append(value)

    def map(self, value):
        if len(self.ref) < self.min_samples or len(self.src) < self.min_samples:
            return None
        ref, src = np.asarray(self.ref), np.asarray(self.src)
        std_ref, std_src = float(ref.std()), float(src.std())
        if std_ref < self.min_std or std_src < self.min_std:
            return None
        return (value - float(src.mean())) / std_src * std_ref + float(ref.mean())


class _SyncEstimator:
    """По движению головы/глаз находит задержку и знак оси источника относительно опорного.

    Сравнивает кривые опорного и сравниваемого источников (корреляция Пирсона)
    при сдвиге 0..max_lag. Работает только когда канал реально двигается.
    """

    def __init__(self, window=4.0):
        self.window = window
        self.ref = {c: deque() for c in SIGNED_CHANNELS}
        self.src = {c: deque() for c in SIGNED_CHANNELS}

    def push(self, side, channel, t, value):
        series = (self.ref if side == "ref" else self.src)[channel]
        series.append((t, value))
        while series and t - series[0][0] > self.window:
            series.popleft()

    def estimate(self, step=1 / 30, max_lag=0.3):
        """{канал: (задержка_с, корреляция со знаком)} для каналов, где хватает данных."""
        out = {}
        for ch in SIGNED_CHANNELS:
            min_std = MIN_STD[ch]
            ref, src = self.ref[ch], self.src[ch]
            if len(ref) < 30 or len(src) < 20:
                continue
            rt, rv = np.asarray(ref).T
            st, sv = np.asarray(src).T
            lo, hi = max(rt[0], st[0]), min(rt[-1], st[-1] - max_lag)
            if hi - lo < 1.5:
                continue
            grid = np.arange(lo, hi, step)
            ref_curve = np.interp(grid, rt, rv)
            if ref_curve.std() < min_std:
                continue
            lags = np.arange(0.0, max_lag + 1e-9, step)
            corrs = []
            for lag in lags:
                src_curve = np.interp(grid + lag, st, sv)
                if src_curve.std() < min_std:
                    corrs.append(0.0)
                else:
                    corrs.append(float(np.corrcoef(ref_curve, src_curve)[0, 1]))
            mags = [abs(c) for c in corrs]
            k = int(np.argmax(mags))
            lag = float(lags[k])
            if 0 < k < len(mags) - 1:   # уточнение параболой между шагами сетки
                a, b, c = mags[k - 1], mags[k], mags[k + 1]
                den = a - 2 * b + c
                if abs(den) > 1e-9:
                    lag += 0.5 * (a - c) / den * step
            out[ch] = (max(lag, 0.0), corrs[k])
        return out


class FusionEngine:
    def __init__(self, config=None):
        self.cfg = config or FusionConfig()
        profiles, ref = self.cfg.profiles, self.cfg.reference
        self.latency = {s: p.latency for s, p in profiles.items()}
        self.sign = {s: {c: p.sign.get(c, 1) for c in SIGNED_CHANNELS} for s, p in profiles.items()}
        self.votes = {s: {c: 0 for c in SIGNED_CHANNELS} for s in profiles}
        self.verified = {s: {c: not p.auto_sync for c in SIGNED_CHANNELS} for s, p in profiles.items()}
        self._reset_matchers()
        self.status = {}
        self.reset_tracking()

    def _reset_matchers(self):
        ref = self.cfg.reference
        self.matchers = {
            source: {channel: _MomentMatcher() for channel in SCALED_CHANNELS}
            for source in self.cfg.profiles
            if source != ref
        }

    def reset_calibration(self):
        """Forget learned signs, scales and delays before calibrating sources again."""
        profiles = self.cfg.profiles
        self.latency = {source: profile.latency for source, profile in profiles.items()}
        self.sign = {
            source: {channel: profile.sign.get(channel, 1) for channel in SIGNED_CHANNELS}
            for source, profile in profiles.items()
        }
        self.votes = {
            source: {channel: 0 for channel in SIGNED_CHANNELS}
            for source in profiles
        }
        self.verified = {
            source: {
                channel: not profile.auto_sync for channel in SIGNED_CHANNELS
            }
            for source, profile in profiles.items()
        }
        self._reset_matchers()
        self.status = {}
        self.reset_tracking()

    def reset_tracking(self):
        """Сброс кадров и фильтров (выученные задержка, знаки и шкалы остаются)."""
        profiles, ref = self.cfg.profiles, self.cfg.reference
        self.tracks = {s: {c: _Track(angle=c in HEAD_CHANNELS) for c in CHANNELS} for s in profiles}
        self.estimators = {s: _SyncEstimator() for s, p in profiles.items()
                           if p.auto_sync and s != ref}
        self.filters = {
            c: OneEuro(*(HEAD_FILTER if c in HEAD_CHANNELS
                         else GAZE_FILTER if c in GAZE_CHANNELS else BLEND_FILTER),
                       angle=c in HEAD_CHANNELS)
            for c in CHANNELS
        }
        self._next_sync = None

    def update(self, now, observations):
        """observations: {источник: {канал: Obs}} -> {канал: итоговое значение}."""
        for src, channels in observations.items():
            if src in self.tracks:
                for ch, obs in channels.items():
                    self._push(src, ch, obs)
        self._maybe_calibrate(now)
        fused, used = {}, {}
        for ch in CHANNELS:
            cands = self._candidates(ch, now)
            if not cands:
                continue
            value = self._blend(ch, cands)
            if self.cfg.smooth:
                value = self.filters[ch](now, value)
            fused[ch] = _limit(ch, value)
            used[ch] = {s: round(w, 3) for s, _, w in cands}
        self.status = {
            "latency": dict(self.latency),
            "sign": {s: dict(v) for s, v in self.sign.items()},
            "verified": {s: dict(v) for s, v in self.verified.items()},
            "weights": used,
        }
        return fused

    def _push(self, src, ch, obs):
        ref = self.cfg.reference
        raw = obs.value
        value = raw * self.sign[src][ch] if (ch in SIGNED_CHANNELS and src != ref) else raw
        if not self.tracks[src][ch].push(obs.t, value, obs.quality):
            return
        if ch in SIGNED_CHANNELS:
            # оценщик получает «сырые» значения: по знаку корреляции находим нужный знак оси
            if src == ref:
                for est in self.estimators.values():
                    est.push("ref", ch, obs.t, raw)
            elif src in self.estimators:
                self.estimators[src].push("src", ch, obs.t, raw)
        if ch in SCALED_CHANNELS and self.cfg.profiles[src].auto_scale:
            if src == ref:
                for matchers in self.matchers.values():
                    matchers[ch].push_ref(raw)
            else:
                self.matchers[src][ch].push_src(value)

    def _maybe_calibrate(self, now):
        if self._next_sync is None:
            self._next_sync = now + self.cfg.sync_period
            return
        if now < self._next_sync:
            return
        self._next_sync = now + self.cfg.sync_period
        for src, estimator in self.estimators.items():
            lags = []
            for ch, (lag, corr) in estimator.estimate().items():
                if abs(corr) < 0.8:
                    continue
                lags.append(lag)
                votes = self.votes[src][ch] + (1 if corr > 0 else -1)
                self.votes[src][ch] = int(clamp(votes, -5, 5))
                if abs(self.votes[src][ch]) >= 3:     # знак подтверждён несколькими окнами подряд
                    sign = 1 if self.votes[src][ch] > 0 else -1
                    if sign != self.sign[src][ch] and ch in SCALED_CHANNELS:
                        self.matchers[src][ch].src.clear()   # в окне значения со старым знаком
                    self.sign[src][ch] = sign
                    self.verified[src][ch] = True
            if lags:
                self.latency[src] += 0.2 * (float(np.median(lags)) - self.latency[src])

    def _candidates(self, ch, now):
        cfg, out = self.cfg, []
        for src, profile in cfg.profiles.items():
            got = self.tracks[src][ch].at(now, self.latency[src],
                                          cfg.max_extrapolation, cfg.max_age)
            if got is None:
                continue
            value, quality = got
            if src != cfg.reference:
                if ch in SIGNED_CHANNELS and not self.verified[src][ch]:
                    continue
                if ch in SCALED_CHANNELS and profile.auto_scale:
                    value = self.matchers[src][ch].map(value)
                    if value is None:
                        continue
                    value = _limit(ch, value)
            weight = profile.weights.get(ch, 0.0) * clamp(quality)
            if weight > 1e-3:
                out.append((src, value, weight))
        return out

    def _blend(self, ch, cands):
        angle = ch in HEAD_CHANNELS
        limit = self.cfg.disagree_head if angle else self.cfg.disagree_blend
        cands = sorted(cands, key=lambda c: -c[2])   # сильнейший источник - база
        base = cands[0][1]
        total = weighted = 0.0
        for i, (_, value, weight) in enumerate(cands):
            delta = wrap_angle(value - base) if angle else value - base
            if i > 0 and abs(delta) > limit:
                weight *= 0.25                        # спорящему источнику доверяем меньше
            total += weight
            weighted += weight * delta
        return base + weighted / total
