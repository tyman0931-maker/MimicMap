"""Мост MediaPipe + OpenSeeFace с одним захватом камеры.

OpenSeeFace запускается отдельным процессом и получает RGB-кадры через stdin,
а результаты возвращает бинарными UDP-пакетами. OpenSeeFace управляет бровями,
а Fusion объединяет остальные подключённые каналы.
"""
from __future__ import annotations

import math
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2

from .eyetracker import blendshape_gaze, openseeface_gaze
from .fusion import BLEND_CHANNELS, HEAD_CHANNELS, FusionEngine, Obs, clamp
from .headzero import HeadZero
from .runtime_paths import resource_path, user_data_dir

# Размер пакета следует формату OpenSeeFace facetracker.py / OpenSee.cs.
_PACKET_SIZE = 1785
_FEATURES = (
    "eye_left", "eye_right",
    "eyebrow_steepness_left", "eyebrow_up_down_left", "eyebrow_quirk_left",
    "eyebrow_steepness_right", "eyebrow_up_down_right", "eyebrow_quirk_right",
    "mouth_corner_updown_left", "mouth_corner_inout_left",
    "mouth_corner_updown_right", "mouth_corner_inout_right",
    "mouth_open", "mouth_wide",
)
BROW_DEADZONE = 0.12
BROW_SMOOTHING = 0.65
BROW_MAX_STEP = 0.12


def parse_openseeface_packet(packet: bytes) -> dict | None:
    """Разбирает один бинарный UDP-пакет OpenSeeFace в понятный dict."""
    if len(packet) != _PACKET_SIZE:
        return None
    try:
        timestamp = struct.unpack_from("<d", packet, 0)[0]
        face_id = struct.unpack_from("<i", packet, 8)[0]
        width, height = struct.unpack_from("<ff", packet, 12)
        eye_right, eye_left = struct.unpack_from("<ff", packet, 20)
        success = struct.unpack_from("<B", packet, 28)[0]
        pnp_error = struct.unpack_from("<f", packet, 29)[0]
        quat = struct.unpack_from("<4f", packet, 33)
        euler = struct.unpack_from("<3f", packet, 49)
        translation = struct.unpack_from("<3f", packet, 61)
        confidences = struct.unpack_from("<68f", packet, 73)
        landmark_values = struct.unpack_from("<136f", packet, 345)
        # facetracker serializes its row/column coordinates as image x/y here.
        landmarks = tuple(
            (landmark_values[index], landmark_values[index + 1])
            for index in range(0, len(landmark_values), 2)
        )
        # 70 fitted 3D points follow the 68 2D landmarks; features start at 1729.
        features = struct.unpack_from("<14f", packet, 1729)
    except struct.error:
        return None
    result = {
        "timestamp": timestamp, "face_id": face_id,
        "width": width, "height": height, "success": bool(success),
        "confidence": sum(confidences) / len(confidences),
        "pnp_error": pnp_error,
        "eye_open_right": eye_right, "eye_open_left": eye_left,
        "landmarks": landmarks,
        "landmark_confidence": confidences,
        # cv2.RQDecomp3x3 в OpenSeeFace уже даёт градусы
        "head_pitch": euler[0],
        "head_yaw": euler[1],
        "head_roll": euler[2],
        "head_quaternion": quat, "head_translation": translation,
    }
    result.update(dict(zip(_FEATURES, features)))
    return result


class OpenSeeFaceBridge:
    def __init__(self, repo_dir, python_executable=None, width=640, height=360, fps=30, model=3):
        self.bundled = getattr(sys, "frozen", False)
        if self.bundled:
            self.repo_dir = resource_path("OpenSeeFace-runtime")
            self.script = self.repo_dir / "facetracker.exe"
            self.python = str(self.script)
        else:
            self.repo_dir = Path(repo_dir).expanduser().resolve()
            self.script = self.repo_dir / "facetracker.py"
            self.python = python_executable or sys.executable
        if not self.script.is_file():
            raise FileNotFoundError(
                f"Не найден OpenSeeFace {'facetracker.exe' if self.bundled else 'facetracker.py'}: "
                f"{self.script}"
            )
        self.width, self.height, self.fps = int(width), int(height), int(fps)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.sock.settimeout(0.25)
        self.latest = None
        self.last_packet_at = 0.0
        self.latest_rx = None  # (пакет, время прихода) одной записью
        self.error = None
        self._closed = False
        self._stop = threading.Event()
        self._receiver = threading.Thread(target=self._receive, daemon=True)
        cmd = [str(self.script)] if self.bundled else [
            self.python, str(self.script)
        ]
        cmd.extend([
            "--raw-rgb", "1", "-W", str(self.width),
            "-H", str(self.height), "-F", str(self.fps), "-c", "0", "-m", "1",
            "--faces", "1", "--model", str(int(model)), "--gaze-tracking", "1",
            "--silent", "1", "--ip", "127.0.0.1", "--port", str(self.port),
        ])
        self.log_path = user_data_dir() / "logs" / "openseeface.log"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "wb")
        try:
            self.process = subprocess.Popen(
                cmd, cwd=str(self.repo_dir), stdin=subprocess.PIPE,
                stdout=self._log, stderr=subprocess.STDOUT, bufsize=0,
            )
        except OSError:
            self.sock.close()
            self._log.close()
            raise
        self._pending = None
        self._pending_lock = threading.Lock()
        self._has_frame = threading.Event()
        self._writer = threading.Thread(target=self._write, daemon=True)
        self._writer.start()
        self._receiver.start()
        time.sleep(0.15)
        if self.process.poll() is not None:
            self.close()
            raise RuntimeError("OpenSeeFace не запустился. Проверь встроенные файлы и модель трекера. "
                               f"Подробности: {self.log_path}")

    def _receive(self):
        while not self._stop.is_set():
            try:
                packet, _ = self.sock.recvfrom(8192)
                parsed = parse_openseeface_packet(packet)
                if parsed is not None:
                    now = time.monotonic()
                    self.latest = parsed
                    self.last_packet_at = now
                    self.latest_rx = (parsed, now)
            except socket.timeout:
                continue
            except OSError:
                break

    def submit(self, frame):
        """Не блокирует камеру: запоминает только самый свежий кадр."""
        if self.process.poll() is not None:
            self.error = f"Процесс OpenSeeFace завершился, см. {self.log_path}"
            return
        with self._pending_lock:
            self._pending = frame.copy()
        self._has_frame.set()

    def _write(self):
        while not self._stop.is_set():
            if not self._has_frame.wait(0.25):
                continue
            with self._pending_lock:
                frame, self._pending = self._pending, None
                self._has_frame.clear()
            if frame is None:
                continue
            try:
                resized = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
                data = memoryview(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).tobytes())
                while data:  # без буфера write может записать только часть кадра
                    data = data[self.process.stdin.write(data):]
            except (BrokenPipeError, OSError, ValueError) as exc:
                self.error = str(exc)
                break

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        try:
            self.sock.close()
        except OSError:
            pass
        if getattr(self, "process", None) is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        # процесс уже остановлен, поэтому зависшая запись кадра прервётся
        if getattr(self, "_writer", None):
            self._writer.join(timeout=1)
        if getattr(self, "_log", None):
            self._log.close()
        if getattr(self, "_receiver", None) and self._receiver.is_alive():
            self._receiver.join(timeout=0.5)


class HybridDiagnosticSource:
    """MediaPipe остаётся главным источником; OpenSeeFace получает те же кадры."""
    def __init__(self, camera=0, openseeface_dir=None, openseeface_python=None, model=3,
                 tongue_threshold=0.62, tongue_min_duration=1.0):
        if not getattr(sys, "frozen", False) and not openseeface_dir:
            raise ValueError("Для режима hybrid укажи папку OpenSeeFace (--openseeface-dir).")
        from .sources import MediaPipeSource
        self.primary = MediaPipeSource(
            camera,
            tongue_threshold=tongue_threshold,
            tongue_min_duration=tongue_min_duration,
        )
        self.bridge = None
        try:
            self.bridge = OpenSeeFaceBridge(openseeface_dir, openseeface_python, model=model)
        except Exception:
            self.primary.close()
            raise
        self.frame = None
        self.landmarks = None
        self.calibration_progress = 0.0
        self.debug = {}
        self.head_zero = HeadZero(("osf_head_yaw", "osf_head_pitch", "osf_head_roll"))
        self._last_timestamp = None
        self.packet_at = 0.0  # когда пришёл пакет из self.debug
        self._closed = False

    def reset_head_zero(self):
        self.primary.reset_head_zero()
        self.head_zero.reset()

    def reset_calibration(self):
        self.primary.reset_calibration()
        self.head_zero.reset()

    @property
    def calibration_status(self):
        return {
            "mediapipe": self.primary.calibration_status,
            "openseeface": {
                "head": {
                    "progress": min(
                        len(self.head_zero.samples) / self.head_zero.frames, 1.0
                    ),
                    "ready": self.head_zero.zero is not None,
                },
            },
        }

    def read(self):
        values = self.primary.read()
        self.frame, self.landmarks = self.primary.frame, self.primary.landmarks
        self.calibration_progress = self.primary.calibration_progress
        if self.frame is None:
            return values
        self.bridge.submit(self.frame)
        rx = self.bridge.latest_rx
        packet, packet_at = rx if rx else (None, 0.0)
        fresh = packet is not None and time.monotonic() - packet_at < 0.5
        self.debug = packet if fresh else {}
        self.packet_at = packet_at if fresh else 0.0
        if values is None:
            return None  # лица нет: не шлём в VTS нули
        result = dict(values)
        if self.bridge.error:
            result["hybrid_openseeface_error"] = self.bridge.error
        if fresh:
            for key, value in packet.items():
                if isinstance(value, (int, float, bool)):
                    result[f"osf_{key}"] = value
            if packet["success"]:
                # один и тот же пакет не должен попадать в калибровку дважды
                if self.head_zero.zero is not None or packet["timestamp"] != self._last_timestamp:
                    self._last_timestamp = packet["timestamp"]
                    self.head_zero.apply(result)
        result["hybrid_openseeface_online"] = float(fresh)
        result["hybrid_openseeface_confidence"] = float(packet.get("confidence", 0.0)) if fresh else 0.0
        return result

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.bridge:
            self.bridge.close()
        self.primary.close()


_OSF_HEAD_KEYS = (("headYaw", "osf_head_yaw"), ("headPitch", "osf_head_pitch"),
                  ("headRoll", "osf_head_roll"))


def _osf_quality(packet):
    """0..1 по средней уверенности ландмарков (пороги 0.4..0.8 не подбирались на реальных данных)."""
    return clamp((packet.get("confidence", 0.0) - 0.4) / 0.4)


def _osf_head_quality(packet):
    """Для головы дополнительно штрафуем большую ошибку PnP."""
    pnp = packet.get("pnp_error", 0.0)
    return _osf_quality(packet) / (1.0 + max(0.0, pnp - 10.0) / 10.0)


class _BrowSignalFilter:
    def __init__(
        self,
        deadzone=BROW_DEADZONE,
        smoothing=BROW_SMOOTHING,
        right_gain=1.0,
        left_gain=1.0,
    ):
        self.deadzone = deadzone
        self.smoothing = smoothing
        self.right_gain = clamp(float(right_gain), 0.0, 3.0)
        self.left_gain = clamp(float(left_gain), 0.0, 3.0)
        self.reset()

    def reset(self):
        self._last_timestamp = None
        self.left = 0.0
        self.right = 0.0
        self._left_sign = 0
        self._right_sign = 0
        self._left_pending_sign = 0
        self._right_pending_sign = 0
        self._left_pending_frames = 0
        self._right_pending_frames = 0

    def configure(self, deadzone, smoothing, right_gain=1.0, left_gain=1.0):
        self.deadzone = clamp(float(deadzone), 0.0, 0.3)
        self.smoothing = clamp(float(smoothing), 0.0, 0.9)
        self.right_gain = clamp(float(right_gain), 0.0, 3.0)
        self.left_gain = clamp(float(left_gain), 0.0, 3.0)

    def apply(self, left, right, timestamp=None):
        if timestamp is not None and timestamp == self._last_timestamp:
            return self._apply_deadzone(self.left), self._apply_deadzone(self.right)
        self._last_timestamp = timestamp
        left = clamp(left * self.left_gain, -1.0, 1.0)
        right = clamp(right * self.right_gain, -1.0, 1.0)
        if self.smoothing <= 0.0:
            self.left = left
            self.right = right
            return (
                self._apply_deadzone(self.left),
                self._apply_deadzone(self.right),
            )
        left = self._confirmed_value(left, "left")
        right = self._confirmed_value(right, "right")
        left_target = self.smoothing * self.left + (1.0 - self.smoothing) * left
        right_target = self.smoothing * self.right + (1.0 - self.smoothing) * right
        self.left = self._limit_step(self.left, left_target)
        self.right = self._limit_step(self.right, right_target)
        return (
            self._apply_deadzone(self.left),
            self._apply_deadzone(self.right),
        )

    def _confirmed_value(self, value, side):
        sign = 1 if value > 0.12 else -1 if value < -0.12 else 0
        confirmed = getattr(self, f"_{side}_sign")
        pending = getattr(self, f"_{side}_pending_sign")
        pending_frames = getattr(self, f"_{side}_pending_frames")

        if sign == 0:
            setattr(self, f"_{side}_pending_sign", 0)
            setattr(self, f"_{side}_pending_frames", 0)
            return value

        if confirmed == 0:
            setattr(self, f"_{side}_sign", sign)
            setattr(self, f"_{side}_pending_sign", 0)
            setattr(self, f"_{side}_pending_frames", 0)
            return value

        if sign == confirmed:
            setattr(self, f"_{side}_pending_sign", 0)
            setattr(self, f"_{side}_pending_frames", 0)
            return value

        if sign == pending:
            pending_frames += 1
        else:
            pending = sign
            pending_frames = 1
        setattr(self, f"_{side}_pending_sign", pending)
        setattr(self, f"_{side}_pending_frames", pending_frames)

        if pending_frames >= 3:
            setattr(self, f"_{side}_sign", sign)
            setattr(self, f"_{side}_pending_sign", 0)
            setattr(self, f"_{side}_pending_frames", 0)
            return value
        return 0.0

    def _limit_step(self, previous, target):
        if abs(previous) <= 0.02:
            return target
        delta = target - previous
        if abs(delta) <= BROW_MAX_STEP:
            return target
        return previous + math.copysign(BROW_MAX_STEP, delta)

    def _apply_deadzone(self, value):
        magnitude = abs(value)
        if magnitude <= self.deadzone:
            return 0.0
        adjusted = (magnitude - self.deadzone) / (1.0 - self.deadzone)
        return math.copysign(adjusted, value)


BROW_ROLL_LIMIT_DEGREES = 25.0


def _brow_head_roll_is_safe(head_roll):
    if head_roll is None:
        return True
    try:
        roll = float(head_roll)
    except (TypeError, ValueError):
        return True
    return math.isfinite(roll) and abs(roll) < BROW_ROLL_LIMIT_DEGREES


def _openseeface_brow_blendshapes(packet, signal_filter=None, head_roll=None):
    """Converts OpenSeeFace's signed brow motion into 0..1 brow blendshapes."""
    if not _brow_head_roll_is_safe(head_roll):
        return None
    try:
        confidence = float(packet.get("confidence", 0.0)) if packet else 0.0
    except (TypeError, ValueError):
        confidence = 0.0
    if (
        not packet
        or not packet.get("success")
        or not math.isfinite(confidence)
        or confidence < 0.70
    ):
        return None
    signals = _openseeface_brow_signals(packet)
    if signals is None:
        return None
    left, right = signals
    left = clamp(-left, -1.0, 1.0)
    right = clamp(-right, -1.0, 1.0)
    if signal_filter is not None:
        left, right = signal_filter.apply(left, right, packet.get("timestamp"))
    left_up, right_up = clamp(-left), clamp(-right)
    left_down, right_down = clamp(left), clamp(right)
    return {
        "browInnerUp": min(left_up, right_up),
        "browOuterUpLeft": left_up,
        "browOuterUpRight": right_up,
        "browDownLeft": left_down,
        "browDownRight": right_down,
    }


def _openseeface_brow_signals(packet):
    if not packet or not packet.get("success"):
        return None
    try:
        left = float(packet["eyebrow_up_down_left"])
        right = float(packet["eyebrow_up_down_right"])
    except (KeyError, TypeError, ValueError):
        return None
    if not math.isfinite(left) or not math.isfinite(right):
        return None
    return left, right


def _openseeface_brow_raw_state(packet):
    if not packet:
        return "missing"
    if "eyebrow_up_down_left" not in packet or "eyebrow_up_down_right" not in packet:
        return "missing"
    try:
        left = float(packet["eyebrow_up_down_left"])
        right = float(packet["eyebrow_up_down_right"])
    except (TypeError, ValueError):
        return "invalid"
    if not math.isfinite(left) or not math.isfinite(right):
        return "invalid"
    if left == 0.0 and right == 0.0:
        return "zero"
    return "valid"


def _openseeface_brow_reject_reason(
    packet, head_roll=None, *, stale=False, process_error=False
):
    if process_error:
        return "process_error"
    if stale or not packet:
        return "stale"
    if not _brow_head_roll_is_safe(head_roll):
        return "unsafe_roll"
    try:
        confidence = float(packet.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    if not math.isfinite(confidence) or confidence < 0.70:
        return "low_confidence"
    raw_state = _openseeface_brow_raw_state(packet)
    if raw_state == "missing":
        return "missing_raw"
    if raw_state == "invalid":
        return "invalid_raw"
    if not packet.get("success"):
        return "missing_raw"
    return "none"


def _use_openseeface_brows(
    result,
    packet,
    signal_filter=None,
    head_roll=None,
    *,
    stale=False,
    process_error=False,
    reject_reason=None,
):
    raw_signals = _openseeface_brow_signals(packet)
    blendshapes = _openseeface_brow_blendshapes(
        packet, signal_filter, head_roll
    )
    reason = reject_reason
    if reason is None:
        reason = _openseeface_brow_reject_reason(
            packet, head_roll, stale=stale, process_error=process_error
        )
    raw_state = _openseeface_brow_raw_state(packet)
    packet_keys = packet or {}
    result["hybrid_brows_openseeface"] = float(blendshapes is not None)
    result["osf_brow_reject_reason"] = reason
    result["osf_brow_raw_state"] = raw_state
    result["osf_brow_left_raw_valid"] = bool(
        raw_state not in ("missing", "invalid")
        and "eyebrow_up_down_left" in packet_keys
    )
    result["osf_brow_right_raw_valid"] = bool(
        raw_state not in ("missing", "invalid")
        and "eyebrow_up_down_right" in packet_keys
    )
    result["osf_brow_left_raw"] = raw_signals[0] if raw_signals is not None else 0.0
    result["osf_brow_right_raw"] = raw_signals[1] if raw_signals is not None else 0.0
    result["osf_brow_left"] = (
        blendshapes["browOuterUpLeft"] - blendshapes["browDownLeft"]
        if blendshapes is not None else 0.0
    )
    result["osf_brow_right"] = (
        blendshapes["browOuterUpRight"] - blendshapes["browDownRight"]
        if blendshapes is not None else 0.0
    )
    if blendshapes is not None:
        result.update(blendshapes)
    elif signal_filter is not None:
        signal_filter.reset()


def _couple_brows_to_blinks(result, strength=0.15):
    for side, blink_key, up_key, down_key in (
        ("Left", "eyeBlinkLeft", "browOuterUpLeft", "browDownLeft"),
        ("Right", "eyeBlinkRight", "browOuterUpRight", "browDownRight"),
    ):
        del side
        blink = clamp(float(result.get(blink_key, 0.0)), 0.0, 1.0)
        if blink <= 0.0:
            continue
        coupling = clamp(blink * strength, 0.0, strength)
        result[down_key] = clamp(float(result.get(down_key, 0.0)) + coupling)
        result[up_key] = clamp(float(result.get(up_key, 0.0)) * (1.0 - coupling))
    return result


_BROW_KEYS = (
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "browDownLeft",
    "browDownRight",
)


def _mediapipe_brows_valid(result):
    if not result:
        return False
    for key in _BROW_KEYS:
        if key not in result:
            return False
        try:
            value = float(result[key])
        except (TypeError, ValueError):
            return False
        if not math.isfinite(value) or value < 0.0 or value > 1.0:
            return False
    return True


class HybridFusionSource(HybridDiagnosticSource):
    """MediaPipe + OpenSeeFace через Fusion Engine.

    Голова, веки и рот в результате - слитые значения. Исходные значения MediaPipe
    остаются рядом под именами mp_<канал>, чтобы можно было сравнить.
    """

    def __init__(self, camera=0, openseeface_dir=None, openseeface_python=None, model=3,
                 swap_eyes=False, config=None, tongue_threshold=0.62,
                 tongue_min_duration=1.0):
        super().__init__(
            camera, openseeface_dir, openseeface_python, model,
            tongue_threshold=tongue_threshold,
            tongue_min_duration=tongue_min_duration,
        )
        self.swap_eyes = swap_eyes  # True, если левый/правый глаз OpenSeeFace перепутаны с MediaPipe
        self.fusion = FusionEngine(config)
        self.brow_signal_filter = _BrowSignalFilter()
        self._last_valid_osf_brows = None
        self._last_valid_osf_brows_at = 0.0
        self._previous_brow_state = None
        self.flow_metrics = None

    @property
    def calibration_status(self):
        status = self.fusion.status.get("verified", {})

        def verified_progress(source, channels):
            source_status = status.get(source, {})
            complete = sum(bool(source_status.get(channel, False)) for channel in channels)
            total = len(channels)
            return {
                "progress": complete / total if total else 1.0,
                "complete": complete,
                "total": total,
                "ready": complete == total,
            }

        return {
            **super().calibration_status,
            "fusion": {
                "openseeface_head": verified_progress("openseeface", HEAD_CHANNELS),
                "openseeface_gaze": verified_progress(
                    "eyetracker", ("gazeX", "gazeY")
                ),
            },
        }

    def set_brow_filter_settings(
        self, deadzone, smoothing, right_gain=1.0, left_gain=1.0
    ):
        self.brow_signal_filter.configure(deadzone, smoothing, right_gain, left_gain)

    def reset_head_zero(self):
        super().reset_head_zero()
        self.fusion.reset_tracking()

    def reset_calibration(self):
        super().reset_calibration()
        self.fusion.reset_calibration()
        self.brow_signal_filter.reset()

    def _observations(self, result, now):
        """Переводит значения источников в единые каналы Fusion Engine."""
        # голову сливаем только когда у обоих источников готов «нуль»,
        # иначе углы в разных системах отсчёта
        head_ready = self.primary.head_zero.zero is not None and self.head_zero.zero is not None
        mediapipe = {}
        for ch in HEAD_CHANNELS:
            if head_ready and ch in result:
                mediapipe[ch] = Obs(result[ch], 1.0, now)
        for ch in BLEND_CHANNELS:
            raw_key = {
                "jawOpen": "blendshapeJawOpen",
                "cheekPuff": "blendshapeCheekPuff",
            }.get(ch, ch)
            if raw_key in result:
                mediapipe[ch] = Obs(result[raw_key], 1.0, now)
        if any(key.startswith("eyeLook") for key in result):
            mediapipe["gazeX"], mediapipe["gazeY"] = (
                Obs(v, 1.0, now) for v in blendshape_gaze(result))

        geometry = {}
        for ch, key in (
            ("jawOpen", "geometryJawOpen"),
            ("cheekPuff", "geometryCheekPuff"),
        ):
            if key in result:
                geometry[ch] = Obs(result[key], 1.0, now)

        packet = self.debug
        gaze_started = time.perf_counter()
        gaze = openseeface_gaze(packet)
        gaze_inference_ms = (time.perf_counter() - gaze_started) * 1000.0
        result["openseeface_gaze_inference_ms"] = gaze_inference_ms
        eyetracker = {}
        if gaze is not None:
            gaze_x, gaze_y, quality = gaze
            result["openseeface_gaze_x"] = gaze_x
            result["openseeface_gaze_y"] = gaze_y
            result["openseeface_gaze_quality"] = quality
            gaze_at = self.packet_at if self.packet_at else now
            eyetracker["gazeX"] = Obs(gaze_x, quality, gaze_at)
            eyetracker["gazeY"] = Obs(gaze_y, quality, gaze_at)
        else:
            result["openseeface_gaze_x"] = 0.0
            result["openseeface_gaze_y"] = 0.0
            result["openseeface_gaze_quality"] = 0.0

        openseeface = {}
        if packet and packet.get("success") and self.packet_at:
            t, q_blend = self.packet_at, _osf_quality(packet)
            if head_ready:
                q_head = _osf_head_quality(packet)
                for ch, key in _OSF_HEAD_KEYS:
                    if key in result:
                        openseeface[ch] = Obs(result[key], q_head, t)
            left, right = ("right", "left") if self.swap_eyes else ("left", "right")
            for ch, side in (("eyeBlinkLeft", left), ("eyeBlinkRight", right)):
                key = f"osf_eye_open_{side}"
                if key in result:
                    openseeface[ch] = Obs(clamp(1.0 - result[key]), q_blend, t)  # открытость -> закрытость
            if "osf_mouth_open" in result:
                openseeface["jawOpen"] = Obs(result["osf_mouth_open"], q_blend, t)
        return {
            "mediapipe": mediapipe,
            "geometry": geometry,
            "openseeface": openseeface,
            "eyetracker": eyetracker,
        }

    def _update_flow_metrics(self, now, result=None, fusion_ms=None):
        packet_age_ms = (
            max(0.0, now - self.packet_at) * 1000.0
            if self.packet_at else None
        )
        osf_fresh = (
            bool(self.debug.get("success"))
            and packet_age_ms is not None
            and packet_age_ms <= 500.0
        )
        tracker_loaded = getattr(self.primary, "_tongue_tracker", None) is not None
        if result is not None:
            gaze_quality = float(result.get("openseeface_gaze_quality", 0.0))
            gaze_ms = result.get("openseeface_gaze_inference_ms")
        else:
            gaze_quality = 0.0
            gaze_ms = None
        tongue_ms = (
            getattr(self.primary, "tongue_tracking_ms", None)
            if result is not None else None
        )
        gaze_weights = self.fusion.status.get("weights", {})
        gaze_used = result is not None and (
            gaze_weights.get("gazeX", {}).get("eyetracker", 0.0) > 0.0
            or gaze_weights.get("gazeY", {}).get("eyetracker", 0.0) > 0.0
        )
        osf_weights = self.fusion.status.get("weights", {})
        osf_used = any(
            osf_weights.get(channel, {}).get("openseeface", 0.0) > 0.0
            for channel in HEAD_CHANNELS + BLEND_CHANNELS
        )
        self.flow_metrics = {
            "mode": "hybrid",
            "calibration": self.calibration_status,
            "mediapipe": {
                "status": "active" if result is not None else "no_face",
                "ms": getattr(self.primary, "inference_ms", None),
            },
            "openseeface": {
                "status": (
                    "error" if getattr(getattr(self, "bridge", None), "error", None)
                    else "active" if osf_fresh
                    else "offline"
                ),
                "age_ms": packet_age_ms,
                "lag_ms": self.fusion.status.get("latency", {}).get(
                    "openseeface", 0.0
                ) * 1000.0,
                "confidence": float(self.debug.get("confidence", 0.0)),
                "used": osf_used,
            },
            "osf_gaze": {
                "status": (
                    "active" if gaze_used
                    else "calibrating" if gaze_quality > 0.0
                    else "no_signal"
                ),
                "quality": gaze_quality,
                "ms": gaze_ms,
            },
            "tongue": {
                "status": (
                    "active" if tracker_loaded and result is not None
                    else "no_face" if tracker_loaded
                    else "offline"
                ),
                "ms": tongue_ms,
                "confidence": (
                    float(result.get("tongueConfidence", 0.0))
                    if result is not None else 0.0
                ),
            },
            "fusion": {
                "status": "active" if result is not None else "waiting",
                "ms": fusion_ms,
            },
        }

    def read(self):
        result = super().read()
        if result is None or self.frame is None:
            self._update_flow_metrics(time.monotonic())
            return result
        mediapipe_brows = {
            key: float(result.get(key, 0.0))
            for key in (
                "browInnerUp",
                "browOuterUpLeft",
                "browOuterUpRight",
                "browDownLeft",
                "browDownRight",
            )
        }
        mp_brow_valid = _mediapipe_brows_valid(result)
        relative_roll = (
            result.get("osf_head_roll") if self.head_zero.zero is not None else None
        )
        roll_safe = _brow_head_roll_is_safe(relative_roll)
        process_error = bool(
            getattr(getattr(self, "bridge", None), "error", None)
            or (
                getattr(getattr(self, "bridge", None), "process", None) is not None
                and getattr(self.bridge.process, "poll", lambda: None)() is not None
            )
        )
        stale = not self.packet_at or time.monotonic() - self.packet_at >= 0.5
        _use_openseeface_brows(
            result,
            self.debug,
            self.brow_signal_filter,
            relative_roll,
            stale=stale,
            process_error=process_error,
        )
        if result.get("hybrid_brows_openseeface", 0.0):
            self._last_valid_osf_brows = {
                key: float(result.get(key, 0.0)) for key in _BROW_KEYS
            }
            self._last_valid_osf_brows_at = time.monotonic()
            brow_state = "osf_active"
        elif (
            roll_safe
            and getattr(self, "_last_valid_osf_brows", None) is not None
            and time.monotonic() - self._last_valid_osf_brows_at < 0.25
        ):
            result.update(dict(self._last_valid_osf_brows))
            result["osf_brow_left"] = (
                self._last_valid_osf_brows["browOuterUpLeft"]
                - self._last_valid_osf_brows["browDownLeft"]
            )
            result["osf_brow_right"] = (
                self._last_valid_osf_brows["browOuterUpRight"]
                - self._last_valid_osf_brows["browDownRight"]
            )
            brow_state = "osf_hold"
        else:
            result.update(mediapipe_brows)
            brow_state = (
                "mediapipe_fallback"
                if mp_brow_valid
                else "no_valid_fallback"
            )
        hold_active = brow_state == "osf_hold"
        hold_age_ms = (
            max(0.0, time.monotonic() - self._last_valid_osf_brows_at) * 1000.0
            if hold_active else None
        )
        recovery = float(
            brow_state == "osf_active"
            and self._previous_brow_state is not None
            and self._previous_brow_state != "osf_active"
        )
        result["osf_brow_state"] = brow_state
        result["osf_brow_hold_active"] = float(hold_active)
        result["osf_brow_hold_age_ms"] = (
            hold_age_ms if hold_age_ms is not None else 0.0
        )
        result["osf_brow_fallback_active"] = float(
            brow_state in ("mediapipe_fallback", "no_valid_fallback")
        )
        result["mp_brow_valid"] = float(mp_brow_valid)
        result["osf_brow_recovery"] = recovery
        self._previous_brow_state = brow_state
        result.setdefault("tongueOut", 0.0)
        now = time.monotonic()
        observations = self._observations(result, now)
        fusion_started = time.perf_counter()
        fused = self.fusion.update(now, observations)
        fusion_ms = (time.perf_counter() - fusion_started) * 1000.0
        for ch, value in fused.items():
            if ch in result:
                result[f"mp_{ch}"] = result[ch]
            result[ch] = value
        _couple_brows_to_blinks(result)
        if "gazeX" in fused:
            gaze_x = clamp(fused["gazeX"], -1.0, 1.0)
            result.update({
                "eyeLookOutLeft": max(gaze_x, 0.0),
                "eyeLookInLeft": max(-gaze_x, 0.0),
                "eyeLookInRight": max(gaze_x, 0.0),
                "eyeLookOutRight": max(-gaze_x, 0.0),
            })
        if "gazeY" in fused:
            gaze_y = clamp(fused["gazeY"], -1.0, 1.0)
            result.update({
                "eyeLookUpLeft": max(gaze_y, 0.0),
                "eyeLookUpRight": max(gaze_y, 0.0),
                "eyeLookDownLeft": max(-gaze_y, 0.0),
                "eyeLookDownRight": max(-gaze_y, 0.0),
            })
        status = self.fusion.status
        result["fusion_osf_latency_ms"] = status["latency"]["openseeface"] * 1000.0
        for ch, name in zip(HEAD_CHANNELS, ("yaw", "pitch", "roll")):
            result[f"fusion_sign_{name}"] = float(status["sign"]["openseeface"][ch])
            result[f"fusion_verified_{name}"] = float(status["verified"]["openseeface"][ch])
        result["fusion_sign_gaze"] = float(status["sign"]["eyetracker"]["gazeX"])
        result["fusion_verified_gaze"] = float(status["verified"]["eyetracker"]["gazeX"])
        result["fusion_sign_gaze_y"] = float(
            status["sign"]["eyetracker"].get("gazeY", 1)
        )
        result["fusion_verified_gaze_y"] = float(
            status["verified"]["eyetracker"].get("gazeY", False)
        )
        gaze_weights = status["weights"]
        result["fusion_osf_gaze_active_x"] = float(
            gaze_weights.get("gazeX", {}).get("eyetracker", 0.0) > 0.0
        )
        result["fusion_osf_gaze_active_y"] = float(
            gaze_weights.get("gazeY", {}).get("eyetracker", 0.0) > 0.0
        )
        self._update_flow_metrics(now, result, fusion_ms)
        return result
