"""Диагностический мост MediaPipe + OpenSeeFace (один захват камеры).

OpenSeeFace запускается отдельным процессом и получает RGB-кадры через stdin,
а результаты возвращает бинарными UDP-пакетами. До этапа калибровки/сопоставления
его значения НЕ подменяют входы MediaPipe.
"""
from __future__ import annotations

import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2

from .eyetracker import blendshape_gaze, iris_gaze
from .fusion import BLEND_CHANNELS, HEAD_CHANNELS, FusionEngine, Obs, clamp
from .headzero import HeadZero
from .runtime_paths import user_data_dir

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
        # 68 2D landmark points and 70 fitted 3D points follow; feature tail starts at 1729.
        features = struct.unpack_from("<14f", packet, 1729)
    except struct.error:
        return None
    result = {
        "timestamp": timestamp, "face_id": face_id,
        "width": width, "height": height, "success": bool(success),
        "confidence": sum(confidences) / len(confidences),
        "pnp_error": pnp_error,
        "eye_open_right": eye_right, "eye_open_left": eye_left,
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
        self.repo_dir = Path(repo_dir).expanduser().resolve()
        self.script = self.repo_dir / "facetracker.py"
        if not self.script.is_file():
            raise FileNotFoundError(f"Не найден OpenSeeFace facetracker.py: {self.script}")
        self.python = python_executable or sys.executable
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
        cmd = [self.python, str(self.script), "--raw-rgb", "1", "-W", str(self.width),
               "-H", str(self.height), "-F", str(self.fps), "-c", "0", "-m", "1",
               "--faces", "1", "--model", str(int(model)), "--gaze-tracking", "1",
               "--silent", "1", "--ip", "127.0.0.1", "--port", str(self.port)]
        self.log_path = user_data_dir() / "logs" / "openseeface.log"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if getattr(sys, "frozen", False) and not python_executable:
            raise RuntimeError(
                "В EXE для Hybrid укажи обычный python.exe с установленными "
                "зависимостями OpenSeeFace."
            )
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
            raise RuntimeError("OpenSeeFace не запустился. Проверь Python, onnxruntime, папку models и зависимости из README. "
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
    """PcTracker/MediaPipe остаётся главным источником; OpenSeeFace получает те же кадры."""
    def __init__(self, camera=0, openseeface_dir=None, openseeface_python=None, model=3,
                 pc_tracker_model=None):
        if not openseeface_dir:
            raise ValueError("Для режима hybrid укажи папку OpenSeeFace (--openseeface-dir).")
        from .sources import PcTrackerSource
        self.primary = PcTrackerSource(camera, model_path=pc_tracker_model)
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


class HybridFusionSource(HybridDiagnosticSource):
    """MediaPipe + OpenSeeFace через Fusion Engine.

    Голова, веки и рот в результате - слитые значения. Исходные значения MediaPipe
    остаются рядом под именами mp_<канал>, чтобы можно было сравнить.
    """

    def __init__(self, camera=0, openseeface_dir=None, openseeface_python=None, model=3,
                 swap_eyes=False, config=None, pc_tracker_model=None):
        super().__init__(
            camera, openseeface_dir, openseeface_python, model,
            pc_tracker_model=pc_tracker_model,
        )
        self.swap_eyes = swap_eyes  # True, если левый/правый глаз OpenSeeFace перепутаны с MediaPipe
        self.fusion = FusionEngine(config)

    def reset_head_zero(self):
        super().reset_head_zero()
        self.fusion.reset_tracking()

    def reset_calibration(self):
        super().reset_calibration()
        self.fusion.reset_tracking()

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

        pc_tracker = {}
        if "pcTrackerCheekPuff" in result:
            pc_tracker["cheekPuff"] = Obs(result["pcTrackerCheekPuff"], 1.0, now)

        eyetracker = {}
        iris = iris_gaze(self.landmarks)
        if iris is not None:
            gaze_x, gaze_y, quality = iris
            eyetracker["gazeX"] = Obs(gaze_x, quality, now)
            eyetracker["gazeY"] = Obs(gaze_y, quality, now)

        openseeface = {}
        packet = self.debug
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
            "pc_tracker": pc_tracker,
            "openseeface": openseeface,
            "eyetracker": eyetracker,
        }

    def read(self):
        result = super().read()
        if result is None or self.frame is None:
            return result
        result.setdefault("tongueOut", 0.0)
        now = time.monotonic()
        fused = self.fusion.update(now, self._observations(result, now))
        for ch, value in fused.items():
            if ch in result:
                result[f"mp_{ch}"] = result[ch]
            result[ch] = value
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
        return result
