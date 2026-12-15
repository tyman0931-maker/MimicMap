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

from .headzero import HeadZero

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
        self.error = None
        self._stop = threading.Event()
        self._receiver = threading.Thread(target=self._receive, daemon=True)
        cmd = [self.python, str(self.script), "--raw-rgb", "1", "-W", str(self.width),
               "-H", str(self.height), "-F", str(self.fps), "-c", "0", "-m", "1",
               "--faces", "1", "--model", str(int(model)), "--gaze-tracking", "1",
               "--silent", "1", "--ip", "127.0.0.1", "--port", str(self.port)]
        self.log_path = Path(__file__).resolve().parents[1] / "openseeface.log"
        self._log = open(self.log_path, "wb")
        self.process = subprocess.Popen(
            cmd, cwd=str(self.repo_dir), stdin=subprocess.PIPE,
            stdout=self._log, stderr=subprocess.STDOUT, bufsize=0,
        )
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
                    self.latest = parsed
                    self.last_packet_at = time.monotonic()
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
        # процесс уже остановлен, поэтому зависшая запись кадра прервётся
        if getattr(self, "_writer", None):
            self._writer.join(timeout=1)
        if getattr(self, "_log", None):
            self._log.close()
        if getattr(self, "_receiver", None) and self._receiver.is_alive():
            self._receiver.join(timeout=0.5)


class HybridDiagnosticSource:
    """MediaPipe остаётся главным источником; OpenSeeFace добавляет диагностические поля."""
    def __init__(self, camera=0, openseeface_dir=None, openseeface_python=None, model=3):
        if not openseeface_dir:
            raise ValueError("Для режима hybrid укажи папку OpenSeeFace (--openseeface-dir).")
        from .sources import MediaPipeSource
        self.primary = MediaPipeSource(camera)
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

    def reset_head_zero(self):
        self.primary.reset_head_zero()
        self.head_zero.reset()

    def reset_calibration(self):
        self.primary.reset_calibration()
        self.reset_head_zero()

    def read(self):
        values = self.primary.read()
        self.frame, self.landmarks = self.primary.frame, self.primary.landmarks
        self.calibration_progress = self.primary.calibration_progress
        if self.frame is None:
            return values
        self.bridge.submit(self.frame)
        packet = self.bridge.latest
        fresh = packet is not None and time.monotonic() - self.bridge.last_packet_at < 0.5
        self.debug = packet if fresh else {}
        if values is None:
            return None  # лица нет: не шлём в VTS нули
        result = dict(values)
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
        if self.bridge:
            self.bridge.close()
        self.primary.close()
