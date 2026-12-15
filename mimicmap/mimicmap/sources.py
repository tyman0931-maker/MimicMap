"""Источники трекинга. Каждый возвращает dict {имя_blendshape: 0..1}."""
import asyncio
import json
import os
import threading
import urllib.request
from pathlib import Path

from .headzero import HeadZero
from .runtime_paths import resource_path, user_data_dir

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_PATH = resource_path("mimicmap/face_landmarker.task")
TONGUE_POSE_LIMIT = 15.0
BLENDSHAPE_NAMES = (
    "_neutral",
    "browDownLeft", "browDownRight", "browInnerUp",
    "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight",
    "mouthFrownLeft", "mouthFrownRight", "mouthFunnel",
    "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker",
    "mouthRight", "mouthRollLower", "mouthRollUpper",
    "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight",
    "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight",
)
ARKIT_OUTPUT_NAMES = BLENDSHAPE_NAMES[1:]
VOICE_PARAMETER_IDS = ("VoiceVolume", "VoiceFrequency")


def _head_position_features(matrix, neutral_quaternion):
    """Return head translation with camera-space vertical/depth axes corrected."""
    del neutral_quaternion
    return {
        "headX": float(matrix[0][3]),
        "headY": -float(matrix[1][3]),
        "headZ": -float(matrix[2][3]),
    }


def _voice_features(samples, sample_rate):
    import numpy as np

    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    if samples.size == 0:
        return 0.0, 0.0
    samples = samples - samples.mean()
    volume = float(np.sqrt(np.mean(samples * samples)))
    if volume < 0.005:
        return volume, 0.0

    correlation = np.correlate(samples, samples, mode="full")[samples.size - 1:]
    min_lag = max(1, int(sample_rate / 500))
    max_lag = min(len(correlation) - 1, int(sample_rate / 70))
    if max_lag < min_lag:
        return volume, 0.0
    lag = min_lag + int(np.argmax(correlation[min_lag:max_lag + 1]))
    pitch = float(sample_rate / lag)
    return volume, pitch


def _cheek_width_ratio(landmarks):
    cheek_width = abs(landmarks[123][0] - landmarks[352][0])
    eye_width = abs(landmarks[33][0] - landmarks[263][0])
    return cheek_width / max(eye_width, 1e-6)


def _landmark_cheek_score(landmarks, baseline):
    expansion = _cheek_width_ratio(landmarks) / baseline - 1.0
    return max(0.0, min(1.0, (expansion - 0.02) / 0.06))


def _mouth_open_ratio(landmarks):
    mouth_width = abs(landmarks[61][0] - landmarks[291][0])
    lip_gap = abs(landmarks[13][1] - landmarks[14][1])
    return lip_gap / max(mouth_width, 1e-6)


def _landmark_mouth_open_score(landmarks, baseline):
    score = (_mouth_open_ratio(landmarks) - baseline - 0.015) / 0.32
    return max(0.0, min(1.0, score))


def _tongue_pose_is_front_facing(values):
    return (
        abs(values.get("headYaw", 0.0)) < TONGUE_POSE_LIMIT
        and abs(values.get("headPitch", 0.0)) < TONGUE_POSE_LIMIT
    )


def _landmark_features(landmarks):
    import numpy as np

    points = np.asarray(landmarks, dtype=np.float32)
    points -= points[1]
    scale = np.linalg.norm(points[33] - points[263]) + 1e-6
    return (points / scale).flatten()


def _blendshape_vector(values):
    import numpy as np

    return np.asarray([values.get(k, 0.0) for k in BLENDSHAPE_NAMES], dtype=np.float32)


def _mouth_crop(frame, landmarks, size=32):
    import cv2

    mouth = [61, 291, 0, 17, 13, 14, 78, 308, 81, 178, 311, 402]
    height, width = frame.shape[:2]
    xs = [landmarks[i][0] * width for i in mouth]
    ys = [landmarks[i][1] * height for i in mouth]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 + (y1 - y0) * 0.3
    half = max(x1 - x0, y1 - y0) * 0.8
    xa, xb = int(max(0, cx - half)), int(min(width, cx + half))
    ya, yb = int(max(0, cy - half)), int(min(height, cy + half))
    crop = frame[ya:yb, xa:xb]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


class MediaPipeSource:
    """Веб-камера ПК -> 52 ARKit-совместимых blendshape'а + углы головы."""

    def __init__(self, camera=0):
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        model_path = MODEL_PATH
        if not model_path.is_file():
            model_path = user_data_dir() / "models" / "face_landmarker.task"
        if not model_path.is_file():
            print("Скачиваю модель MediaPipe...")
            model_path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(MODEL_URL, model_path)
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1)
        self._lm = vision.FaceLandmarker.create_from_options(opts)
        self._cv2, self._mp = cv2, mp
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        self._cap = cv2.VideoCapture(camera, backend)
        self._t = 0
        self.frame = None        # последний кадр (для окна предпросмотра)
        self.landmarks = None    # точки лица [(x, y), ...] в долях 0..1
        self._cheek_calibration = []
        self._cheek_baseline = None
        self._cheek_calibration_reported = False
        self.calibration_progress = 0
        self._mouth_calibration = []
        self._mouth_closed_baseline = None
        self.head_zero = HeadZero(("headYaw", "headPitch", "headRoll"))

    def reset_head_zero(self):
        self.head_zero.reset()

    def reset_calibration(self):
        self.reset_head_zero()
        self._cheek_calibration = []
        self._cheek_baseline = None
        self._cheek_calibration_reported = False
        self.calibration_progress = 0.0
        self._mouth_calibration = []
        self._mouth_closed_baseline = None

    def read(self):
        import numpy as np
        ok, frame = self._cap.read()
        if not ok:
            return None
        self.frame, self.landmarks = frame, None
        rgb = self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2RGB)
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        self._t += 33
        res = self._lm.detect_for_video(img, self._t)
        if not res.face_blendshapes:
            return None
        self.landmarks = [(p.x, p.y, p.z) for p in res.face_landmarks[0]]
        out = {c.category_name: c.score for c in res.face_blendshapes[0]}
        if res.facial_transformation_matrixes:
            m = np.array(res.facial_transformation_matrixes[0])
            # грубая оценка углов в градусах из матрицы поворота
            out["headYaw"] = float(np.degrees(np.arctan2(-m[2, 0], np.hypot(m[2, 1], m[2, 2]))))
            out["headPitch"] = float(np.degrees(np.arctan2(m[2, 1], m[2, 2])))
            out["headRoll"] = float(np.degrees(np.arctan2(m[1, 0], m[0, 0])))
            out.update(_head_position_features(m, (0.0, 0.0, 0.0, 1.0)))
        cheek_ratio = _cheek_width_ratio(self.landmarks)
        cheek_score = out.get("cheekPuff", 0.0)
        mouth_ratio = _mouth_open_ratio(self.landmarks)
        jaw_score = out.get("jawOpen", 0.0)
        out["blendshapeCheekPuff"] = cheek_score
        out["blendshapeJawOpen"] = jaw_score
        if self._mouth_closed_baseline is None:
            if (jaw_score < 0.05 and mouth_ratio < 0.08
                    and abs(out.get("headYaw", 0.0)) < 15):
                self._mouth_calibration.append(mouth_ratio)
                if len(self._mouth_calibration) >= 30:
                    self._mouth_closed_baseline = (
                        sum(self._mouth_calibration) / len(self._mouth_calibration)
                    )
        else:
            landmark_score = _landmark_mouth_open_score(
                self.landmarks, self._mouth_closed_baseline
            )
            out["geometryJawOpen"] = landmark_score
            out["jawOpen"] = landmark_score + 0.25 * jaw_score * (1.0 - landmark_score)

        if self._cheek_baseline is None:
            if not self._cheek_calibration_reported:
                print("Калибрую лицо: держи рот закрытым и щёки расслабленными около секунды.")
                self._cheek_calibration_reported = True
            if cheek_score < 0.05 and abs(out.get("headYaw", 0.0)) < 15:
                self._cheek_calibration.append(cheek_ratio)
                self.calibration_progress = len(self._cheek_calibration) / 30
                if len(self._cheek_calibration) >= 30:
                    self._cheek_baseline = sum(self._cheek_calibration) / len(self._cheek_calibration)
                    self.calibration_progress = 1.0
        else:
            geometry_score = _landmark_cheek_score(
                self.landmarks, self._cheek_baseline
            )
            out["geometryCheekPuff"] = geometry_score
            out["cheekPuff"] = max(cheek_score, geometry_score)
        return self.head_zero.apply(out)

    def close(self):
        self._cap.release()


class PcTrackerSource(MediaPipeSource):
    """MediaPipe tracking enhanced by the trained pc-tracker models."""

    def __init__(self, camera=0, model_path=None, jaw_threshold=0.08):
        super().__init__(camera)
        import joblib

        if model_path is None:
            model_path = resource_path("pc-tracker/models.joblib")
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Модель pc-tracker не найдена: {self.model_path}. "
                "Укажи --pc-tracker-model."
            )
        self.models = joblib.load(self.model_path)
        self.jaw_threshold = jaw_threshold
        self._cheek_value = 0.0
        self._tongue_value = 0.0

    def reset_calibration(self):
        super().reset_calibration()
        self._cheek_value = 0.0
        self._tongue_value = 0.0

    def close(self):
        self._cap.release()

    def read(self):
        values = super().read()
        if values is None or self.landmarks is None:
            return values

        import numpy as np

        cheek_model = self.models.get("cheek")
        if cheek_model is not None:
            features = _landmark_features(self.landmarks)
            features = np.concatenate([features, _blendshape_vector(values)])
            probability = float(cheek_model.predict_proba([features])[0][1])
            self._cheek_value = 0.6 * self._cheek_value + 0.4 * probability
            values["cheekPuff"] = self._cheek_value
            values["pcTrackerCheekPuff"] = self._cheek_value

        tongue_model = self.models.get("tongue")
        crop = _mouth_crop(self.frame, self.landmarks)
        if tongue_model is not None and crop is not None:
            features = np.concatenate([
                crop.astype(np.float32).flatten() / 255.0,
                _blendshape_vector(values),
            ])
            probability = float(tongue_model.predict_proba([features])[0][1])
            if not _tongue_pose_is_front_facing(values):
                self._tongue_value = 0.0
            else:
                if values.get("jawOpen", 0.0) < self.jaw_threshold:
                    probability = 0.0
                self._tongue_value = 0.6 * self._tongue_value + 0.4 * probability
            values["tongueOut"] = self._tongue_value
        return values


class UdpJsonSource:
    """Любое приложение/телефон шлёт JSON {"jawOpen": 0.3, ...} по UDP на этот порт.
    Формат других приложений (например, MeowFace) нужно сверить с их документацией."""

    def __init__(self, port=49983):
        import socket
        self._s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._s.bind(("0.0.0.0", port))
        self._s.settimeout(0.05)

    def read(self):
        try:
            data, _ = self._s.recvfrom(65535)
            return json.loads(data.decode("utf-8"))
        except Exception:
            return None


class VoiceTracker:
    """Microphone input providing RMS volume and estimated fundamental frequency."""

    def __init__(self, sample_rate=16000, blocksize=1024):
        self.sample_rate = sample_rate
        self.blocksize = blocksize
        self._lock = threading.Lock()
        self._samples = None
        self._stream = None

    def _callback(self, indata, frames, time_info, status):
        del frames, time_info
        if status:
            print(f"Ошибка микрофона: {status}")
        samples = indata[:, 0].copy()
        with self._lock:
            self._samples = samples

    def start(self):
        if self._stream is not None:
            return
        import sounddevice as sd

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            blocksize=self.blocksize,
            dtype="float32",
            callback=self._callback,
        )
        self._stream.start()

    def read(self):
        with self._lock:
            samples = self._samples
            if samples is not None:
                samples = samples.copy()
        if samples is None:
            return {"voiceVolume": 0.0, "voicePitchHz": 0.0}
        volume, pitch = _voice_features(samples, self.sample_rate)
        return {"voiceVolume": volume, "voicePitchHz": pitch}

    def close(self):
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
