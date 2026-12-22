"""Источники трекинга. Каждый возвращает dict {имя_blendshape: 0..1}."""
import asyncio
import json
import os
import urllib.request

from .headzero import HeadZero

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_PATH = "face_landmarker.task"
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
    score = (_mouth_open_ratio(landmarks) - baseline - 0.015) / 0.12
    return max(0.0, min(1.0, score))


class MediaPipeSource:
    """Веб-камера ПК -> 52 ARKit-совместимых blendshape'а + углы головы."""

    def __init__(self, camera=0):
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        if not os.path.exists(MODEL_PATH):
            print("Скачиваю модель MediaPipe...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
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
        cheek_ratio = _cheek_width_ratio(self.landmarks)
        cheek_score = out.get("cheekPuff", 0.0)
        mouth_ratio = _mouth_open_ratio(self.landmarks)
        jaw_score = out.get("jawOpen", 0.0)
        if self._mouth_closed_baseline is None:
            if (jaw_score < 0.05 and mouth_ratio < 0.08
                    and abs(out.get("headYaw", 0.0)) < 15):
                self._mouth_calibration.append(mouth_ratio)
                if len(self._mouth_calibration) >= 30:
                    self._mouth_closed_baseline = (
                        sum(self._mouth_calibration) / len(self._mouth_calibration)
                    )
        else:
            out["jawOpen"] = max(
                jaw_score,
                _landmark_mouth_open_score(self.landmarks, self._mouth_closed_baseline),
            )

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
            out["cheekPuff"] = max(cheek_score, _landmark_cheek_score(self.landmarks, self._cheek_baseline))
        return self.head_zero.apply(out)

    def close(self):
        self._cap.release()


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
