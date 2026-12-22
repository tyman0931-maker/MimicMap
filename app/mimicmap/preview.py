"""Окно предпросмотра: что видит камера + точки лица + значения выходных параметров."""
import threading
import cv2


def draw_overlay(frame, landmarks, outputs, face_found, inputs=None):
    frame = cv2.flip(frame, 1)                       # зеркало, как в обычной камере
    h, w = frame.shape[:2]
    if landmarks:
        for p in landmarks[::3]:                     # каждую 3-ю точку, чтобы не рябило
            cv2.circle(frame, (int((1 - p[0]) * w), int(p[1] * h)), 1, (0, 255, 0), -1)
    if not face_found:
        cv2.putText(frame, "Face not found", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    inputs = inputs or {}
    mouth_open = (outputs or {}).get("MouthOpen", 0.0)
    jaw_open = inputs.get("jawOpen", 0.0)
    cv2.putText(frame, f"jawOpen {jaw_open:.2f} -> MouthOpen {mouth_open:.2f}", (10, 54),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cheek = inputs.get("cheekPuff")
    tongue = inputs.get("tongueOut")
    cheek_text = "--" if cheek is None else f"{cheek:.2f}"
    tongue_text = "--" if tongue is None else f"{tongue:.2f}"
    y = h - 10                                       # полоски выходов снизу вверх
    for name, val in list((outputs or {}).items())[::-1][:8]:
        cv2.rectangle(frame, (10, y - 10), (110, y), (60, 60, 60), -1)
        v = max(0.0, min(1.0, val if abs(val) <= 1 else val / 30))   # грубая шкала для углов
        cv2.rectangle(frame, (10, y - 10), (10 + int(100 * v), y), (0, 200, 255), -1)
        cv2.putText(frame, f"{name} {val:.2f}", (118, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        y -= 16
    cv2.putText(frame, f"IN cheekPuff {cheek_text} tongueOut {tongue_text}", (10, y - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    if "osf_mouth_open" in inputs:
        cv2.putText(frame,
                    f"COMPARE mouth MP {inputs.get('jawOpen', 0.0):.2f} | OSF {inputs['osf_mouth_open']:.2f}",
                    (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1)
        cv2.putText(frame,
                    f"OSF eyes L/R {inputs.get('osf_eye_open_left', 0.0):.2f}/{inputs.get('osf_eye_open_right', 0.0):.2f} "
                    f"conf {inputs.get('hybrid_openseeface_confidence', 0.0):.2f}",
                    (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1)
        if "fusion_osf_latency_ms" in inputs:
            axes = []
            for letter, name in (("Y", "yaw"), ("P", "pitch"), ("R", "roll"), ("G", "gaze")):
                sign = "+" if inputs.get(f"fusion_sign_{name}", 1.0) > 0 else "-"
                mark = "" if inputs.get(f"fusion_verified_{name}") else "?"   # ? - знак ещё не подтверждён
                axes.append(f"{letter}{sign}{mark}")
            cv2.putText(frame,
                        f"FUSION lag {inputs['fusion_osf_latency_ms']:.0f}ms axes {' '.join(axes)}",
                        (10, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 160), 1)
    elif inputs.get("hybrid_openseeface_error"):
        message = inputs["hybrid_openseeface_error"][:90]
        cv2.putText(frame, f"OpenSeeFace error: {message}", (10, 78),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1)
    elif "hybrid_openseeface_online" in inputs:
        cv2.putText(frame, "OpenSeeFace: waiting for tracker data", (10, 78),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 180, 255), 1)
    return frame


class TrackerThread(threading.Thread):
    """Читает камеру и показывает окно в ОДНОМ потоке (так требует OpenCV)."""

    def __init__(self, source, preview=True):
        super().__init__(daemon=True)
        self.source, self.preview = source, preview
        self.latest = None        # последние входы (dict) или None
        self.outputs = {}         # сюда main кладёт выходы движка для отрисовки
        self.debug_inputs = {}
        self.stop = False

    def run(self):
        try:
            while not self.stop:
                self.latest = self.source.read()
                frame = getattr(self.source, "frame", None)
                if self.preview and frame is not None:
                    img = draw_overlay(frame, getattr(self.source, "landmarks", None),
                                       self.outputs, self.latest is not None, self.debug_inputs)
                    cv2.imshow("MimicMap (q - выход)", img)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        self.stop = True
                    elif key == ord("c"):
                        reset = getattr(self.source, "reset_head_zero", None)
                        if callable(reset):
                            reset()
        finally:
            close = getattr(self.source, "close", None)
            if callable(close):
                close()
            if self.preview:
                cv2.destroyAllWindows()
