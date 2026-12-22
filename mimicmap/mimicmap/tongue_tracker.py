"""Color-based tongue detection inside the webcam mouth region."""

import cv2
import numpy as np
import time


_OUTER_LIP = (
    61, 146, 91, 181, 84, 0, 314, 405, 321, 375, 291, 308, 324, 318,
    402, 317, 17, 87, 178, 88, 95, 78,
)
_INNER_LIP = (
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402,
    317, 14, 87, 178, 88, 95,
)


def tongue_color_score(frame, landmarks):
    """Score a tongue-colored region relative to the person's own lip color."""
    if frame is None or landmarks is None or len(landmarks) <= max(
        max(_OUTER_LIP), max(_INNER_LIP)
    ):
        return 0.0
    if frame.ndim != 3 or frame.shape[2] != 3:
        return 0.0

    height, width = frame.shape[:2]
    points = np.asarray(landmarks, dtype=np.float32)[:, :2]
    if not np.isfinite(points).all():
        return 0.0
    points *= np.asarray([width, height], dtype=np.float32)

    left, right = points[61], points[291]
    mouth_width = float(np.linalg.norm(right - left))
    if mouth_width < 12.0:
        return 0.0

    x_axis = (right - left) / mouth_width
    y_axis = np.asarray([-x_axis[1], x_axis[0]], dtype=np.float32)
    center = (left + right) * 0.5
    crop_width = max(24, int(round(mouth_width * 1.3)))
    crop_height = max(20, int(round(mouth_width * 0.8)))
    scale_x = crop_width / 1.3
    scale_y = crop_height / 0.8
    transform = np.asarray([
        [
            x_axis[0] * scale_x / mouth_width,
            x_axis[1] * scale_x / mouth_width,
            (0.65 - float(np.dot(center, x_axis)) / mouth_width) * scale_x,
        ],
        [
            y_axis[0] * scale_y / mouth_width,
            y_axis[1] * scale_y / mouth_width,
            (0.25 - float(np.dot(center, y_axis)) / mouth_width) * scale_y,
        ],
    ], dtype=np.float32)
    crop = cv2.warpAffine(
        frame,
        transform,
        (crop_width, crop_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )

    relative = points - center
    mouth_points = np.column_stack((
        (relative @ x_axis / mouth_width + 0.65) * scale_x,
        (relative @ y_axis / mouth_width + 0.25) * scale_y,
    ))
    outer_mask = np.zeros((crop_height, crop_width), dtype=np.uint8)
    inner_mask = np.zeros_like(outer_mask)
    cv2.fillPoly(outer_mask, [np.rint(mouth_points[list(_OUTER_LIP)]).astype(np.int32)], 1)
    cv2.fillPoly(inner_mask, [np.rint(mouth_points[list(_INNER_LIP)]).astype(np.int32)], 1)
    lip_mask = cv2.subtract(outer_mask, inner_mask)
    if cv2.countNonZero(lip_mask) < 5:
        return 0.0

    upper_y = float(mouth_points[13, 1])
    lower_y = float(mouth_points[14, 1])
    opening_ratio = abs(lower_y - upper_y) / max(scale_y, 1.0)
    if opening_ratio < 0.015:
        return 0.0

    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    lip_color = np.median(lab[lip_mask > 0], axis=0)
    lightness, red_green, yellow_blue = cv2.split(lab)
    color_distance = np.sqrt(
        (lightness - lip_color[0]) ** 2
        + (red_green - lip_color[1]) ** 2
        + (yellow_blue - lip_color[2]) ** 2
    )
    color_mask = (
        (red_green >= max(130.0, lip_color[1] - 8.0))
        & (lightness >= lip_color[0] - 20.0)
        & (lightness <= lip_color[0] + 55.0)
        & (color_distance >= 8.0)
    ).astype(np.uint8)

    extension_mask = np.zeros_like(inner_mask)
    lower_lip_y = int(round(mouth_points[17, 1]))
    extension_bottom = min(
        crop_height - 1,
        int(round(lower_lip_y + mouth_width * 0.25 * scale_y / mouth_width)),
    )
    extension_half_width = max(2, int(round(mouth_width * 0.22 * scale_x / mouth_width)))
    center_x = crop_width // 2
    if extension_bottom > lower_lip_y:
        cv2.rectangle(
            extension_mask,
            (max(0, center_x - extension_half_width), max(0, lower_lip_y + 1)),
            (min(crop_width - 1, center_x + extension_half_width), extension_bottom),
            1,
            thickness=-1,
        )

    def largest_component_area(mask):
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if count <= 1:
            return 0
        return int(stats[1:, cv2.CC_STAT_AREA].max())

    inside_area = cv2.countNonZero(inner_mask)
    extension_area = cv2.countNonZero(extension_mask)
    inside_ratio = (
        largest_component_area(cv2.bitwise_and(color_mask, inner_mask))
        / max(inside_area, 1)
    )
    extension_ratio = (
        largest_component_area(cv2.bitwise_and(color_mask, extension_mask))
        / max(extension_area, 1)
    )
    inside_score = min(max((inside_ratio - 0.08) / 0.25, 0.0), 1.0) * 0.55
    extension_score = min(max((extension_ratio - 0.01) / 0.12, 0.0), 1.0)
    open_factor = min(max((opening_ratio - 0.015) / 0.07, 0.0), 1.0)
    return float(max(inside_score, extension_score) * open_factor)


class MouthColorTongueTracker:
    def __init__(self, threshold=0.62, minimum_duration=1.0):
        self.score = 0.0
        self.active = False
        self.pending_since = None
        self.threshold = threshold
        self.minimum_duration = minimum_duration

    def reset(self):
        self.score = 0.0
        self.active = False
        self.pending_since = None

    def configure(self, threshold=None, minimum_duration=None):
        if threshold is not None:
            self.threshold = min(1.0, max(0.0, float(threshold)))
        if minimum_duration is not None:
            self.minimum_duration = max(0.0, float(minimum_duration))
        self.pending_since = None

    def update(self, frame, landmarks, jaw_open, now=None):
        raw_score = tongue_color_score(frame, landmarks)
        now = time.monotonic() if now is None else float(now)
        if jaw_open < 0.12:
            self.score = 0.0
            self.active = False
            self.pending_since = None
            return raw_score, self.score, self.active

        self.score = self.score * 0.55 + raw_score * 0.45
        if self.score < self.threshold:
            self.pending_since = None
            if self.active and self.score < self.threshold * 0.8:
                self.active = False
            return raw_score, self.score, self.active

        if self.pending_since is None:
            self.pending_since = now
        if now - self.pending_since > self.minimum_duration:
            self.active = True
        return raw_score, self.score, self.active
