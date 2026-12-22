import cv2
import numpy as np

from mimicmap.tongue_tracker import MouthColorTongueTracker, tongue_color_score


def _mouth_landmarks():
    points = np.full((478, 3), 0.5, dtype=np.float32)
    outer_indices = (
        61, 146, 91, 181, 84, 0, 314, 405, 321, 375, 291, 308, 324, 318,
        402, 317, 17, 87, 178, 88, 95, 78,
    )
    outer_points = (
        (75, 108), (78, 102), (84, 98), (91, 95), (99, 93), (110, 92),
        (121, 93), (129, 95), (136, 98), (142, 102), (145, 108),
        (142, 113), (136, 117), (129, 120), (121, 122), (110, 123),
        (99, 122), (91, 120), (84, 117), (78, 113), (75, 108), (75, 108),
    )
    inner_indices = (
        78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402,
        317, 14, 87, 178, 88, 95,
    )
    inner_points = (
        (85, 108), (90, 104), (95, 102), (100, 101), (105, 100), (110, 100),
        (115, 100), (120, 101), (125, 102), (130, 104), (135, 108),
        (130, 111), (125, 113), (120, 115), (115, 116), (110, 116),
        (105, 116), (100, 115), (95, 113), (90, 111),
    )
    for indices, coordinates in (
        (outer_indices, outer_points),
        (inner_indices, inner_points),
    ):
        for index, (x, y) in zip(indices, coordinates):
            points[index, :2] = (x / 220.0, y / 220.0)
    return [tuple(point) for point in points]


def _mouth_frame(with_tongue):
    frame = np.zeros((220, 220, 3), dtype=np.uint8)
    frame[:] = (100, 145, 185)
    cv2.ellipse(frame, (110, 108), (35, 15), 0, 0, 360, (55, 65, 130), -1)
    cv2.ellipse(frame, (110, 108), (25, 7), 0, 0, 360, (20, 20, 30), -1)
    if with_tongue:
        cv2.ellipse(frame, (110, 130), (13, 11), 0, 0, 360, (95, 115, 185), -1)
    return frame


def test_color_score_uses_tongue_color_in_mouth_and_lower_lip_region():
    landmarks = _mouth_landmarks()

    without_tongue = tongue_color_score(_mouth_frame(False), landmarks)
    with_tongue = tongue_color_score(_mouth_frame(True), landmarks)

    assert without_tongue == 0.0
    assert with_tongue >= 0.6


def test_tracker_gates_and_resets_signal_when_jaw_is_closed():
    tracker = MouthColorTongueTracker()
    frame = _mouth_frame(True)
    landmarks = _mouth_landmarks()

    raw_score, score, active = tracker.update(
        frame, landmarks, jaw_open=0.5, now=10.0
    )
    assert raw_score >= 0.6
    assert score > 0.0
    assert not active

    _, score, active = tracker.update(
        frame, landmarks, jaw_open=0.5, now=11.1
    )
    assert score >= 0.62
    assert not active

    _, score, active = tracker.update(
        frame, landmarks, jaw_open=0.5, now=12.2
    )
    assert score >= 0.62
    assert active

    raw_score, score, active = tracker.update(
        frame, landmarks, jaw_open=0.0, now=13.0
    )
    assert raw_score >= 0.6
    assert score == 0.0
    assert not active


def test_tracker_rejects_signal_that_lasts_one_second_or_less():
    tracker = MouthColorTongueTracker(threshold=0.62, minimum_duration=1.0)
    frame = _mouth_frame(True)
    landmarks = _mouth_landmarks()

    tracker.update(frame, landmarks, jaw_open=0.5, now=10.0)
    _, _, active = tracker.update(frame, landmarks, jaw_open=0.5, now=11.0)

    assert not active


def test_color_score_rejects_missing_or_incomplete_landmarks():
    assert tongue_color_score(_mouth_frame(True), []) == 0.0
    assert tongue_color_score(_mouth_frame(True), _mouth_landmarks()[:100]) == 0.0
