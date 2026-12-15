import struct
import time

import numpy as np

from mimicmap.headzero import HeadZero
from mimicmap.hybrid import OpenSeeFaceBridge, parse_openseeface_packet


def test_parse_openseeface_packet():
    packet = bytearray(1785)
    struct.pack_into('<d', packet, 0, 1234.5)
    struct.pack_into('<i', packet, 8, 7)
    struct.pack_into('<ff', packet, 12, 640.0, 360.0)
    struct.pack_into('<ff', packet, 20, 0.9, 0.8)
    struct.pack_into('<B', packet, 28, 1)
    struct.pack_into('<f', packet, 29, 0.12)
    struct.pack_into('<4f', packet, 33, 0.0, 0.0, 0.0, 1.0)
    struct.pack_into('<3f', packet, 49, 5.0, 10.0, -20.0)
    struct.pack_into('<3f', packet, 61, 1.0, 2.0, 3.0)
    struct.pack_into('<68f', packet, 73, *([0.75] * 68))
    struct.pack_into('<14f', packet, 1729, *([0.5] * 14))
    parsed = parse_openseeface_packet(bytes(packet))
    assert parsed is not None
    assert parsed['face_id'] == 7
    assert parsed['success'] is True
    assert abs(parsed['confidence'] - 0.75) < 1e-6
    assert (parsed['head_pitch'], parsed['head_yaw'], parsed['head_roll']) == (5.0, 10.0, -20.0)
    assert parsed['mouth_open'] == 0.5
    assert abs(parsed['eye_open_left'] - 0.8) < 1e-6


def test_reject_bad_packet_size():
    assert parse_openseeface_packet(b'bad') is None


def test_head_zero_handles_wraparound():
    zero = HeadZero(("a",), frames=2)
    zero.apply({"a": 179.0})
    assert abs(zero.apply({"a": -179.0})["a"] - 1.0) < 1e-6
    assert abs(zero.apply({"a": -170.0})["a"] - 10.0) < 1e-6


def test_slow_openseeface_does_not_block_camera(tmp_path):
    (tmp_path / "facetracker.py").write_text("import time; time.sleep(30)")
    bridge = OpenSeeFaceBridge(tmp_path)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    started = time.monotonic()
    for _ in range(20):
        bridge.submit(frame)
    assert time.monotonic() - started < 1.0
    bridge.close()
    assert not bridge._writer.is_alive()
