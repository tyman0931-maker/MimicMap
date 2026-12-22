from pathlib import Path

from mimicmap.engine import Engine, compile_expr
from mimicmap.sources import (
    ARKIT_OUTPUT_NAMES,
    VoiceTracker,
    _head_position_features,
    _landmark_mouth_open_score,
    _voice_features,
)

PROFILE = Path(__file__).resolve().parent / "profile.json"
REI_PROFILE = Path(__file__).resolve().parent / "profile_rei.json"

e = Engine.from_file(PROFILE)
out = e.run({"jawOpen": 0.5, "mouthSmileLeft": 0.6, "mouthSmileRight": 0.6,
             "jawOpenRaw": 0.5, "eyeBlinkLeft": 1.0, "eyeBlinkRight": 0.0, "headYaw": 20,
             "headPitch": 20, "cheekPuff": 0.5, "tongueOut": 0.5,
             "eyeLookOutLeft": 0.7, "eyeLookInLeft": 0.1,
             "eyeLookUpLeft": 0.6, "eyeLookDownLeft": 0.1,
             "eyeLookInRight": 0.8, "eyeLookOutRight": 0.2,
             "eyeLookUpRight": 0.7, "eyeLookDownRight": 0.2,
             "eyeSquintLeft": 0.3, "eyeSquintRight": 0.4,
             "mouthFunnel": 0.2, "mouthPucker": 0.3,
             "mouthLowerDownLeft": 0.5, "mouthLowerDownRight": 0.5,
             "mouthPressLeft": 0.1, "mouthPressRight": 0.1,
             "mouthShrugUpper": 0.4, "mouthShrugLower": 0.2,
             "mouthRight": 0.4, "mouthLeft": 0.1,
             "browInnerUp": 0.4, "browOuterUpLeft": 0.6,
             "browOuterUpRight": 0.5, "browDownLeft": 0.1,
             "browDownRight": 0.2})
for k, v in out.items():
    print(f"{k:14s} {v:.3f}")
assert abs(out["FaceAngleX"] + 15) < 1e-6
assert abs(out["FaceAngleY"] + 15) < 1e-6
assert out["EyeOpenLeft"] < 0.01 and out["EyeOpenRight"] > 0.99
assert abs(out["EyeLeftX"] - 0.6) < 1e-6 and abs(out["EyeRightX"] - 0.6) < 1e-6
assert abs(out["EyeLeftY"] - 0.5) < 1e-6 and abs(out["EyeRightY"] - 0.5) < 1e-6
assert abs(out["EyeSquintL"] - 0.3) < 1e-6 and abs(out["EyeSquintR"] - 0.4) < 1e-6
assert out["MouthFunnel"] > 0 and out["MouthPucker"] > 0
assert abs(out["MouthX"] - 0.3) < 1e-6
assert abs(out["MouthShrug"] - (0.3 - 0.05) / 0.95) < 1e-6
assert out["MM_CheekPuff"] > 0.0
# Each engine carries smoothing state, so these independent inputs need fresh instances.
subtle_cheek = Engine.from_file(PROFILE).run({"cheekPuff": 0.12})["MM_CheekPuff"]
rest_cheek = Engine.from_file(PROFILE).run({"cheekPuff": 0.07})["MM_CheekPuff"]
assert subtle_cheek > 0.1
assert rest_cheek == 0.0
assert out["MM_TongueOut"] > 0.0
closed = [(0.5, 0.5, 0.0) for _ in range(478)]
closed[61] = (0.4, 0.5, 0.0)
closed[291] = (0.6, 0.5, 0.0)
closed[13] = (0.5, 0.5, 0.0)
closed[14] = (0.5, 0.51, 0.0)
opened = list(closed)
opened[14] = (0.5, 0.55, 0.0)
assert _landmark_mouth_open_score(closed, 0.05) == 0.0
assert 0.0 < _landmark_mouth_open_score(opened, 0.05) < 1.0

matrix = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]
neutral = _head_position_features(matrix, (0.0, 0.0, 0.0, 1.0))
assert abs(neutral["headX"]) < 1e-6
assert abs(neutral["headY"]) < 1e-6
assert abs(neutral["headZ"]) < 1e-6
moved_matrix = [row[:] for row in matrix]
moved_matrix[0][3] = 0.1
moved_matrix[1][3] = 0.1
moved_matrix[2][3] = -0.2
moved = _head_position_features(moved_matrix, (0.0, 0.0, 0.0, 1.0))
assert moved["headX"] > 0 and moved["headY"] < 0 and moved["headZ"] > 0

required_outputs = set(ARKIT_OUTPUT_NAMES) | {
    "FaceAngleX", "FaceAngleY", "FaceAngleZ",
    "FacePositionX", "FacePositionY", "FacePositionZ",
    "BodyAngleX", "BodyAngleY", "BodyAngleZ",
    "BodyPositionX", "BodyPositionY", "BodyPositionZ",
    "VoiceVolume", "VoiceFrequency",
}
rei_engine = Engine.from_file(REI_PROFILE)
rei_ids = {rule.id for rule in rei_engine.rules}
assert required_outputs <= rei_ids, f"Missing profile outputs: {required_outputs - rei_ids}"
blendshape_values = {name: 0.4 for name in ARKIT_OUTPUT_NAMES}
blendshape_values["jawOpenRaw"] = 0.4
blendshape_outputs = Engine.from_file(REI_PROFILE).run(blendshape_values)
for name in ARKIT_OUTPUT_NAMES:
    assert abs(blendshape_outputs[name] - 0.4) < 1e-6
assert "CheekPuff" in rei_ids and "TongueOut" in rei_ids

body_outputs = Engine.from_file(REI_PROFILE).run({
    "headYaw": 20, "headPitch": -10, "headRoll": 4,
    "headX": 0.8, "headY": -0.4, "headZ": 0.2,
})
assert abs(body_outputs["BodyAngleX"] - 5.0) < 1e-6
assert abs(body_outputs["BodyAngleY"] - 2.5) < 1e-6
assert abs(body_outputs["BodyPositionX"] - 0.2) < 1e-6
assert abs(body_outputs["BodyPositionY"] + 0.1) < 1e-6

import numpy as np

samples = 0.1 * np.sin(2 * np.pi * 200 * np.arange(1024) / 16000)
volume, pitch = _voice_features(samples, 16000)
assert 0.06 < volume < 0.08
assert abs(pitch - 200) < 5
silent_voice = VoiceTracker().read()
assert silent_voice == {"voiceVolume": 0.0, "voicePitchHz": 0.0}
silent_outputs = Engine.from_file(REI_PROFILE).run(silent_voice)
assert silent_outputs["VoiceVolume"] == 0.0
assert silent_outputs["VoiceFrequency"] == 0.0
active_voice = Engine.from_file(REI_PROFILE).run({
    "voiceVolume": 0.1, "voicePitchHz": 235,
})
assert active_voice["VoiceVolume"] > 0.45
assert abs(active_voice["VoiceFrequency"] - 0.5) < 1e-6

# New profile outputs are present and use their dedicated input channels.
profile = Engine.from_file(PROFILE)
expanded = profile.run({
    "headX": 0.2, "headY": -0.3, "headZ": 0.1,
    "jawSide": 0.4, "jawForward": 0.5,
    "mouthCornerLeft": 0.3, "mouthCornerRight": -0.2,
    "mouthUpperLipRaise": 0.6, "mouthLowerLipDrop": 0.7,
    "mouthPress": 0.2, "mouthRoll": 0.3, "mouthDimple": 0.4,
    "mouthStretch": 0.5, "eyeWideL": 0.6, "eyeWideR": 0.7,
    "cheekSquintL": 0.2, "cheekSquintR": 0.3,
    "browDownL": 0.4, "browDownR": 0.5,
    "browOuterUpL": 0.6, "browOuterUpR": 0.7,
})
for key in (
    "FacePositionX", "FacePositionY", "FacePositionZ", "JawSide", "JawForward",
    "MouthCornerLeft", "MouthCornerRight", "MouthUpperLipRaise", "MouthLowerLipDrop",
    "MouthPress", "MouthRoll", "MouthDimple", "MouthStretch", "EyeWideLeft",
    "EyeWideRight", "CheekSquintLeft", "CheekSquintRight", "BrowDownLeft",
    "BrowDownRight", "BrowOuterUpLeft", "BrowOuterUpRight",
):
    assert key in expanded, f"Missing output: {key}"

sensitivity_inputs = {
    "jawOpen": 0.25,
    "eyeBlinkLeft": 0.3,
    "eyeBlinkRight": 0.0,
    "mouthSmileLeft": 0.2,
    "mouthSmileRight": 0.2,
    "browInnerUp": 0.2,
    "browOuterUpLeft": 0.2,
    "browOuterUpRight": 0.2,
}
default_out = Engine.from_file(PROFILE).run(sensitivity_inputs)
high_mouth_out = Engine.from_file(PROFILE).run(
    sensitivity_inputs, {"mouth_open": 100}
)
high_blink_out = Engine.from_file(PROFILE).run(
    sensitivity_inputs, {"blink": 100}
)
high_eye_open_out = Engine.from_file(PROFILE).run(
    sensitivity_inputs, {"eye_open": 100}
)
high_smile_out = Engine.from_file(PROFILE).run(
    sensitivity_inputs, {"smile": 100}
)
high_brows_out = Engine.from_file(PROFILE).run(
    sensitivity_inputs, {"brows": 100}
)
assert high_mouth_out["MouthOpen"] > default_out["MouthOpen"]
assert high_blink_out["EyeOpenLeft"] < default_out["EyeOpenLeft"]
assert high_eye_open_out["EyeOpenLeft"] > default_out["EyeOpenLeft"]
assert high_smile_out["MouthSmile"] > default_out["MouthSmile"]
assert high_brows_out["MM_BrowUp"] > default_out["MM_BrowUp"]
partial_mouth_open = Engine.from_file(PROFILE).run({"jawOpen": 0.75})
full_mouth_open = Engine.from_file(PROFILE).run({"jawOpen": 1.0})
assert partial_mouth_open["MouthOpen"] < 0.8
assert full_mouth_open["MouthOpen"] == 1.0
mouth_sensitivity_input = {
    "jawOpen": 0.5,
    "mouthSmileLeft": 0.5,
    "mouthSmileRight": 0.5,
}
default_parameters = Engine.from_file(PROFILE).run(mouth_sensitivity_input)
adjusted_parameters = Engine.from_file(PROFILE).run(
    mouth_sensitivity_input, parameter_sensitivities={"MouthOpen": 100}
)
assert adjusted_parameters["MouthOpen"] > default_parameters["MouthOpen"]
assert adjusted_parameters["MouthSmile"] == default_parameters["MouthSmile"]
closed_eye = Engine.from_file(PROFILE).run(
    {"eyeBlinkLeft": 0.5}, parameter_sensitivities={"EyeOpenLeft": 100}
)
default_eye = Engine.from_file(PROFILE).run({"eyeBlinkLeft": 0.5})
assert closed_eye["EyeOpenLeft"] < default_eye["EyeOpenLeft"]
neutral_engine = Engine.from_file(PROFILE)
neutral_outputs = neutral_engine.run(
    {},
    parameter_sensitivities={rule.id: 0 for rule in neutral_engine.rules},
)
for rule in neutral_engine.rules:
    assert neutral_outputs[rule.id] == rule.neutral
try:
    compile_expr("__import__('os').system('x')")
    raise SystemExit("ОШИБКА: небезопасная формула прошла")
except ValueError as ex:
    print("Защита формул работает:", ex)
print("OK")
