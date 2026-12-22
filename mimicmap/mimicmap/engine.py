"""Движок маппинга: входные blendshape'ы -> формулы -> кривые -> выходные параметры."""
import ast
import json
import math
from dataclasses import dataclass, field
from types import CodeType
from typing import Optional


# ---------- безопасное вычисление формул ----------
def _clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def _lerp(a, b, t):
    return a + (b - a) * t


_FUNCS = {
    "min": min, "max": max, "abs": abs, "clamp": _clamp, "lerp": _lerp,
    "sqrt": lambda x: math.sqrt(max(0.0, x)), "sin": math.sin, "cos": math.cos,
    "pow": lambda a, b: math.pow(a, b) if a >= 0 else 0.0,
}
_ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name, ast.Load,
            ast.Call, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub, ast.UAdd, ast.Pow,
            ast.Compare, ast.Lt, ast.Gt, ast.LtE, ast.GtE, ast.IfExp)


def compile_expr(src: str) -> CodeType:
    tree = ast.parse(src, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise ValueError(f"В формуле нельзя использовать: {type(node).__name__}")
        if isinstance(node, ast.Call) and not (
                isinstance(node.func, ast.Name) and node.func.id in _FUNCS):
            raise ValueError("Можно вызывать только: " + ", ".join(_FUNCS))
    return compile(tree, "<expr>", "eval")


# ---------- кривая ----------
def apply_curve(points, x):
    """Кусочно-линейная кривая по точкам [[x, y], ...] в диапазоне 0..1."""
    if not points:
        return x
    pts = sorted(points)
    if x <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            t = 0.0 if x1 == x0 else (x - x0) / (x1 - x0)
            return y0 + (y1 - y0) * t
    return pts[-1][1]


# ---------- правило ----------
@dataclass
class Rule:
    id: str
    expr: str
    in_range: tuple = (0.0, 1.0)
    out_range: tuple = (0.0, 1.0)
    deadzone: float = 0.0
    neutral: float = 0.0
    curve: list = field(default_factory=list)
    smooth: float = 0.0          # 0 = без сглаживания, 0.9 = очень плавно
    invert: bool = False
    _code: CodeType = field(init=False, repr=False)
    _prev: Optional[float] = None

    def __post_init__(self):
        self._code = compile_expr(self.expr)

    def process(self, inputs: dict) -> float:
        raw = eval(self._code, {"__builtins__": {}}, _Scope(inputs))
        lo, hi = self.in_range
        x = _clamp((raw - lo) / (hi - lo) if hi != lo else 0.0)       # нормализация 0..1
        if self.deadzone > 0:                                          # мёртвая зона
            x = 0.0 if x < self.deadzone else (x - self.deadzone) / (1 - self.deadzone)
        x = _clamp(apply_curve(self.curve, x))                         # кривая
        if self.invert:
            x = 1.0 - x
        if self._prev is not None and self.smooth > 0:                 # сглаживание (EMA)
            x = self._prev * self.smooth + x * (1.0 - self.smooth)
        self._prev = x
        o_lo, o_hi = self.out_range
        return o_lo + (o_hi - o_lo) * x


class _Scope(dict):
    """Недостающие входы = 0, а функции доступны по имени."""
    def __init__(self, inputs):
        super().__init__()
        self._inputs = inputs

    def __missing__(self, key):
        if key in _FUNCS:
            return _FUNCS[key]
        return self._inputs.get(key, 0.0)

    def __getitem__(self, key):
        if key in _FUNCS:
            return _FUNCS[key]
        return self._inputs.get(key, 0.0)


def _add_profile_inputs(values):
    """Fill legacy profile signals from blendshapes, keeping explicit tracker values."""
    for side, short in (("Left", "L"), ("Right", "R")):
        for name in ("browDown", "browOuterUp", "eyeWide", "cheekSquint"):
            values.setdefault(name + short, values.get(name + side, 0.0))
        values.setdefault(
            "mouthCorner" + side,
            values.get("mouthSmile" + side, 0.0) - values.get("mouthFrown" + side, 0.0),
        )
    values.setdefault("jawSide", values.get("jawRight", 0.0) - values.get("jawLeft", 0.0))
    for output, first, second in (
        ("mouthUpperLipRaise", "mouthUpperUpLeft", "mouthUpperUpRight"),
        ("mouthLowerLipDrop", "mouthLowerDownLeft", "mouthLowerDownRight"),
        ("mouthPress", "mouthPressLeft", "mouthPressRight"),
        ("mouthRoll", "mouthRollUpper", "mouthRollLower"),
        ("mouthDimple", "mouthDimpleLeft", "mouthDimpleRight"),
        ("mouthStretch", "mouthStretchLeft", "mouthStretchRight"),
    ):
        values.setdefault(output, (values.get(first, 0.0) + values.get(second, 0.0)) / 2)


class Engine:
    def __init__(self, rules):
        self.rules = rules

    @classmethod
    def from_file(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        rules = []
        for r in data["rules"]:
            r = dict(r)
            r["in_range"] = tuple(r.get("in_range", (0, 1)))
            r["out_range"] = tuple(r.get("out_range", (0, 1)))
            rules.append(Rule(**r))
        return cls(rules)

    def run(self, inputs: dict, sensitivities=None, parameter_sensitivities=None) -> dict:
        sensitivities = sensitivities or {}
        parameter_sensitivities = parameter_sensitivities or {}

        def gain(name):
            value = max(0.0, min(100.0, float(sensitivities.get(name, 50.0))))
            return value / 50.0

        adjusted = dict(inputs)
        adjusted.setdefault("jawOpenRaw", inputs.get("blendshapeJawOpen", inputs.get("jawOpen", 0.0)))
        for key in ("eyeBlinkLeft", "eyeBlinkRight"):
            adjusted[key] = max(0.0, min(1.0, adjusted.get(key, 0.0) * gain("blink")))
        adjusted["jawOpen"] = max(
            0.0, min(1.0, adjusted.get("jawOpen", 0.0) * gain("mouth_open"))
        )
        for key in (
            "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
        ):
            adjusted[key] = max(0.0, min(1.0, adjusted.get(key, 0.0) * gain("smile")))
        for key in (
            "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
            "browDownLeft", "browDownRight",
        ):
            adjusted[key] = max(0.0, min(1.0, adjusted.get(key, 0.0) * gain("brows")))

        _add_profile_inputs(adjusted)
        values = {r.id: r.process(adjusted) for r in self.rules}
        eye_open_gain = gain("eye_open")
        exponent = 1.0 / max(eye_open_gain, 0.1)
        for key in ("EyeOpenLeft", "EyeOpenRight"):
            if key in values:
                values[key] = max(0.0, min(1.0, values[key])) ** exponent
        for rule in self.rules:
            level = max(
                0.0,
                min(100.0, float(parameter_sensitivities.get(rule.id, 50.0))),
            )
            parameter_gain = level / 50.0
            if parameter_gain != 1.0:
                lo, hi = rule.out_range
                adjusted = (
                    rule.neutral + (values[rule.id] - rule.neutral) * parameter_gain
                )
                values[rule.id] = max(lo, min(hi, adjusted))
        return values
