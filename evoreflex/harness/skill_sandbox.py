"""Evolvable skill library for the code-agent harness.

A harness may carry `skills_code`: Python source with functions `def skill_<name>(s, c):` that the System-2 agent can
call as {"op": "<name>", ...}. They are written / repaired by the proposer and kept only if the DEV gate accepts them.
The code runs in a restricted namespace: no imports, no dunder/underscore attributes, no while loops, capped range(),
no builtins beyond a small whitelist. `s` is a SkillAPI over the episode (motions consume the shared step budget),
`c` is the call dict from the agent (pixels, numbers).
"""
from __future__ import annotations

import ast
import math
import signal

import numpy as np

ALLOWED_NAMES = {"s", "c", "np", "math", "float", "int", "abs", "min", "max", "range", "len", "round", "str", "list",
                 "dict", "tuple", "bool", "isinstance", "sum", "zip", "enumerate", "sorted", "True", "False", "None"}
FORBIDDEN_NODES = (ast.Import, ast.ImportFrom, ast.While, ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await,
                   ast.Yield, ast.YieldFrom, ast.ClassDef, ast.Try, ast.With, ast.Delete)
NP_ALLOWED = {"array", "asarray", "clip", "linalg", "sqrt", "cos", "sin", "tan", "arctan2", "deg2rad", "rad2deg", "pi",
              "zeros", "ones", "mean", "abs", "sign", "maximum", "minimum", "dot", "cross", "round", "float64", "hypot"}
LINALG_ALLOWED = {"norm"}
MAX_RANGE = 50
CALL_TIMEOUT_S = 60


class SkillCodeError(ValueError):
    pass


def validate(code: str) -> list[str]:
    """Static checks; returns the skill names (functions named skill_<name>). Raises SkillCodeError."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise SkillCodeError(f"syntax error: {e}") from e
    names = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or not node.name.startswith("skill_"):
            raise SkillCodeError("top level may only contain `def skill_<name>(s, c):` functions")
        if (node.decorator_list or node.args.defaults or node.args.kw_defaults or node.args.kwonlyargs
                or node.args.posonlyargs or node.args.vararg or node.args.kwarg
                or node.returns is not None or any(a.annotation is not None for a in node.args.args)
                or [a.arg for a in node.args.args] != ["s", "c"]):
            raise SkillCodeError(f"{node.name}: signature must be (s, c)")
        names.append(node.name[len("skill_"):])
    local_names = set()
    for node in ast.walk(tree):
        if isinstance(node, FORBIDDEN_NODES):
            raise SkillCodeError(f"forbidden construct: {type(node).__name__}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise SkillCodeError(f"forbidden attribute: {node.attr}")
        if isinstance(node, ast.Attribute) and node.attr in ("format", "format_map"):
            raise SkillCodeError("str.format is not allowed (use f-strings)")
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "np" \
                and node.attr not in NP_ALLOWED:
            raise SkillCodeError(f"np.{node.attr} is not allowed")
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute) and node.value.attr == "linalg" \
                and node.attr not in LINALG_ALLOWED:
            raise SkillCodeError(f"np.linalg.{node.attr} is not allowed")
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            local_names.add(node.id)
        if isinstance(node, ast.arg):
            local_names.add(node.arg)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in ALLOWED_NAMES and node.id not in local_names:
                raise SkillCodeError(f"name not allowed: {node.id}")
    return names


def _capped_range(*a):
    r = range(*a)
    if len(r) > MAX_RANGE:
        raise SkillCodeError(f"range longer than {MAX_RANGE}")
    return r


SAFE_BUILTINS = {"float": float, "int": int, "abs": abs, "min": min, "max": max, "range": _capped_range, "len": len,
                 "round": round, "str": str, "list": list, "dict": dict, "tuple": tuple, "bool": bool,
                 "isinstance": isinstance, "sum": sum, "zip": zip, "enumerate": enumerate, "sorted": sorted}


def load_skills(code: str) -> dict:
    if not code or not code.strip():
        return {}
    names = validate(code)
    g = {"__builtins__": SAFE_BUILTINS, "np": np, "math": math}
    exec(compile(code, "<harness skills_code>", "exec"), g)  # noqa: S102  (validated, restricted namespace)
    return {n: g[f"skill_{n}"] for n in names}


class SkillAPI:
    """What evolved skills may do. Every motion goes through the episode session (shared step budget)."""

    def __init__(self, session):
        self._s = session

    @property
    def eef(self) -> np.ndarray:
        return self._s.eef.copy()

    @property
    def width(self) -> float:
        return self._s.width

    @property
    def P(self) -> dict:
        return dict(self._s.P)

    @property
    def steps_left(self) -> int:
        return self._s.task.max_steps - self._s.t

    def point(self, camera: str, u: float, v: float) -> np.ndarray:
        return self._s.point({"camera": camera, "u": u, "v": v})

    def move_to(self, xyz, max_steps: int = 60) -> float:
        return self._s.move_to(np.asarray(xyz, float), max_steps=int(min(max_steps, 120)))

    def move_rel(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0, max_steps: int = 80) -> float:
        d = np.clip([dx, dy, dz], -0.3, 0.3)
        return self._s.move_to(self._s.eef + d, max_steps=int(min(max_steps, 120)))

    def gripper(self, state: str, steps: int = 10) -> float:
        self._s.set_gripper(1.0 if state == "close" else -1.0, int(min(steps, 30)))
        return self._s.width

    def rotate(self, deg: float) -> None:
        self._s.rotate(float(np.clip(deg, -180, 180)))

    def vla(self, prompt: str, steps: int = 40) -> str:
        return self._s.run_call({"op": "vla_act", "prompt": str(prompt), "steps": int(steps)})

    def holding(self) -> bool:
        """Candidate contact only: open fingers are never holding; this is not visual proof."""
        return self.holding_status()["candidate_holding"]

    def holding_status(self) -> dict:
        """Command and width evidence; verify the intended object's lift in camera images."""
        return self._s.holding_status()


def run_skill(fn, session, call: dict) -> str:
    def _timeout(*_):
        raise SkillCodeError(f"skill exceeded {CALL_TIMEOUT_S}s")

    old = signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(CALL_TIMEOUT_S)
    try:
        out = fn(SkillAPI(session), dict(call))
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
    return str(out)[:2000] if out is not None else "done"
