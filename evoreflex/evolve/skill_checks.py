"""Execute proposed skills against a bounded mock of the real public SkillAPI.

Passing these checks establishes API/contract behavior, never physical task success.
No simulator, policy server, network, or grader is used.
"""
from __future__ import annotations

import ast
import math
import multiprocessing
import os
import pathlib
import queue
import sys
import traceback
from types import SimpleNamespace

import numpy as np

from evoreflex.harness.skill_sandbox import SkillAPI, load_skills

SCENARIOS = ("nominal", "open", "empty", "blocked", "budget")
SCOPE = "mock_api_contract_only; not physical success or a substitute for DEV simulation"
SELFTEST_CONTRACT = {
    "format": [{"skill": "name_without_skill_prefix", "scenario": "nominal", "call": {"u": 256, "v": 256},
                "expect": {"operations": ["gripper", "move_to"], "max_steps": 160, "return_contains": "candidate"}}],
    "scenarios": list(SCENARIOS),
    "expect_keys": ["operations", "max_steps", "return_contains", "holding", "gripper_command", "min_calls"],
    "requirements": "Every added/changed skill needs an executable nominal case with a behavioral expectation. "
                    "The same call is also executed under open, empty, blocked, and zero-budget conditions. "
                    "Mock motion/contact cannot verify grasp, drawer, placement or task success.",
    "scope": SCOPE,
}


class ContractError(ValueError):
    pass


class MockSession:
    """Only the state and commands used by SkillAPI; no environment internals."""

    def __init__(self, scenario: str, params: dict | None = None):
        self.scenario = scenario
        self.task = SimpleNamespace(max_steps=0 if scenario == "budget" else 180)
        self.t = 0
        self.grip = 1.0 if scenario in ("empty", "blocked") else -1.0
        self.width = 0.0 if scenario == "empty" else (0.04 if self.grip > 0 else 0.08)
        self.eef = np.array([0.0, 0.0, 0.5])
        self.P = dict(params or {})
        self.trace: list[dict] = []

    def _step(self, operation: str, steps: int, **details) -> int:
        if not isinstance(steps, (int, np.integer)) or steps < 0:
            raise ContractError(f"{operation}: steps must be a nonnegative integer, got {steps!r}")
        if len(self.trace) >= 120:
            raise ContractError("skill exceeded 120 API calls")
        used = min(int(steps), max(0, self.task.max_steps - self.t))
        self.t += used
        self.trace.append({"op": operation, "used_steps": used, **details})
        return used

    def point(self, call: dict):
        if call.get("camera") not in ("agentview", "wrist"):
            raise ContractError("point camera must be agentview or wrist")
        uv = np.asarray([call.get("u"), call.get("v")], dtype=float)
        if not np.isfinite(uv).all() or np.any(uv < 0) or np.any(uv > 511):
            raise ContractError(f"point pixels outside [0,511]: {uv.tolist()}")
        self._step("point", 0)
        return np.array([(uv[1] - 256) / 1000, (uv[0] - 256) / 1000, 0.4])

    def move_to(self, xyz, max_steps=60):
        xyz = np.asarray(xyz, dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ContractError(f"move_to requires three finite coordinates; got {xyz!r}")
        used = self._step("move_to", max_steps, target=xyz.tolist())
        if used and self.scenario != "blocked":
            self.eef = xyz.copy()
        return float(np.linalg.norm(xyz - self.eef))

    def set_gripper(self, state, steps):
        used = self._step("gripper", steps, command="close" if state > 0 else "open")
        if used:
            self.grip = state
            self.width = 0.08 if state < 0 else (0.0 if self.scenario == "empty" else 0.04)

    def rotate(self, deg):
        if not math.isfinite(deg):
            raise ContractError("rotate requires a finite angle")
        self._step("rotate", 8, degrees=deg)

    def run_call(self, call):
        if call.get("op") != "vla_act":
            raise ContractError("mock policy endpoint only accepts vla_act")
        self._step("vla", call["steps"])
        return "mock policy executed; physical outcome unknown"

    def holding_status(self):
        return {"command": "close" if self.grip > 0 else "open", "width_m": float(self.width),
                "candidate_holding": bool(self.grip > 0 and self.width > 0.01), "visually_verified": False}


class MockSkillAPI(SkillAPI):
    """Use the production public wrapper, adding strict input contract diagnostics."""

    def gripper(self, state, steps=10):
        if state not in ("open", "close"):
            raise ContractError(f"gripper state must be open or close, got {state!r}")
        if isinstance(steps, bool) or not isinstance(steps, (int, float)) or not math.isfinite(steps) or steps < 0:
            raise ContractError("gripper steps must be a nonnegative finite number")
        return super().gripper(state, steps)


def changed_skills(parent_code: str, code: str) -> list[str]:
    def functions(text):
        return {n.name.removeprefix("skill_"): ast.dump(n, include_attributes=False)
                for n in ast.parse(text or "").body if isinstance(n, ast.FunctionDef)}
    old, new = functions(parent_code), functions(code)
    return sorted(name for name, body in new.items() if old.get(name) != body)


def validate_scenarios(tests: list, changed: list[str]) -> list[dict]:
    if not isinstance(tests, list) or len(tests) > 30:
        raise ContractError("selftests must be a list with at most 30 cases")
    for test in tests:
        if not isinstance(test, dict) or set(test) - {"skill", "scenario", "call", "expect", "name"}:
            raise ContractError("selftest fields are skill, scenario, call, expect, optional name")
        if test.get("scenario") not in SCENARIOS or not isinstance(test.get("call"), dict):
            raise ContractError("selftest needs a known scenario and a call dict")
        expect = test.get("expect")
        if not isinstance(expect, dict) or not expect or set(expect) - set(SELFTEST_CONTRACT["expect_keys"]):
            raise ContractError("selftest expect is missing or uses unsupported assertions")
        if not any(key in expect for key in ("operations", "return_contains", "holding", "gripper_command")):
            raise ContractError("selftest needs a behavioral assertion, not only a step/call limit")
    missing = [name for name in changed if not any(t.get("skill") == name and t.get("scenario") == "nominal" for t in tests)]
    if missing:
        raise ContractError(f"added/changed skills lack executable nominal selftests: {missing}")
    cases = [dict(t, builtin=False) for t in tests]
    for name in changed:
        first = next(t for t in tests if t.get("skill") == name and t.get("scenario") == "nominal")
        for scenario in SCENARIOS[1:]:
            cases.append({"skill": name, "scenario": scenario, "call": first["call"], "expect": {}, "builtin": True})
    return cases


def _execute(code, cases, params):
    functions = load_skills(code)
    results = []
    for case in cases:
        session = MockSession(case["scenario"], params)
        result = {"skill": case["skill"], "scenario": case["scenario"], "builtin": case["builtin"]}
        count = 0

        def trace(frame, event, arg):
            nonlocal count
            if frame.f_code.co_filename == "<harness skills_code>" and event == "line":
                count += 1
                if count > 20000:
                    raise ContractError("skill exceeded 20,000 interpreted lines")
            return trace

        try:
            if case["skill"] not in functions:
                raise ContractError(f"selftest references unknown skill {case['skill']!r}")
            api = MockSkillAPI(session)
            expected_initial = session.grip > 0 and session.width > 0.01
            if bool(api.holding()) != expected_initial:
                raise ContractError(f"public holding() contract disagrees with command/width in {case['scenario']}")
            if api.holding_status().get("visually_verified") is not False:
                raise ContractError("mock holding status must never claim visual verification")
            sys.settrace(trace)
            try:
                output = functions[case["skill"]](api, dict(case["call"]))
            finally:
                sys.settrace(None)
            if output is not None and not isinstance(output, str):
                raise ContractError("skill must return a short diagnostic string or None")
            if len(output or "") > 2000:
                raise ContractError("skill diagnostic exceeds 2,000 characters")
            expected = case["expect"]
            operations = [x["op"] for x in session.trace]
            if "operations" in expected and not all(op in operations for op in expected["operations"]):
                raise ContractError(f"expected operations {expected['operations']}, observed {operations}")
            if "return_contains" in expected and str(expected["return_contains"]) not in (output or ""):
                raise ContractError(f"expected return to contain {expected['return_contains']!r}; got {output!r}")
            if session.t > expected.get("max_steps", session.task.max_steps):
                raise ContractError(f"used {session.t} steps, above expected {expected.get('max_steps')}")
            if "min_calls" in expected and len(operations) < expected["min_calls"]:
                raise ContractError(f"only {len(operations)} calls, expected at least {expected['min_calls']}")
            status = session.holding_status()
            if "holding" in expected and status["candidate_holding"] != expected["holding"]:
                raise ContractError(f"candidate holding status {status}, expected {expected['holding']}")
            if "gripper_command" in expected and status["command"] != expected["gripper_command"]:
                raise ContractError(f"gripper status {status}, expected {expected['gripper_command']}")
            result.update(ok=True, output=output, steps=session.t, gripper_status=status)
        except Exception as exc:
            result.update(ok=False, error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        result["trace"] = session.trace
        results.append(result)
    return {"ok": all(x["ok"] for x in results), "scope": SCOPE, "cases": results}


def _virtual_memory_bytes():
    """Linux VSZ after NumPy/native-library initialization, not resident memory."""
    pages = int(pathlib.Path("/proc/self/statm").read_text(encoding="ascii").split()[0])
    return pages * os.sysconf("SC_PAGE_SIZE")


def _apply_memory_limit(vms_reader=None, resource_module=None):
    """Budget *additional* address space; never place the cap below imported NumPy."""
    extra = 512 * 1024**2
    info = {"extra_budget_bytes": extra, "applied": False}
    try:
        if resource_module is None:
            import resource as resource_module
        baseline = (vms_reader or _virtual_memory_bytes)()
        requested = max(2 * 1024**3, baseline + extra)
        soft, hard = resource_module.getrlimit(resource_module.RLIMIT_AS)
        info.update(baseline_vms_bytes=baseline, requested_address_limit_bytes=requested,
                    inherited_soft_bytes=soft, inherited_hard_bytes=hard)
        # An external resource policy is not ours to raise. Do not install a new,
        # deceptively tight limit when it cannot provide the promised extra budget.
        if any(value != resource_module.RLIM_INFINITY and value < requested for value in (soft, hard)):
            info["reason"] = "external_limit_below_baseline_plus_budget; inherited limit left unchanged"
            return info
        resource_module.setrlimit(resource_module.RLIMIT_AS, (requested, hard))
        info.update(applied=True, effective_soft_bytes=requested)
    except (OSError, ValueError, ImportError) as exc:
        info["reason"] = f"address-space cap unavailable: {type(exc).__name__}: {exc}"
    return info


def _worker(code, cases, params, output):
    limits = {"applied": False, "reason": "no Linux /proc address-space measurement"}
    try:
        if sys.platform.startswith("linux"):
            limits = _apply_memory_limit()
        output.put({**_execute(code, cases, params), "resource_limits": limits})
    except BaseException as exc:
        output.put({"ok": False, "scope": SCOPE, "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(), "cases": [], "resource_limits": limits})


def check_skills(code: str, parent_code: str, tests: list, params=None, timeout=12.0) -> dict:
    """Static validation, then actual isolated execution; return full diagnostics."""
    load_skills(code)
    changed = changed_skills(parent_code, code)
    cases = validate_scenarios(tests, changed)
    if not cases:
        return {"ok": True, "scope": SCOPE, "changed_skills": changed, "cases": []}
    context = multiprocessing.get_context("spawn")
    output = context.Queue()
    process = context.Process(target=_worker, args=(code, cases, params, output), daemon=True)
    process.start()
    try:
        result = output.get(timeout=timeout)
    except queue.Empty:
        result = {"ok": False, "scope": SCOPE, "error": f"mock execution exceeded {timeout}s or worker exited", "cases": []}
    finally:
        process.join(timeout=0.5)
        if process.is_alive():
            process.terminate()
            process.join(timeout=2)
        output.close()
    return {**result, "changed_skills": changed}
