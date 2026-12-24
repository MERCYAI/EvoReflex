"""Code-agent harness (RoboEvo²-style interface, our own implementation).

System 2 sees RGB views of both cameras plus robot state, never simulator object poses. Each turn it returns
  {"hypothesis": "...", "calls": [{"op": ...}, ...], "next": "reobserve" | "finish"}
and the harness executes the calls: scripted motion primitives anchored at pixels (pixel -> 3D point via the depth
image and camera calibration) and/or `vla_act` (pi0.5 runs a short instruction for N steps). Every env step,
scripted or policy, counts against the same step budget as pi0.5 alone. A finish proposal leads to a short
policy segment followed by another observation while System-2 calls remain. It never marks task success.

Recorded arrays mark scripted steps with `code=True` (policy steps False), so update ② can decide whether to
distill code motions into pi0.5.
"""
from __future__ import annotations

import json
import hashlib
import time

import numpy as np

from evoreflex.envs.libero_env import LiberoTask
from evoreflex.logs.schema import Intervention, ProgressCheck

POS_SCALE = 0.05  # OSC_POSE: action 1.0 = 5 cm goal offset
ROT_SCALE = 0.5  # rad
OPEN, CLOSE = -1.0, 1.0
TABLE_MARGIN = 0.005
# Tunable skill constants (harness `skill_params` overrides them; the proposer may edit these numbers).
SKILL_DEFAULTS = {
    "approach_height": 0.10,   # m above the target before descending (grasp / place)
    "grasp_depth": 0.02,       # m below the clicked surface point when the agent gives no depth
    "grasp_lift": 0.12,        # m lift after closing
    "place_dz": 0.05,          # m above the clicked target surface when releasing
    "close_steps": 10,         # env steps the gripper closes
    "open_steps": 10,          # env steps the gripper opens at release
    "move_gain": 1.5,          # proportional gain of the scripted Cartesian motions
    "vla_default_steps": 40,   # vla_act steps when the agent gives none
}


class RuntimeInfrastructureError(RuntimeError):
    """Environment/observation failure, distinct from a candidate's invalid tool request."""


class PolicyExecutionError(RuntimeError):
    """Policy transport/output failure, including failures inside a custom skill."""


def _grid(img: np.ndarray, step: int = 32) -> np.ndarray:
    """Light coordinate ticks every `step` px so the agent can read pixel positions."""
    from PIL import Image, ImageDraw

    im = Image.fromarray(img).convert("RGB")
    d = ImageDraw.Draw(im)
    w, h = im.size
    for x in range(step, w, step):
        d.line([(x, 0), (x, 4)], fill=(255, 255, 0)); d.line([(x, h - 5), (x, h - 1)], fill=(255, 255, 0))
        d.text((x + 1, 5), str(x), fill=(255, 255, 0))
    for y in range(step, h, step):
        d.line([(0, y), (4, y)], fill=(255, 255, 0)); d.line([(w - 5, y), (w - 1, y)], fill=(255, 255, 0))
        d.text((6, y - 5), str(y), fill=(255, 255, 0))
    return np.asarray(im)


class CodeSession:
    def __init__(self, runner, task: LiberoTask, obs, rec, harness=None):
        self.r, self.task, self.obs, self.rec = runner, task, obs, rec
        self._retest_call = 0
        self.t, self.done = 0, False
        self.grip = OPEN
        self.hold_offset = np.zeros(3)  # grasp point - object center (xy), so place puts the object CENTER on target
        if harness is None and getattr(runner.harness, 'task_modules', []):
            from .scoped_modules import resolve
            harness, _ = resolve(runner.harness, task.suite_name, task.task_id, task.instruction)
        harness = harness or runner.harness
        self.P = {**SKILL_DEFAULTS, **(getattr(harness, "skill_params", None) or {})}
        from evoreflex.harness.skill_sandbox import load_skills

        self.skills = load_skills(getattr(harness, "skills_code", "") or "")
        from .runtime_support import ROUTES, support_context
        self.route = getattr(harness, "execution_route", "code_policy")
        if self.route not in ROUTES:
            raise ValueError("unknown execution route")
        self.support_guidance, disabled, self.support_events = support_context(harness, task, getattr(runner.cfg, "policy_version", ""))
        if not disabled <= set(self.skills):
            raise ValueError("support rules may disable only existing custom skills")
        self.disabled_skills = disabled
        self.skills = {name: fn for name, fn in self.skills.items() if name not in disabled}

    # ---- low level
    def _environment(self, fn, *args):
        try:
            return fn(*args)
        except Exception as e:
            raise RuntimeInfrastructureError(f"{getattr(fn, '__name__', 'environment')}: {type(e).__name__}: {e}") from e

    def _step(self, a, prompt="[code]"):
        o = self._environment(self.task.observation, self.obs)
        self.rec.add(o, a, prompt, scripted=False)
        self.rec.code.append(True)
        self.obs, self.done, _ = self._environment(self.task.step, list(a))
        self.t += 1

    def _infer(self, o: dict, prompt: str):
        """Policy call that survives a dropped websocket (long System-2 turns can outlive the connection)."""
        if self.route != "code_policy":
            raise ValueError("policy inference is forbidden on this execution route")
        request = {**o, "prompt": prompt}
        if getattr(self.r.cfg, "stage", "") == "v4_retest":
            # Existing seeded OpenPI transport. Paired arms share the stream by
            # policy call index, and a transport retry keeps the same draw.
            rng = np.random.default_rng([self.r.cfg.seed, self._retest_call])
            request["_hgi_seed"] = int(rng.integers(0, 2**31))
            self._retest_call += 1
        for attempt in range(3):
            try:
                result = self.r.policy.infer(request)
                if "_hgi_seed" in request and result.get("_hgi_seed") != request["_hgi_seed"]:
                    raise PolicyExecutionError("Unconfirmed paired policy seed in V4 retest")
                actions = result["actions"]
                try:
                    values = np.asarray(actions, dtype=float)
                    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] != 7 or not np.isfinite(values).all():
                        raise ValueError("expected a nonempty finite (N, 7) action array")
                except (ValueError, TypeError) as e:
                    raise PolicyExecutionError(f"invalid policy actions: {e}") from e
                return actions
            except PolicyExecutionError:
                raise
            except Exception as e:
                if attempt == 2:
                    raise PolicyExecutionError(f"policy inference failed: {type(e).__name__}: {e}") from e
                pol = self.r.policy
                try:
                    pol._ws, pol._server_metadata = pol._wait_for_server()
                except Exception as reconnect_error:
                    raise PolicyExecutionError(f"policy reconnect failed: {type(reconnect_error).__name__}: {reconnect_error}") from reconnect_error

    def _budget(self) -> bool:
        limit = getattr(self, "local_limit", None)
        return not self.done and self.t < self.task.max_steps and (limit is None or self.t < limit)

    @property
    def eef(self) -> np.ndarray:
        return np.asarray(self.obs["robot0_eef_pos"], float)

    @property
    def width(self) -> float:
        q = self.obs["robot0_gripper_qpos"]
        return float(abs(q[0]) + abs(q[1]))

    def holding_status(self) -> dict:
        """Proprioceptive candidate, not evidence of an intended object's successful lift."""
        return {"command": "close" if self.grip > 0 else "open", "width_m": self.width,
                "candidate_holding": bool(self.grip > 0 and self.width > 0.01), "visually_verified": False}

    def move_to(self, target, max_steps: int = 60, tol: float = 0.006) -> float:
        target = np.asarray(target, float)
        hist = []
        for _ in range(max_steps):
            if not self._budget():
                break
            err = target - self.eef
            if np.linalg.norm(err) < tol:
                break
            hist.append(self.eef.copy())
            if len(hist) > 4 and np.linalg.norm(hist[-1] - hist[-5]) < 0.003:  # blocked (contact): stop
                break
            a = np.clip(err / POS_SCALE * self.P["move_gain"], -1, 1)
            self._step([*a, 0, 0, 0, self.grip])
        return float(np.linalg.norm(target - self.eef))

    def set_gripper(self, g: float, steps: int = 10):
        if g == OPEN and self.grip == OPEN and self.width > 0.07:
            return
        self.grip = g
        for _ in range(steps):
            if not self._budget():
                break
            self._step([0, 0, 0, 0, 0, 0, g])

    def rotate(self, deg: float):
        rad = np.deg2rad(deg)
        n = max(1, int(np.ceil(abs(rad) / (ROT_SCALE * 0.5))))
        for _ in range(n):
            if not self._budget():
                break
            self._step([0, 0, 0, 0, 0, float(np.clip(rad / n / ROT_SCALE, -1, 1)), self.grip])

    def point(self, call) -> np.ndarray:
        camera = call.get("camera", "agentview")
        if camera not in {"agentview", "wrist"}:
            raise ValueError(f"unknown camera {camera!r}")
        u, v = float(call["u"]), float(call["v"])
        p = self._environment(self.task.pixel_to_world, self.obs, camera, u, v)
        if p is None:
            raise ValueError("no depth at that pixel")
        return p

    # ---- skills
    def run_call(self, c: dict) -> str:
        op = c.get("op")
        if op == "vla_act":
            if self.route != "code_policy":
                raise ValueError("vla_act is forbidden on this execution route, including inside custom skills")
            prompt = str(c.get("prompt") or self.task.instruction)
            n = int(np.clip(int(c["steps"] if "steps" in c else self.P["vla_default_steps"]), 1, 200))
            t_end = self.t + n
            while self._budget() and self.t < t_end:
                o = self._environment(self.task.observation, self.obs)
                chunk = self._infer(o, prompt)[: self.r.cfg.replan_steps]
                if len(chunk) == 0:
                    raise PolicyExecutionError("policy returned an empty action chunk")
                for a in chunk:
                    self.rec.add(o, a, prompt)
                    self.rec.code.append(False)
                    self.obs, self.done, _ = self._environment(self.task.step, list(a))
                    self.t += 1
                    self.grip = CLOSE if float(a[6]) > 0 else OPEN
                    if not self._budget() or self.t >= t_end:
                        break
                    o = self._environment(self.task.observation, self.obs)
            return f"vla_act '{prompt}' ran to t={self.t}"
        if op == "gripper":
            self.set_gripper(CLOSE if c.get("state") == "close" else OPEN)
            return f"gripper {c.get('state')} (width {self.width:.3f} m)"
        if op == "move_rel":
            d = np.array([float(c.get("dx", 0)), float(c.get("dy", 0)), float(c.get("dz", 0))])
            d = np.clip(d, -0.3, 0.3)
            err = self.move_to(self.eef + d, max_steps=80)
            return f"move_rel {np.round(d, 3).tolist()} (residual {err:.3f} m)"
        if op == "move_to_pixel":
            p = self.point(c) + np.array([0, 0, float(c.get("dz", 0.10))])
            err = self.move_to(p, max_steps=80)
            return f"move_to_pixel -> {np.round(p, 3).tolist()} (residual {err:.3f} m)"
        if op == "rotate":
            self.rotate(float(c.get("deg", 0)))
            return f"rotate {c.get('deg')} deg"
        if op == "grasp":
            p = self.point(c)
            self.hold_offset = np.zeros(3)
            if "center_u" in c and "center_v" in c:
                ctr = self.point({"camera": c.get("camera", "agentview"), "u": c["center_u"], "v": c["center_v"]})
                self.hold_offset = np.array([p[0] - ctr[0], p[1] - ctr[1], 0.0])
                if np.linalg.norm(self.hold_offset) > 0.12:
                    self.hold_offset = np.zeros(3)
            depth = float(c["depth"] if "depth" in c else self.P["grasp_depth"])
            self.set_gripper(OPEN, 8)
            approach = self.move_to(p + [0, 0, self.P["approach_height"]])
            descend = self.move_to(p - [0, 0, depth], max_steps=50, tol=0.005)
            self.set_gripper(CLOSE, int(self.P["close_steps"]))
            lift = self.move_to(self.eef + [0, 0, float(c["lift"] if "lift" in c else self.P["grasp_lift"])], max_steps=50)
            status = self.holding_status()
            return (f"grasp at {np.round(p, 3).tolist()} -> holding_status={status}; "
                    f"residual_m approach={approach:.3f}, descend={descend:.3f}, lift={lift:.3f}; "
                    "verify the intended object's lift visually (thin grasps can have small width)")
        if op == "place":
            p = self.point(c) + [0, 0, float(c["dz"] if "dz" in c else self.P["place_dz"])] + self.hold_offset
            approach = self.move_to(p + [0, 0, self.P["approach_height"]])
            descend = self.move_to(p, max_steps=50, tol=0.008)
            release_start = self.t
            self.set_gripper(OPEN, int(self.P["open_steps"]))
            release_steps = self.t - release_start
            lift = self.move_to(self.eef + [0, 0, 0.10], max_steps=40)
            return (f"place target {np.round(p, 3).tolist()} -> open_steps={release_steps}, "
                    f"width={self.width:.3f}; residual_m approach={approach:.3f}, descend={descend:.3f}, lift={lift:.3f}; "
                    "release location unverified; inspect the object and target")
        if op == "push":  # move to a start pixel at a height, then translate
            p = self.point(c) + [0, 0, float(c.get("dz", 0.02))]
            self.set_gripper(CLOSE, 8)
            self.move_to(p + [0, 0, 0.08])
            self.move_to(p, max_steps=50)
            d = np.clip([float(c.get("dx", 0)), float(c.get("dy", 0)), 0.0], -0.3, 0.3)
            self.move_to(self.eef + d, max_steps=80)
            self.move_to(self.eef + [0, 0, 0.08], max_steps=30)
            return f"push from {np.round(p, 3).tolist()} by {np.round(d, 3).tolist()}"
        if op in self.skills:
            from evoreflex.harness.skill_sandbox import run_skill

            return f"{op}: " + run_skill(self.skills[op], self, c)
        raise ValueError(f"unknown op {op!r}")

    def state_text(self) -> str:
        e = self.eef
        return (f"t={self.t}/{self.task.max_steps} steps used. End-effector at x={e[0]:.3f} y={e[1]:.3f} z={e[2]:.3f} m; "
                f"gripper width {self.width:.3f} m ({'closed/holding?' if self.grip > 0 else 'open'}).")


def _outer_json(raw: str) -> dict:
    """The agent reply is one JSON object with nested call objects: parse the OUTERMOST object."""
    txt = raw.strip()
    if txt.startswith("```"):
        txt = txt.strip("`")
        txt = txt[txt.find("{"):] if "{" in txt else txt
    for cand in (txt, txt[txt.find("{"): txt.rfind("}") + 1] if "{" in txt else ""):
        try:
            d = json.loads(cand)
            if isinstance(d, dict):
                return d
        except Exception:
            pass
    return {}


REFLEX_CHECK_PROMPT = (
    "You supervise a learned robot policy (pi0.5) that is executing a tabletop manipulation task on its own. "
    "You get the task, the front camera image from the previous check (image 1), the front camera now (image 2) "
    "and the wrist camera now (image 3). Decide whether the policy is still making progress toward the task. "
    "Say off_track if it is stuck (no meaningful change), works on the wrong object or location, has dropped or "
    "knocked over something important, or is moving away from the goal. Say on_track if it is plausibly progressing. "
    'Reply with JSON only: {"verdict": "on_track" | "off_track", "reason": "<= 20 words"}')


def _request_audit(messages: list[dict]) -> list[dict]:
    """Keep the exact text history, but never duplicate large inline image payloads in JSONL."""
    out = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            content = [dict(c) if c.get("type") != "image_url" else
                       {"type": "image_reference", "index": i, "payload_omitted": True}
                       for i, c in enumerate(content)]
        out.append({"role": m["role"], "content": content})
    return out


def _record_api_error(audit, exc):
    """Keep transport details without storing provider error bodies or credentials."""
    audit["error"] = type(exc).__name__
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and 400 <= status <= 599:
        audit["http_status"] = int(status)
        audit["error"] += f": HTTP {status}"


def _reflex_check(vlm, task: LiberoTask, prev_front: np.ndarray, imgs: dict, t: int,
                  audit: dict | None = None) -> tuple[str, str]:
    """One cheap System-2 glance during S1's solo attempt. Unparseable replies count as on_track (S1 keeps going)."""
    msgs = [{"role": "system", "content": REFLEX_CHECK_PROMPT},
            vlm.user_turn(f"Task: {task.instruction}\nStep {t} of {task.max_steps}.",
                          [prev_front, imgs["agentview"], imgs["wrist"]])]
    if audit is not None:
        audit["request"] = _request_audit(msgs)
    try:
        raw = vlm.chat(msgs)
        d = _outer_json(raw)
        if audit is not None:
            audit.update(raw_response=raw, parsed=d,
                         response_metadata=dict(getattr(vlm, "last_response_metadata", None) or {}))
    except Exception as e:  # a failed check must not kill the episode
        if audit is not None:
            _record_api_error(audit, e)
        return "on_track", f"check failed: {type(e).__name__}"
    v = str(d.get("verdict", "on_track")).lower()
    return ("off_track" if v == "off_track" else "on_track"), str(d.get("reason", ""))[:120]


def run_code(runner, task: LiberoTask, episode_idx: int):
    # A worker can reuse a task. Never leak the rescue allowance to the next reset.
    native = task.max_steps
    try:
        return _run_code(runner, task, episode_idx)
    finally:
        if task.max_steps != native:
            task.max_steps = native


def _run_code(runner, task: LiberoTask, episode_idx: int):
    from evoreflex.harness.runner import _Recorder

    h, vlm = runner.harness, runner.vlm
    active_module = None
    if getattr(h, 'task_modules', []):
        from .scoped_modules import resolve
        h, active_module = resolve(h, task.suite_name, task.task_id, task.instruction)
    calls0 = vlm.calls
    usage0 = dict(getattr(vlm, "usage", None) or {})
    t0 = time.time()
    rec = _Recorder()
    rec.code = []
    obs = task.reset(episode_idx)
    s = CodeSession(runner, task, obs, rec, harness=h)
    stage = str(getattr(runner.cfg, "stage", ""))
    v4 = stage.startswith("v4_")
    audit_v3 = stage.startswith("v3_") or v4
    start_mode = getattr(runner.cfg, "start_mode", "hybrid")
    if v4:
        from . import v4_runtime as rt
        if (start_mode not in {"s1_first", "hybrid", "code"}
                or (start_mode == "code") != (s.route == "code")
                or (start_mode == "s1_first" and stage not in {"v4_discovery", "v4_development", "v4_interaction", "v4_control", "v4_retest"})):
            raise ValueError("V4 start mode is incompatible with route or split")
    if audit_v3:
        from .feedback import INSTRUCTIONS, UNCERTAIN, Recovery, classify, fingerprint, restrict_policy
    import os
    v41 = v4 and os.environ.get("EVOREFLEX_V41")=="1"
    settings = json.loads(os.environ.get("EVOREFLEX_V42", "{}")) if v41 else {}
    if settings and stage in {"v4_discovery", "v4_development"}:
        # Keep the action as sent to LIBERO in addition to the float32 learning tensor.
        rec.executed_actions = []
    sensing = settings.get("perception", "off") != "off"
    pending_views = pending_images = None
    if v41:
        from evoreflex.evolve.v41 import delayed
    patches = getattr(h, "v3_patches", [])
    if patches:
        from .patch_registry import validate_registry
        validate_registry(patches)
    route_text = ("Code+Policy: code skills and bounded vla_act are available." if s.route == "code_policy" else
                  "Code-only execution: vla_act and all policy calls are unavailable. Reobserve and use code skills.")
    support_text = "\n".join(s.support_guidance)
    if s.disabled_skills:
        support_text += "\nUnavailable custom skills: " + ", ".join(sorted(s.disabled_skills))
    msgs = [{"role": "system", "content": h.system_prompt + "\n" + route_text + "\n" + support_text}]
    if audit_v3:
        msgs[0]["content"] += INSTRUCTIONS
        if v4:
            coordinated = (settings.get("execution") and s.route == "code_policy"
                           and not settings["execution"].get("probe"))
            plan_format = rt.COORDINATED_FORMAT if coordinated else rt.FORMAT
            msgs[0]["content"] += plan_format
    if s.route == "code_icl":
        from .runtime_support import training_demo
        guidance, frames = training_demo(h.training_demo_path, task.instruction, task)
        msgs.append(vlm.user_turn("TRAINING DEMONSTRATION: " + guidance + "\nThese images are a different scene; ground targets in current views.", frames))
    checks: list[ProgressCheck] = []
    interventions: list[Intervention] = []
    trace: list[dict] = list(s.support_events)
    if active_module:
        trace.append({'kind': 'task_module', 'id': active_module['id'],
            'sha256': active_module['sha256'], 'route': s.route,
            'system_prompt_bytes': len(msgs[0]['content'].encode('utf-8'))})
    protocol_event = {"kind": "execution_protocol", "route": s.route, "action_budget": task.max_steps}
    trace.append(protocol_event)
    if v4:
        trace[-1].update(start_mode=start_mode)
        if v41:
            trace[-1]["v41"]=True
            if settings and settings.get("demand_routes"):
                trace[-1].update(v42_grouping=True, perception=settings["perception"])
    runtime_program = None
    if getattr(h, "repair_memory_path", ""):
        from evoreflex.evolve.repair_memory import retrieve_runtime
        from .runtime_support import public_fingerprint
        public_images = task.agent_images(s.obs)
        public_state = task.observation(s.obs)["observation/state"]
        start_sha256 = public_fingerprint(public_images, public_state)
        memory = retrieve_runtime(h.repair_memory_path, task_suite=task.suite_name, task_id=task.task_id,
                                  policy_version=runner.cfg.policy_version,
                                  skill_sha256=hashlib.sha256(h.skills_code.encode()).hexdigest(),
                                  public_start_sha256=start_sha256,
                                  allow_candidate=getattr(h, "allow_candidate_repair_memory", False))
        lessons = [row["instruction"] for row in memory["guidance"]]
        if lessons:
            msgs[0]["content"] += "\nValidated repair guidance (check applicability against current views):\n" + "\n".join(lessons)
        runtime_program = memory.get("program")
        trace.append({"kind": "repair_memory", "entry_ids": [row["id"] for row in memory["guidance"]],
                      "public_start_sha256": start_sha256, "program_matched": runtime_program is not None})
    base_system_prompt = msgs[0]["content"]
    feedback = "Episode start."
    queries, no_progress = 0, 0
    query_limit = max(0, int(h.max_agent_turns))
    recovery_steps = int(np.clip(getattr(h, "finish_recovery_steps", 20), 1, 200))
    no_progress_limit = max(1, int(getattr(h, "max_no_progress_turns", 2)))
    if audit_v3:
        recovery = Recovery(query_limit, recovery_steps)
    agent_exit_reason = None
    error_reason = None
    skill_errors = []
    parent_retry = False
    correction = None
    if v4:
        recovery_steps = min(20, recovery_steps)
        no_progress_limit = 2
        recovery.segment = recovery_steps

    def execute(call, phase):
        nonlocal error_reason, pending_views, pending_images
        event = {"kind": "tool", "phase": phase, "call": call, "t_start": s.t}
        trace.append(event)
        if audit_v3:
            event["holding_before"] = s.holding_status()
        scoped = [] if v4 and (parent_retry or phase == "s1_first") else patches
        try:
            if v4:
                pre = s._environment(rt.state, s)
                if v41 and phase == "agent":
                    before_images = s._environment(task.agent_images, s.obs)
                    before_images = [np.array(before_images[k],copy=True) for k in ("agentview","wrist")]
            if scoped:
                from .patch_registry import activate
                event["applied_overrides"] = {}
                with activate(scoped, s, call, trace, event["applied_overrides"]) as active:
                    event["patch_ids"] = active
                    event["result"] = s.run_call(call)
            else:
                event["result"] = s.run_call(call)
            if v4:
                event["progress"] = s._environment(rt.measure, pre, s)
                if settings.get("execution") and phase == "agent":
                    event["progress"]["dz"]=float(s.eef[2]-pre[0][2])
                if sensing and call.get("op") == "grasp":
                    from evoreflex.evolve.v42.perception import track_object
                    post = s._environment(rt.state, s)
                    event["v42_track"] = track_object(pre[2][0], post[2][0], call)
            event["status"] = "ok"
        except Exception as e:
            category = ("environment_error" if isinstance(e, RuntimeInfrastructureError) else
                        "policy_error" if isinstance(e, PolicyExecutionError) else "skill_error")
            event.update(status="error", error_category=category, error=f"{type(e).__name__}: {e}")
            event["result"] = f"ERROR in {call}: {event['error']}"
            if category == "skill_error":
                skill_errors.append(event)
            else:
                error_reason = error_reason or category
        event["t_end"] = s.t
        if audit_v3:
            event["holding_after"] = s.holding_status()
            event["policy_steps"] = sum(not x for x in rec.code[event["t_start"]:s.t])
            event["effect"] = classify(event, s.done)
            if v4 and event["status"] == "ok":
                if not event["progress"]["changed"] and not event["progress"]["visual_change"]:
                    event["invalid_motion"] = True
                    if phase == "agent":
                        event["effect"] = "no_motion"
                if phase == "agent" and event["policy_steps"] and not s.done:
                    signal = rt.signal(event)
                    if signal:
                        trace.append(dict(kind="deviation", source="policy", reason=signal,
                                          t_err=event["t_start"], t_detect=s.t))
                        event["effect"] = "unverified"
            if v41:
                pending_views=pending_images=None
                if delayed.pending(event):
                    end_state = s._environment(rt.state, s)
                    event["progress"]["dz"]=float(end_state[0][2]-pre[0][2])
                    event["verification_state"]="pending_verification"
                    pending_views=(pre[2],end_state[2])
                    pending_images=before_images
                elif event["effect"]=="task_done":
                    event["verification_state"]="verified_completion"
                elif event["effect"] in UNCERTAIN:
                    event["verification_state"]=event["effect"]
            recovery.record(event)
            action = np.asarray(rec.action[event["t_start"]:s.t], dtype="<f4")
            event["action_hash"] = hashlib.sha256(action.tobytes()).hexdigest()
            if event.get("error") == "ValueError: no depth at that pixel":
                event["error_class"] = "missing_depth"
            if event["effect"] not in UNCERTAIN and phase == "agent":
                for error in skill_errors:
                    if error.get("error_class") == "missing_depth" and error["call"]["op"] == call["op"]:
                        error["recovered"] = True
        return event

    def recover(phase):
        if s.route != "code_policy" or error_reason:
            return False
        if audit_v3 and (recovery.used or restrict_policy(s, [] if v4 and parent_retry else patches)):
            return False
        steps = recovery_steps
        if audit_v3 and phase == "fallback" and not parent_retry:
            steps = min(200, task.max_steps - s.t)
        event = execute({"op": "vla_act", "prompt": task.instruction,
                         "steps": min(steps, task.max_steps - s.t)}, phase)
        return event["status"] == "ok" and event["t_end"] > event["t_start"]

    def observe(phase):
        nonlocal error_reason
        try:
            if patches:
                from .patch_registry import guidance
                extra = guidance([] if v4 and parent_retry else patches, s, trace, v4=v4)
                msgs[0]["content"] = base_system_prompt + ("\n" + extra if extra else "")
            return task.agent_images(s.obs)
        except Exception as e:
            trace.append({"kind": "observation_error", "phase": phase, "t": s.t, "error_category": "environment_error",
                          "error": f"{type(e).__name__}: {e}"})
            error_reason = error_reason or "environment_error"
            return None

    # Reflex checks and ordinary agent turns share the same query limit.
    reflex_t = 0
    program_barrier = None
    routing = settings.get("execution")
    skill_probe = routing.get("probe") if routing else None
    if skill_probe and stage!="v4_control":
        raise ValueError("Probe outside development")
    probed=False
    adaptive_start = False
    if routing:
        from evoreflex.evolve.v42 import routing as route_ctl
        if routing["adaptive"] != (stage == "v4_report"):
            raise ValueError("Adaptive starts are isolated from paired development")
        proposed = routing["task"].get("start", "hybrid")
        adaptive_start = (routing["adaptive"] and proposed=="s1_first" and
                          start_mode=="hybrid" and s.route=="code_policy" and
                          not runtime_program and not restrict_policy(s, patches) and
                          not any(p["changes"].get("control", {}).get("policy_chunk_limit") for p in patches))
        trace.append(dict(kind="execution_routing", profile_id=routing["profile_id"],
                          proposed=proposed, assigned=start_mode,
                          effective="s1_first" if adaptive_start else start_mode,
                          adaptive=routing["adaptive"], paired_prior=routing.get("paired_prior"), t=s.t))

    # Bind once after adaptive routing. A later recovery cannot change the start.
    if any("start_mode" in p["trigger"] for p in patches):
        from .patch_registry import start_matches
        s.effective_start_mode = ("s1_first" if adaptive_start else
                                  getattr(runner.cfg, "start_mode", None) if v4 else None)
        patches = [p for p in patches if start_matches(p, s)]

    def policy_barrier():
        from .patch_registry import applicable
        return restrict_policy(s, patches) or any(
            p["changes"].get("control", {}).get("policy_chunk_limit")
            and applicable(p, s, {"op":"vla_act"}) for p in patches)

    def drive_policy(*, delegated=False):
        guard = policy_barrier if delegated or adaptive_start else None
        incident = rt.drive(s, execute, trace, routing=routing, barrier=guard) if routing else rt.drive(s, execute, trace)
        if incident and settings.get("local_recovery") and not parent_retry:
            from evoreflex.evolve.v42.runtime import attempt_local
            attempt_local(s, incident, trace, patches, settings["rules"], execute)
        return incident

    # Explicit S1-first learning arms and their paired controls only. Report-time
    # adaptive starts, ordinary Hybrid, standalone and code-only are unchanged.
    reserve = settings.get("s1_first_recovery_steps", 0) if start_mode == "s1_first" else 0
    if reserve:
        if reserve != 400 or not routing or routing["adaptive"]:
            raise ValueError("Invalid S1-first recovery configuration")
        native = task.max_steps
        runtime_program = None
        exhausted = rt.native_prefix(s, execute)
        reflex_t = s.t
        protocol_event.update(native_budget=native, recovery_cap=reserve,
                              prefix_steps=s.t, prefix_success=bool(s.done), recovery_started=exhausted)
        if exhausted:
            task.max_steps = native + reserve
            protocol_event["action_budget"] = task.max_steps
            # Timeout is known at the boundary. Never label earlier movements
            # as a localized fault, and never change the simulator state here.
            correction = dict(kind="deviation", source="policy", reason="native_budget_exhausted",
                              t_last_good=native, t_err=native, t_detect=native)
            trace.append(correction)
            feedback = (f"S1 used all {native} original actions without completing the task. "
                        f"Recover from these current views with up to {reserve} additional actions. "
                        "Verify the current object and gripper state before acting.")
    elif v4 and (start_mode == "s1_first" or adaptive_start):
        correction = drive_policy()
        if routing:
            reflex_t = s.t
        if correction:
            reflex_t = s.t
            feedback = f"Initial policy paused at step {s.t} ({correction['reason']}). Inspect the current state and correct locally."
        runtime_program = None
    if runtime_program:
        for call in runtime_program["calls"][:max(0, h.max_calls_per_turn)]:
            if not s._budget():
                break
            if audit_v3 and call.get("op") == "vla_act" and restrict_policy(s, patches):
                program_barrier = "policy_unavailable"
                break
            event = execute(call, "frozen_program")
            if audit_v3 and event["effect"] in UNCERTAIN:
                program_barrier = event["effect"]
                break
            if event["status"] != "ok":
                break
        feedback = "Executed a verified program at an exact matching public start; inspect current observations before continuing."
        if program_barrier:
            trace.append(dict(kind="program_interrupted", reason=program_barrier, t=s.t))
            feedback = f"Stored program interrupted ({program_barrier}). Check the current images before proceeding."
    if (not (v4 and (start_mode == "s1_first" or adaptive_start)) and not program_barrier and s.route == "code_policy" and (not audit_v3 or not restrict_policy(s, patches))
            and (getattr(h, "reflex_all", False) or
                 f"{task.suite_name}:{task.task_id}" in set(getattr(h, "reflex_tasks", None) or []))):
        n = int(np.clip(float(getattr(h, "reflex_budget_frac", 0.6)), 0, 1) * task.max_steps)
        k = max(0, int(getattr(h, "reflex_check_steps", 0) or 0))
        initial_images = observe("reflex_start") if k else None
        prev = initial_images["agentview"] if initial_images is not None else None
        while s._budget() and s.t < n and (not k or prev is not None):
            if audit_v3 and restrict_policy(s, patches):
                break
            event = execute({"op": "vla_act", "prompt": task.instruction,
                             "steps": min(k or 200, n - s.t)}, "reflex")
            if event["status"] != "ok" or event["t_end"] == event["t_start"]:
                break
            if not k or not s._budget() or s.t >= n:
                continue
            if queries >= query_limit:
                break
            imgs = observe("reflex_check")
            if imgs is None:
                break
            queries += 1
            audit = {"kind": "reflex_check", "query": queries, "t": s.t}
            trace.append(audit)
            verdict, why = _reflex_check(vlm, task, prev, imgs, s.t, audit)
            if "error" in audit:
                error_reason = error_reason or "api_error"
                break
            checks.append(ProgressCheck(s.t, f"reflex check: {verdict}: {why}"[:200], s.done,
                                        verdict == "off_track", False, "reflex:check"))
            if verdict == "off_track":
                break
            prev = imgs["agentview"]
        reflex_t = s.t
        if s._budget():
            interventions.append(Intervention("C_reflex", "System 2 follows the initial S1 segment", None,
                                              t_err=0, t_detect=s.t, subtask_after=""))
        checks.append(ProgressCheck(s.t, "reflex: System 1 acted alone first", s.done, False, False, f"reflex:vla_act:{n}"))
        feedback = (f"System 1 (pi0.5) acted on this task for {s.t} steps. "
                    "Inspect the current scene and choose the next action.")

    while s._budget() and not error_reason:
        if queries >= query_limit:
            if not audit_v3 or query_limit != recovery.base or (no_progress >= no_progress_limit and not parent_retry):
                break
            extra = 1 if parent_retry else recovery.extension(task.max_steps - s.t, restrict_policy(s, patches))
            if not extra:
                break
            query_limit += extra
            trace.append(dict(kind="turn_extension", t=s.t, extra=extra, limit=query_limit))
        imgs = observe("agent")
        if imgs is None:
            agent_exit_reason = "environment_error"
            break
        for m in msgs:
            if m["role"] == "user" and isinstance(m["content"], list):
                m["content"] = [c for c in m["content"] if c["type"] == "text"] + [
                    {"type": "text", "text": "[earlier images omitted]"}]
        if v4:
            turn_start, prior_feedback = len(msgs), feedback
        if audit_v3:
            remaining = task.max_steps - s.t
            feedback += f"\nRemaining: {remaining} actions, {query_limit - queries} planned observations."
            if restrict_policy(s, [] if v4 and parent_retry else patches):
                feedback += "\nCurrent scope is Code only. Policy calls are disabled."
            elif recovery.misses:
                feedback += (f"\nLast signal: {recovery.last_signal}. Check the new views and revise your "
                             "approach. Consider a short policy handoff before repeating this motion.")
        if v4:
            allowed = rt.available(s, [] if parent_retry else patches)
            feedback += f"\nAllowed simulator operations: {allowed}. Verify the previous action from current views."
        if routing and not parent_retry:
            holding = s.holding_status()["candidate_holding"]
            budget = route_ctl.plan(routing, task.instruction, task.max_steps-s.t, holding)
            trace.append(dict(kind="action_budget_plan", t=s.t, **budget))
            if s.route=="code_policy" and not restrict_policy(s,patches):
                feedback += "\n" + route_ctl.hint(routing, task.instruction, task.max_steps-s.t, holding)
                if not skill_probe and not policy_barrier():
                    feedback += ("\nA single full-task vla_act may continue under local monitoring. "
                                 "Use a distinct short subgoal for a local policy action. After a verified "
                                 "lift or repair, give visual evidence. When no further code is needed, "
                                 "an empty reobserve with verified progress lets the controller resume S1. "
                                 "Do not report progress on an uncertain grasp.")
            else:
                feedback += f"\nCode only. Remaining steps {budget['remaining']}, estimated margin {budget['margin']}. Reobserve before repeating moves."
            if s.route=="code_policy" and routing["adaptive"] and routing["task"].get("start")=="s2_first":
                feedback += "\nPrefer the shortest verified code path. Use policy for a specific remaining need."
        if skill_probe and not probed and not parent_retry:
            from evoreflex.evolve.v42.skills import prompt as skill_prompt
            feedback += "\n"+skill_prompt(skill_probe,patches,s)
        if sensing and not parent_retry:
            from evoreflex.evolve.v42.perception import advise
            if settings.get("calibrated"):
                hint = advise(s, patches, trace, settings["calibrated"])
                if hint:
                    feedback += "\n" + hint
            local = next((x for x in reversed(trace) if x.get("kind") == "local_recovery"), None)
            if local and local["end"] == s.t:
                feedback += "\nA local code recovery ran. Check the new views before continuing."
        text = (f"Task: {task.instruction}\n{feedback}\n{s.state_text()}\n"
                "Image 1 = front camera (agentview), image 2 = wrist camera; both 512x512, u = column from the left, "
                "v = row from the top (yellow ticks every 64 px). Reply with the JSON object only.")
        if v4:
            text += "\n" + rt.PLAN_INSTRUCTION
            if pending_views is not None:
                text += delayed.PROMPT
        pictures = [_grid(imgs["agentview"], 64), _grid(imgs["wrist"], 64)]
        if v41 and pending_images is not None:
            pictures.extend(_grid(img,64) for img in pending_images)
        msgs.append(vlm.user_turn(text, pictures))
        queries += 1
        start = s.t
        audit = {"kind": "agent_turn", "query": queries, "t_start": start,
                 "request": _request_audit(msgs), "executed_calls": [], "skipped_calls": []}
        trace.append(audit)
        if audit_v3:
            audit["input_sha256"] = fingerprint(msgs)
        try:
            raw = vlm.chat(msgs)
        except Exception as e:
            if v4:
                _record_api_error(audit, e)
            else:
                audit["error"] = f"{type(e).__name__}: {e}"
            audit["t_end"] = s.t
            error_reason = error_reason or "api_error"
            agent_exit_reason = "api_error"
            break
        audit.update(raw_response=raw,
                     response_metadata=dict(getattr(vlm, "last_response_metadata", None) or {}))
        msgs.append({"role": "assistant", "content": raw})
        if v4:
            audit.update(parent_retry=parent_retry, allowed=allowed)
            d, invalid = rt.parse(raw, allowed, h.max_calls_per_turn)
            if invalid:
                audit["initial_parse_error"] = invalid
                # Keep an invalid request observable without dispatching it.
                try:
                    initial = json.loads(raw)
                    if isinstance(initial, dict) and isinstance(initial.get("calls"), list):
                        audit["invalid_tools"] = [c["op"] for c in initial["calls"]
                                                  if isinstance(c, dict) and isinstance(c.get("op"), str)]
                except (ValueError, TypeError):
                    pass
                if queries < query_limit:
                    msgs.append({"role": "user", "content": (
                        f"{invalid} Allowed simulator operations: {allowed}. Same views. "
                        + plan_format + "\n" + rt.PLAN_INSTRUCTION
                    )})
                    queries += 1
                    retry = dict(kind="format_repair", query=queries, t=s.t, input_sha256=fingerprint(msgs))
                    trace.append(retry)
                    try:
                        raw = vlm.chat(msgs)
                    except Exception as exc:
                        _record_api_error(retry, exc)
                        audit["t_end"] = s.t
                        error_reason = agent_exit_reason = "api_error"
                        break
                    retry.update(raw_response=raw, response_metadata=dict(getattr(vlm, "last_response_metadata", None) or {}))
                    msgs.append({"role": "assistant", "content": raw})
                    d, invalid = rt.parse(raw, allowed, h.max_calls_per_turn)
                    retry["valid"] = not invalid
                if invalid:
                    audit["parse_error"] = invalid
            verified = delayed.verify(trace,d.get("verification"),s.t,pending_views) if v41 else None
            pending_views=pending_images=None
            if verified is None:
                verified = rt.verify_previous(trace, d.get("verification"), s.t)
            if verified and correction and correction.get("t_fix_start") is not None and "t_verified" not in correction:
                correction.update(t_fix_end=s.t, t_verified=s.t)
            handback = None
            if (routing and verified and not invalid and not parent_retry and not skill_probe
                    and not skill_errors and not policy_barrier() and d.get("next") == "reobserve"
                    and not d.get("calls")):
                # A later empty turn must not re-certify a stale action.
                boundary = next((item for item in reversed(trace) if item is not audit and item.get("kind") in
                                 {"tool", "agent_turn", "deviation", "safety_violation", "observation_error"}), None)
                if boundary and boundary["kind"] == "tool":
                    handback = route_ctl.handoff_reason(routing, boundary, correction, d, s.t, task.max_steps - s.t)
                trace.append(dict(kind="handoff_review", t=s.t, reason=handback, accepted=bool(handback)))
            if d.get("next") == "handoff" or handback:
                if verified and not restrict_policy(s, patches) and (not routing or not policy_barrier()):
                    audit.update(t_end=s.t, requested_calls=[], handoff=True)
                    if correction:
                        correction["t_handoff"] = s.t
                    trace.append(dict(kind="handoff", t=s.t, target="policy",
                                      **(dict(automatic=True, reason=handback) if handback else {})))
                    parent_retry = False
                    no_progress = 0
                    correction = drive_policy(delegated=True)
                    feedback = "Policy returned. Inspect current views and resolve the new obstruction."
                    continue
                audit["handoff_rejected"] = "missing_verified_progress_or_policy_permission"
        else:
            d = _outer_json(raw)
        audit["parsed"] = d
        requested = d.get("calls", [])
        audit["requested_calls"] = requested
        calls = requested if isinstance(requested, list) else []
        results = []
        if not d or not isinstance(requested, list):
            audit.setdefault("parse_error", "Expected a JSON object with calls as a list")
            results.append(audit["parse_error"])
        stop_reason = None
        # The original goal can be delegated on a fixed-start Hybrid arm too.
        # Observe after the first chunk, not only after a 200-step request.
        monitor = (routing and not parent_retry and not invalid and not skill_probe
                   and not skill_errors and len(calls) == 1 and d.get("next") == "reobserve"
                   and (start == 0 or verified) and not policy_barrier()
                   and calls[0].get("steps", s.P["vla_default_steps"]) >= 10
                   and route_ctl.wants_full_task(routing, task, calls[0]))
        for i, c in enumerate(calls):
            reason = stop_reason
            if reason is None and i >= max(0, h.max_calls_per_turn):
                reason = "call_limit"
            if reason is None and not s._budget():
                reason = "episode_stopped"
            if reason is not None:
                audit["skipped_calls"].append({"index": i, "call": c, "reason": reason})
                continue
            if not isinstance(c, dict) or not isinstance(c.get("op"), str):
                results.append(f"Invalid call at index {i}: expected an object with an op string")
                audit["skipped_calls"].append({"index": i, "call": c, "reason": "invalid_call"})
                stop_reason = "invalid_call"
                continue
            if audit_v3 and c["op"] == "vla_act" and restrict_policy(s, [] if v4 and parent_retry else patches):
                stop_reason = "policy_unavailable"
                audit["skipped_calls"].append({"index": i, "call": c, "reason": stop_reason})
                results.append("Policy is unavailable in this scope. Inspect the scene and use code skills.")
                continue
            if v4 and correction and c["op"] != "vla_act" and "t_fix_start" not in correction:
                correction["t_fix_start"] = s.t
            limited = None
            if v4 and not parent_retry and c["op"] == "vla_act":
                from .patch_registry import applicable
                for patch in patches:
                    cap = patch["changes"].get("control", {}).get("policy_chunk_limit")
                    if (cap and applicable(patch, s, c) and c.get("steps", s.P["vla_default_steps"]) > cap):
                        limited = patch["id"]
                        c = dict(c, steps=cap)
                        break
            if skill_probe and not probed and not parent_retry:
                from evoreflex.evolve.v42.skills import substitute
                c=substitute(skill_probe,patches,s,c)
                if c["op"] in skill_probe["names"]:
                    probed=True
                    stop_reason="probe_reobserve"
                    trace.append(dict(kind="skill_probe", t=s.t, id=skill_probe["pid"], op=c["op"]))
            if monitor:
                c = dict(c, steps=min(10, task.max_steps-s.t))
            event = execute(c, "agent")
            if limited and event["status"] == "ok" and not s.done:
                event["applied_overrides"][limited] = {"control": "policy_chunk_limit"}
                event["control_barrier"] = True
                stop_reason = "control_reobserve"
            if v4 and not s.done and not parent_retry and i + 1 < len(calls) and event["effect"] not in UNCERTAIN:
                for patch in patches:
                    ctrl = patch["changes"].get("control", {})
                    if patch["id"] in event.get("patch_ids", []) and c["op"] in ctrl.get("observe_after", []):
                        stop_reason = "control_reobserve"
                        event["applied_overrides"][patch["id"]] = {"control": "observe_after"}
                        event["control_barrier"] = True
                        results.append("Refresh both views before executing dependent actions.")
            audit["executed_calls"].append(dict(event))
            results.append(event["result"])
            if event["status"] == "error":
                stop_reason = "previous_call_error"  # inspect before executing dependent calls
            elif audit_v3 and event["effect"] in UNCERTAIN:
                stop_reason = "reobserve_required"
                results.append(f"Observed {event['effect']} for {c['op']}. Pending calls cancelled. "
                               "Check the new views before any dependent action or release.")
        actual = [e["call"] for e in audit["executed_calls"]]
        ops = ",".join(c["op"] for c in actual)
        res = " ; ".join(r[:70] for r in results)
        checks.append(ProgressCheck(s.t, str(d.get("hypothesis", ""))[:300], s.done, False, False,
                                    f"code:{ops} | {res}"[:400]))
        if any(c["op"] != "vla_act" for c in actual):
            interventions.append(Intervention("C_code", str(d.get("hypothesis", ""))[:200], None,
                                              t_err=start, t_detect=s.t, subtask_after=json.dumps(actual)))
        audit["t_end"] = s.t
        finish_proposed = str(d.get("next", "reobserve")).lower() == "finish"
        audit["finish_proposed"] = finish_proposed
        feedback = "Results of your last calls: " + ("; ".join(results) if results else "no tool calls requested")
        no_progress = no_progress + 1 if s.t == start else 0
        if not s._budget():
            break
        if (monitor and not error_reason and not stop_reason and len(actual) == 1
                and route_ctl.should_continue(routing, task, actual[0],
                    audit["executed_calls"][0], bool(start == 0 or verified), policy_barrier())):
            if correction and verified:
                correction["t_handoff"] = start
            trace.append(dict(kind="policy_continuation", t=s.t, reason="full_task_progress",
                              after_repair=bool(verified)))
            correction = drive_policy(delegated=True)
            feedback = "Full-task execution paused. Inspect the current observation and diagnose the interruption."
            continue
        if v4 and not error_reason:
            if not invalid and d.get("next") == "reobserve" and not calls:
                # Keep the empty reply in the audit, without repeating a claim that
                # tools are unavailable. The next observation still costs a turn.
                audit["empty_reobserve"] = True
                del msgs[turn_start:]
                feedback = prior_feedback + "\n" + rt.EMPTY_PLAN_FEEDBACK
            if parent_retry:
                if s.t == start:
                    if recover("no_progress_recovery"):
                        parent_retry = False
                        no_progress = 0
                        continue
                    agent_exit_reason = error_reason or "no_progress"
                    break
                parent_retry = False
            elif invalid or no_progress >= 2:
                # Drop injected guidance and prior invalid responses on the one parent retry.
                parent_retry = True
                msgs[:] = [{"role": "system", "content": base_system_prompt}]
                trace.append(dict(kind="parent_retry", t=s.t, reason="format" if invalid else "empty_calls"))
                feedback = "Parent logic restored. Inspect the scene and provide a valid action."
                continue
            elif finish_proposed and no_progress == 1:
                feedback += " Goal not confirmed. Reinspect both views before another finish."
                continue
        if audit_v3:
            if error_reason:
                break
            if stop_reason:
                finish_proposed = False
                audit["barrier"] = stop_reason
            if recovery.used and (finish_proposed or no_progress >= no_progress_limit):
                audit["recovery_deferred"] = "no_intervening_action"
                feedback += ("\nAutomatic recovery already ran. Diagnose the remaining mismatch. "
                             "Do not repeat finish. Choose a different corrective action.")
                if no_progress >= no_progress_limit:
                    agent_exit_reason = "no_progress"
                    break
                continue
            if (recovery.handoff(s.t, task.max_steps) and not restrict_policy(s, patches)
                    and not error_reason and stop_reason == "reobserve_required"):
                audit["recovery_requested"] = "budget_recovery"
                # The policy receives fresh front/wrist images. No queued calls survive the handoff.
                if not recover("budget_recovery"):
                    agent_exit_reason = error_reason or "no_progress"
                    break
                feedback += (f"\n{recovery.last_signal}. A short policy handoff ran under the remaining "
                             "step budget. Inspect both views and select a different correction.")
                no_progress = 0
                continue
            if stop_reason and no_progress < no_progress_limit:
                continue
        if finish_proposed or no_progress >= no_progress_limit:
            if s.route != "code_policy" or (audit_v3 and restrict_policy(s, patches)):
                feedback += "\nPolicy recovery is unavailable on this route. Inspect the current scene and revise code calls."
                if audit_v3 and no_progress >= no_progress_limit:
                    agent_exit_reason = "no_progress"
                    break
                continue
            phase = "finish_recovery" if finish_proposed else "no_progress_recovery"
            audit["recovery_requested"] = phase
            if not recover(phase):
                agent_exit_reason = error_reason or "no_progress"
                break
            no_progress = 0
            # This message describes the chosen controller behavior, never the grader's answer.
            feedback += (f"\nA short policy segment of at most {recovery_steps} steps followed this proposal. "
                         "Reinspect the current images; verify object identity, placement and gripper state, "
                         "then choose a correction or another finish proposal.")

    if agent_exit_reason is None:
        agent_exit_reason = "task_done" if s.done else ("step_budget" if not s._budget() else "agent_turn_limit")
    trace.append({"kind": "agent_exit", "reason": agent_exit_reason, "t": s.t, "queries": queries})
    # Once the observation budget is used, keep policy fallback bounded and auditable.
    fallback_stalled = False
    while s._budget() and s.route == "code_policy" and not error_reason:
        if audit_v3 and (recovery.used or restrict_policy(s, patches) or agent_exit_reason == "no_progress"):
            break
        if not recover("fallback"):
            fallback_stalled = True
            break
        if audit_v3:
            break
    if s.done:
        for iv in interventions:
            iv.t_rec = s.t
    from .runtime_support import append_completion_evidence
    append_completion_evidence(trace, s.done and not error_reason, s.t, reflex_t)
    if v4:
        if correction and s.done and correction.get("t_fix_start") is not None and "t_verified" not in correction:
            final_tool = next((t for t in reversed(trace) if t["kind"] == "tool"), {})
            if final_tool.get("phase") == "agent" and not final_tool.get("policy_steps"):
                correction.update(t_fix_end=s.t, t_verified=s.t)
        from evoreflex.evolve.v4.supervision import evidence
        # Replace the legacy completion-only label, including on policy finishes.
        if trace[-1].get("kind") == "correction_segment":
            trace.pop()
        for index, proof in evidence(trace, s.done and not error_reason).items():
            trace.append(dict(kind="correction_segment", phase=proof["phase"], t_start=proof["start"],
                              t_end=proof["end"], evidence=dict(verified=True, tool_index=index, **proof)))
        if s.t == 0:
            trace.append(dict(kind="zero_action", reason=error_reason or agent_exit_reason))
    elif audit_v3 and s.done and not error_reason:
        from .feedback import record_contact_segment
        record_contact_segment(trace)
    u1 = getattr(vlm, "usage", None) or {}
    tokens = (u1.get("prompt_tokens", 0) - usage0.get("prompt_tokens", 0),
              u1.get("completion_tokens", 0) - usage0.get("completion_tokens", 0))
    log = runner._log(task, s.done, s.t, t0, vlm_calls=vlm.calls - calls0, subtasks=rec.prompt, checks=checks,
                      interventions=interventions, tokens=tokens)
    log.agent_trace = trace
    log.agent_exit_reason = agent_exit_reason
    log.skill_errors = skill_errors
    log.exit_reason = error_reason or ("skill_error" if skill_errors else
                                      "task_done" if s.done else "no_progress" if fallback_stalled else "step_budget")
    if audit_v3 and not s.done and not error_reason and not skill_errors and s._budget():
        log.exit_reason = "no_progress" if fallback_stalled else agent_exit_reason
    trace.append({"kind": "episode_exit", "reason": log.exit_reason, "t": s.t})
    arrays = rec.arrays()
    arrays["code"] = np.asarray(rec.code, dtype=bool)
    arrays["reflex_t"] = np.asarray([reflex_t], dtype=np.int64)
    return log, arrays
