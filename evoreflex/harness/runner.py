"""Episode runner: System 1 alone (B1) or System 1 + harness (B2 / EvoReflex).

System 2 only talks to System 1 through language (subtask instructions); every executed
action comes from pi0.5 itself, except the short scripted "retreat" motion, which is marked
and never used as training data (its frames get weight 0 via the error segment).
"""

from __future__ import annotations

import collections
import dataclasses
import time

import numpy as np

from evoreflex.envs.libero_env import LiberoTask
from evoreflex.harness.rules import HarnessConfig, Rule
from evoreflex.harness.vlm import VLMClient
from evoreflex.logs.schema import EpisodeLog, Intervention, ProgressCheck, new_episode_id

RETREAT_ACTION = [0.0, 0.0, 0.5, 0.0, 0.0, 0.0, -1.0]  # move up, open gripper
RETREAT_STEPS = 10


@dataclasses.dataclass
class RunConfig:
    stage: str = "S0"
    perturbation: str | None = None
    seed: int = 7
    replan_steps: int = 5
    harness_version: str = "none"
    policy_version: str = "pi0"
    start_mode: str = "hybrid"


class _Recorder:
    def __init__(self):
        self.img, self.wrist, self.state, self.action, self.prompt, self.scripted = [], [], [], [], [], []
        self.executed_actions = None

    def add(self, o: dict, action, prompt: str, scripted: bool = False):
        self.img.append(o["observation/image"])
        self.wrist.append(o["observation/wrist_image"])
        self.state.append(o["observation/state"])
        self.action.append(np.asarray(action, dtype=np.float32))
        if self.executed_actions is not None:
            self.executed_actions.append(np.array(action, dtype=np.float64, copy=True))
        self.prompt.append(prompt)
        self.scripted.append(scripted)

    def arrays(self) -> dict[str, np.ndarray]:
        return {
            "image": np.stack(self.img) if self.img else np.zeros((0, 224, 224, 3), np.uint8),
            "wrist_image": np.stack(self.wrist) if self.wrist else np.zeros((0, 224, 224, 3), np.uint8),
            "state": np.stack(self.state) if self.state else np.zeros((0, 8), np.float32),
            "action": np.stack(self.action) if self.action else np.zeros((0, 7), np.float32),
            "scripted": np.asarray(self.scripted, dtype=bool),
            **({"executed_action": np.asarray(self.executed_actions, dtype=np.float64).reshape((-1, 7))}
               if self.executed_actions is not None else {}),
        }


def gripper_event(actions: list, states: list, h) -> str | None:
    """Detect a gripper event in the steps since the last check (cheap, no model call).
    'release': commanded open after staying closed >= release_min_hold steps (a place/handover just ended).
    'empty_grasp': closed >= empty_grasp_steps with the fingers nearly touching (nothing was grasped)."""
    if len(actions) < 2:
        return None
    g = np.sign(np.round(np.asarray(actions)[:, 6], 2))
    q = np.abs(np.asarray(states)[:, 6])
    run = 0
    for j in range(len(g)):
        if g[j] > 0:
            run += 1
            if run >= h.empty_grasp_steps and np.all(q[j - h.empty_grasp_steps + 1: j + 1] < h.empty_grasp_qpos):
                return "empty_grasp"
        else:
            if run >= h.release_min_hold:
                return "release"
            run = 0
    return None


class _SafetyStop(Exception):
    """An environment safety signal ends the current S1-only episode."""


class EpisodeRunner:
    def __init__(self, policy, vlm: VLMClient | None = None, harness: HarnessConfig | None = None, run_cfg: RunConfig = RunConfig()):
        self.policy = policy  # openpi_client.websocket_client_policy.WebsocketClientPolicy
        self.vlm = vlm
        self.harness = harness
        self.cfg = run_cfg

    # ---------------------------------------------------------------- System 1 primitives
    def _exec_chunk(self, task: LiberoTask, obs, prompt: str, rec: _Recorder, t: int, *, guarded=False):
        o = task.observation(obs)
        chunk = self.policy.infer({**o, "prompt": prompt})["actions"][: self.cfg.replan_steps]
        if guarded:
            values = np.asarray(chunk, dtype=float)
            if values.ndim != 2 or not len(values) or values.shape[1] != 7 or not np.isfinite(values).all():
                raise ValueError("Invalid S1 policy output, no action sent")
        done = False
        for a in chunk:
            rec.add(o, a, prompt)
            obs, done, info = task.step(a)
            t += 1
            if guarded and isinstance(info, dict) and any(info.get(k) for k in
                    ("safety_violation","collision_or_safety_violation","emergency_stop")):
                raise _SafetyStop
            if done or t >= task.max_steps:
                break
            o = task.observation(obs)
        return obs, done, t

    # ---------------------------------------------------------------- B1: System 1 alone
    def run_s1(self, task: LiberoTask, episode_idx: int, *, memory_only=False) -> tuple[EpisodeLog, dict]:
        if memory_only and (self.vlm is not None or self.harness is not None or
                            self.cfg.stage != "v4_report" or self.cfg.start_mode != "standalone"):
            raise ValueError("S1-only cannot load an agent or a harness")
        t0, rec, t, done = time.time(), _Recorder(), 0, False
        obs = task.reset(episode_idx)
        stopped = False
        budget = task.max_steps
        try:
            while not done and t < budget:
                if memory_only:
                    obs, done, t = self._exec_chunk(task, obs, task.instruction, rec, t, guarded=True)
                else:
                    obs, done, t = self._exec_chunk(task, obs, task.instruction, rec, t)
        except _SafetyStop:
            t, done, stopped = len(rec.action), False, True
        log = self._log(task, done, t, t0, vlm_calls=0, subtasks=rec.prompt)
        log.exit_reason = "task_done" if done else "step_budget"
        if memory_only:
            log.agent_trace.append(dict(kind="s1_only", budget=budget))
            if stopped:
                log.exit_reason = "safety_stop"
                log.collision_or_safety_violation = True
                log.agent_trace.append(dict(kind="safety_violation", t=t))
        return log, rec.arrays()

    # ---------------------------------------------------------------- System 1 + harness
    def run_harness(self, task: LiberoTask, episode_idx: int) -> tuple[EpisodeLog, dict]:
        assert self.vlm is not None and self.harness is not None
        h, vlm = self.harness, self.vlm
        calls0 = vlm.calls
        t0, rec, t, done = time.time(), _Recorder(), 0, False
        obs = task.reset(episode_idx)
        checks: list[ProgressCheck] = []
        interventions: list[Intervention] = []
        open_ivs: list[Intervention] = []
        uses: dict[str, int] = collections.Counter()
        last_pass_t = 0
        prev_img = None
        stuck_streak = 0
        ev_from = 0  # index into the recorder where event detection resumes

        o = task.observation(obs)
        queue = collections.deque(vlm.decompose(h.planner_prompt, task.instruction, o["observation/image"]))
        while queue and not done and t < task.max_steps:
            subtask = queue.popleft()
            chunks = 0
            while not done and t < task.max_steps:
                obs, done, t = self._exec_chunk(task, obs, subtask, rec, t)
                chunks += 1
                if done:
                    break
                if h.trigger_mode == "events":
                    ev = gripper_event(rec.action[ev_from:], rec.state[ev_from:], h)
                    if ev is None and chunks < h.chunk_budget:
                        continue
                    ev_from = len(rec.action)
                    if ev == "empty_grasp":  # no VLM call needed: the fingers closed on nothing
                        c = {"done": False, "stuck": True, "dropped": False, "failure_mode": "empty_grasp", "object": None}
                        checks.append(ProgressCheck(t, subtask, False, True, False, "empty_grasp"))
                        stuck_streak = h.stuck_patience - 1
                        o = task.observation(obs)
                        prev_img = o["observation/image"]
                        had_prev = True
                        c_ready = True
                    else:
                        c_ready = False
                elif chunks % h.check_every and chunks < h.chunk_budget:
                    continue
                else:
                    c_ready = False
                o = task.observation(obs)
                had_prev = prev_img is not None
                if not c_ready:
                    c = vlm.check(h.monitor_prompt, subtask, o["observation/image"], o["observation/wrist_image"], prev_img)
                prev_img = o["observation/image"]
                # debounce "stuck": optionally ignore it without a previous frame, and require N consecutive reports
                raw_stuck = c["stuck"] and (had_prev or not h.stuck_needs_prev)
                stuck_streak = stuck_streak + 1 if raw_stuck else 0
                c["stuck"] = stuck_streak >= h.stuck_patience
                if not c_ready:
                    checks.append(ProgressCheck(t, subtask, c["done"], c["stuck"], c["dropped"], c["failure_mode"]))
                if c["done"]:
                    last_pass_t = t
                    for iv in open_ivs:
                        iv.t_rec = t
                    open_ivs.clear()
                    break
                trigger = "dropped" if c["dropped"] else "stuck" if c["stuck"] else "not_done_after_budget" if chunks >= h.chunk_budget else None
                if trigger is None:
                    continue
                rule = next((r for r in h.active_rules(trigger) if uses[r.rule_id] < r.max_uses), None)
                if rule is None:  # no recovery left: give up on this subtask
                    break
                uses[rule.rule_id] += 1
                stuck_streak = 0
                iv = Intervention(rule.rule_id, c["failure_mode"], c["object"], t_err=last_pass_t, t_detect=t, subtask_before=subtask)
                obs, done, t, subtask, queue = self._apply(rule, task, obs, rec, t, subtask, queue)
                iv.subtask_after = subtask
                interventions.append(iv)
                open_ivs.append(iv)
                chunks = 0

        # Plan exhausted (monitor said every subtask is done, or recoveries ran out) but the task is not over:
        # hand control back to System 1 on the original instruction until the step budget ends, so the
        # harness never ends an episode earlier than B1 would. No more VLM calls here.
        while not done and t < task.max_steps:
            obs, done, t = self._exec_chunk(task, obs, task.instruction, rec, t)

        if done:  # task success closes any open intervention
            for iv in open_ivs:
                iv.t_rec = t
        log = self._log(task, done, t, t0, vlm_calls=vlm.calls - calls0, subtasks=rec.prompt, checks=checks, interventions=interventions)
        return log, rec.arrays()

    # ---------------------------------------------------------------- System 1 + agent loop (GR00T-2 style)
    def run_agent(self, task: LiberoTask, episode_idx: int) -> tuple[EpisodeLog, dict]:
        """System 2 = one conversation per episode. The harness queries it at start, on a gripper release, on an
        empty grasp, or when a step exceeds chunk_budget; it answers advance / redo / replan / finish with the next
        instruction for System 1. Only the newest turn carries images (older images become a text placeholder)."""

        from evoreflex.harness.vlm import _parse_json

        h, vlm = self.harness, self.vlm
        calls0 = vlm.calls
        t0, rec, t, done = time.time(), _Recorder(), 0, False
        obs = task.reset(episode_idx)
        checks: list[ProgressCheck] = []
        interventions: list[Intervention] = []
        open_ivs: list[Intervention] = []
        last_advance_t, turns = 0, 0
        msgs = [{"role": "system", "content": h.system_prompt}] if h.system_prompt else []

        def ask(text: str) -> dict:
            nonlocal turns
            o = task.observation(obs)
            for m in msgs:  # keep the conversation, drop old images
                if m["role"] == "user" and isinstance(m["content"], list):
                    m["content"] = [c for c in m["content"] if c["type"] == "text"] + [{"type": "text", "text": "[earlier images omitted]"}]
            msgs.append(vlm.user_turn(text, [o["observation/image"], o["observation/wrist_image"]]))
            raw = vlm.chat(msgs)
            msgs.append({"role": "assistant", "content": raw})
            turns += 1
            try:
                d = _parse_json(raw)
            except Exception:
                d = {}
            return d if isinstance(d, dict) else {}

        d = ask(h.planner_prompt.format(instruction=task.instruction))
        step = str(d.get("instruction") or task.instruction)
        finished = False
        while not done and t < task.max_steps and not finished:
            chunks, ev_from = 0, len(rec.action)
            armed = turns <= 1  # after a query the gripper may still be closed: wait for one opening first
            event = None
            while not done and t < task.max_steps:
                obs, done, t = self._exec_chunk(task, obs, step, rec, t)
                chunks += 1
                if done:
                    break
                if not armed:
                    opens = [i for i in range(ev_from, len(rec.action)) if rec.action[i][6] < 0]
                    if opens:
                        armed, ev_from = True, opens[0]
                event = gripper_event(rec.action[ev_from:], rec.state[ev_from:], h) if armed else None
                if event or chunks >= h.chunk_budget:
                    event = event or "timeout"
                    break
            if done or t >= task.max_steps:
                break
            if turns >= h.max_agent_turns:
                break
            d = ask(h.monitor_prompt.format(subtask=step, event=event, t=t))
            decision = str(d.get("decision", "advance")).lower()
            checks.append(ProgressCheck(t, step, decision in ("advance", "finish"), decision == "redo", False, f"{event}:{decision}"))
            if decision in ("advance", "finish"):
                last_advance_t = t
                for iv in open_ivs:
                    iv.t_rec = t
                open_ivs.clear()
                if decision == "finish":
                    finished = True
            else:  # redo / replan = System 2 intervention
                iv = Intervention(f"A_{decision}", str(d.get("failure", event)), d.get("object"), t_err=last_advance_t,
                                  t_detect=t, subtask_before=step)
                interventions.append(iv)
                open_ivs.append(iv)
            nxt = d.get("instruction")
            if nxt:
                step = str(nxt)
            if decision not in ("advance", "finish", "redo", "replan"):
                checks[-1].failure_mode = f"{event}:unparsed"
            if interventions and interventions[-1].subtask_after is None and decision not in ("advance", "finish"):
                interventions[-1].subtask_after = step

        while not done and t < task.max_steps:  # fallback: System 1 on the original instruction
            obs, done, t = self._exec_chunk(task, obs, task.instruction, rec, t)
        if done:
            for iv in open_ivs:
                iv.t_rec = t
        log = self._log(task, done, t, t0, vlm_calls=vlm.calls - calls0, subtasks=rec.prompt, checks=checks, interventions=interventions)
        return log, rec.arrays()

    def _apply(self, rule: Rule, task: LiberoTask, obs, rec: _Recorder, t: int, subtask: str, queue):
        h, vlm = self.harness, self.vlm
        if rule.kind == "retreat_then_retry":
            for _ in range(RETREAT_STEPS):
                o = task.observation(obs)
                rec.add(o, RETREAT_ACTION, subtask, scripted=True)
                obs, done, _ = task.step(RETREAT_ACTION)
                t += 1
                if done:
                    return obs, True, t, subtask, queue
        elif rule.kind == "rephrase":
            subtask = vlm.rephrase(h.rephrase_prompt, subtask)
        elif rule.kind == "replan":
            o = task.observation(obs)
            remaining = "; then ".join([subtask, *queue])
            new = vlm.decompose(h.planner_prompt, remaining, o["observation/image"])
            subtask, queue = new[0], collections.deque(new[1:])
        # "retry": same subtask, budget reset by the caller
        return obs, False, t, subtask, queue

    def _log(self, task: LiberoTask, success: bool, t: int, t0: float, vlm_calls: int, subtasks, checks=(), interventions=(),
             tokens: tuple[int, int] = (0, 0)) -> EpisodeLog:
        return EpisodeLog(
            prompt_tokens=int(tokens[0]),
            completion_tokens=int(tokens[1]),
            episode_id=new_episode_id(),
            stage=self.cfg.stage,
            task_suite=task.suite_name,
            task_id=task.task_id,
            task_instruction=task.instruction,
            perturbation=self.cfg.perturbation,
            seed=self.cfg.seed,
            harness_version=self.harness.version if self.harness else "none",
            policy_version=self.cfg.policy_version,
            success=success,
            num_steps=t,
            wall_time_s=time.time() - t0,
            vlm_calls=vlm_calls,
            subtask_per_step=list(subtasks),
            progress_checks=list(checks),
            interventions=list(interventions),
        )
