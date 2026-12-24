"""Numbered, switchable recovery rules.

Every rule has an id and an on/off switch so that update ③ (harness pruning) can turn rules
off one by one and run the regression test. Update ① (Sol proposals) edits this file's YAML
twin (configs/harness_c0.yaml) and the prompts, never the grader or the simulator.
"""

from __future__ import annotations

import dataclasses
import pathlib

import yaml


@dataclasses.dataclass
class Rule:
    rule_id: str
    kind: str  # retry | retreat_then_retry | rephrase | replan
    trigger: str  # stuck | dropped | not_done_after_budget | any_failure
    max_uses: int = 1
    enabled: bool = True
    description: str = ""


@dataclasses.dataclass
class HarnessConfig:
    version: str
    chunk_budget: int  # max action chunks per subtask before the monitor declares "not done"
    check_every: int  # monitor every K chunks
    planner_prompt: str
    monitor_prompt: str
    rephrase_prompt: str
    rules: list[Rule]
    stuck_patience: int = 1  # consecutive "stuck" reports needed before intervening
    stuck_needs_prev: bool = False  # ignore "stuck" at a check that has no previous frame to compare with
    mode: str = "rules"  # rules: v0-style numbered recovery rules; agent: GR00T-2-style agent loop (one conversation); code: RoboEvo²-style code agent with motion primitives + vla_act
    system_prompt: str = ""  # agent mode: system message of the per-episode conversation
    max_agent_turns: int = 12  # agent mode: cap on System 2 queries per episode (cost bound)
    max_calls_per_turn: int = 6  # code mode: skill calls executed per agent turn
    finish_recovery_steps: int = 20  # code mode: short policy segment before reobserving a finish proposal
    max_no_progress_turns: int = 2  # code mode: consecutive zero-step turns before a short policy recovery
    skill_params: dict = dataclasses.field(default_factory=dict)  # code mode: tunable skill constants (see code_agent.SKILL_DEFAULTS)
    skills_code: str = ""  # code mode: evolvable skill library, Python `def skill_<name>(s, c)` (see skill_sandbox.py)
    task_modules: list[dict] = dataclasses.field(default_factory=list)  # sealed atomic treatments with observable task scopes
    v3_patches: list[dict] = dataclasses.field(default_factory=list)  # immutable observable-condition patch registry
    execution_route: str = "code_policy"  # code | code_policy | code_icl; enforced inside the executor
    support_rules: list[dict] = dataclasses.field(default_factory=list)  # independently switchable guidance/custom skills
    repair_memory_path: str = ""  # frozen, validated runtime guidance; not an editable proposer field
    allow_candidate_repair_memory: bool = False  # staged validation only; not a proposer-editable field
    training_demo_path: str = ""  # explicit training-only demonstration manifest for code_icl
    reflex_tasks: list = dataclasses.field(default_factory=list)  # code mode, -S2 pruning: "suite:task_id" that S1 has learned; S1 acts first
    reflex_all: bool = False  # code mode, v2: every task runs S1 alone first; System 2 only corrects when S1 fails
    reflex_check_steps: int = 0  # v2 early takeover: System 2 checks S1 every N steps and takes over when off track (0 = no checks)
    reflex_budget_frac: float = 0.6  # share of the step budget S1 gets alone on reflex tasks before System 2 steps in
    trigger_mode: str = "periodic"  # periodic: VLM check every check_every chunks; events: gripper events + budget
    release_min_hold: int = 10  # events: steps the gripper must stay closed before an opening counts as a release
    empty_grasp_steps: int = 8  # events: closed this long with fingers (almost) touching -> empty grasp
    empty_grasp_qpos: float = 0.005  # events: |finger qpos| below this while closed = nothing between the fingers

    @staticmethod
    def load(path: str | pathlib.Path) -> "HarnessConfig":
        d = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))
        d["rules"] = [Rule(**r) for r in d["rules"]]
        return HarnessConfig(**d)

    def save(self, path: str | pathlib.Path) -> None:
        d = dataclasses.asdict(self)
        pathlib.Path(path).write_text(yaml.safe_dump(d, allow_unicode=True, sort_keys=False), encoding="utf-8")

    def active_rules(self, trigger: str) -> list[Rule]:
        return [r for r in self.rules if r.enabled and r.trigger in (trigger, "any_failure")]

    def set_enabled(self, rule_id: str, enabled: bool) -> None:
        for r in self.rules:
            if r.rule_id == rule_id:
                r.enabled = enabled
                return
        raise KeyError(rule_id)
