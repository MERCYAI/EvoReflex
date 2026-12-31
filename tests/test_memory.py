from types import SimpleNamespace as NS
from collections import Counter
import copy

import numpy as np
import pytest

from evoreflex.evolve.v3.backend import LiveBackend
from evoreflex.evolve.v3.contracts import TASKS, condition, digest, freeze
from evoreflex.evolve.v3.engine import Engine
from evoreflex.evolve.v42.release import report_cases, report_plan
from evoreflex.evolve.adaptation import memory as m, inheritance as inherit
from evoreflex.harness.runner import EpisodeRunner, RunConfig
from evoreflex.logs.schema import EpisodeWriter


def discovery(n=4):
    rows = []
    for i in range(1, n + 1):
        for ti, task in enumerate(TASKS):
            for j in range(4):
                solo = j < 2
                won = (ti < 2) if solo else (ti != 0 or j == 2)
                case = [*task, j, 7]
                r = dict(
                    case=case,
                    instruction="pick a bowl",
                    event_id=digest([case, i]),
                    source_hash=digest(case),
                    source_split="discovery",
                    valid=True,
                    condition=dict(
                        condition("p", "h", "r"),
                        start_mode=m.FIRST if solo else m.HYBRID,
                    ),
                    success=won,
                    costs={"api_calls": 0 if solo else 2},
                    actions=[dict(op="vla_act")],
                    safety_events=[],
                    skill_errors=[],
                    route_id="test",
                    env_steps=10,
                    exit_reason="task_done" if won else "step_budget",
                    behavior=dict(action_budget=200),
                )
                if solo:
                    r["s1_first_result"] = dict(
                        native_success=won,
                        native_budget=200,
                        prefix_steps=10 if won else 200,
                        recovery_started=not won,
                    )
                rows.append(dict(round=i, split="discovery", row=r))
    return rows


def prior(n=4, first=m.FIRST):
    release = dict(round=n - 1, policy="p", harness="h")
    tasks = {m.key(k): first if i == 0 else m.HYBRID for i, k in enumerate(TASKS)}
    p = dict(
        **release,
        origin=inherit.ORIGIN,
        source="route_next" if n == 4 else "M_next",
        tasks=tasks,
        counts=dict(Counter(tasks.values())),
        release_hash=digest(release),
    )
    return dict(p, prior_id=digest(p))


def build(rows, n=4):
    return m.build(rows, n, "p", "h", None, patches={"h": []}, prior=prior(n))


def test_m_eligibility_and_regression():
    rows = discovery()
    snap = build(rows)
    assert snap["meta"]["counts"] == dict(s1_only=1, s1_first=1, hybrid=78)
    assert build(list(reversed(rows))) == snap
    r = rows[-320]["row"]
    r["s1_first_result"].update(
        native_success=False, prefix_steps=200, recovery_started=True
    )
    r["costs"]["api_calls"] = 4  # rescue success must not count
    key = m.key(TASKS[0])
    assert build(rows)["M_task"][key]["proposed_start"] == m.FIRST
    assert build(rows)["M_ability"][key][m.FIRST]["autonomous"] == 7
    r["safety_events"] = ["stop"]
    assert build(rows)["M_task"][key]["proposed_start"] == m.HYBRID
    r["safety_events"] = []
    rows[-319]["row"]["success"] = False
    rows[-319]["row"]["s1_first_result"].update(
        native_success=False, prefix_steps=200, recovery_started=True
    )
    assert build(rows)["M_task"][key]["proposed_start"] == m.HYBRID
    assert build(discovery(5), 5)["M_task"][key]["proposed_start"] == m.ONLY


@pytest.mark.parametrize(
    "fault",
    ["split", "source", "future", "case", "dup", "missing", "calls", "unbalanced"],
)
def test_m_isolation(fault):
    rows = discovery()
    r = rows[0]["row"]
    if fault == "split":
        rows[0]["split"] = "report"
    if fault == "source":
        r["source_split"] = "development"
    if fault == "future":
        rows[0]["round"] = 5
    if fault == "case":
        r["case"][2] = 10
    if fault == "dup":
        rows[-1] = rows[0]
    if fault == "missing":
        rows.pop()
    if fault == "calls":
        r["costs"]["api_calls"] = 1
    if fault == "unbalanced":
        r["condition"]["start_mode"] = m.HYBRID
        del r["s1_first_result"]
    with pytest.raises(ValueError):
        build(rows)


class Task:
    suite_name, task_id = TASKS[0]
    instruction = "original instruction"
    max_steps = 13

    def reset(self, k):
        self.i = 0
        return {}

    def observation(self, obs):
        return {
            "observation/image": np.zeros((4, 4, 3), dtype=np.uint8),
            "observation/wrist_image": np.zeros((4, 4, 3), dtype=np.uint8),
            "observation/state": np.zeros(8),
        }

    def step(self, a):
        self.i += 1
        return {}, self.i == self.win_at, dict(safety_violation=self.i == self.stop_at)


@pytest.mark.parametrize(
    "win,stop,success,steps", [(7, 0, True, 7), (0, 0, False, 13), (4, 4, False, 4)]
)
def test_exclusive_rollout_and_receipt(tmp_path, win, stop, success, steps):
    task = Task()
    task.win_at, task.stop_at = win, stop

    def infer(obs):
        assert obs["prompt"] == task.instruction
        return dict(actions=np.zeros((10, 7)))

    cfg = RunConfig(
        stage="v4_report",
        seed=7,
        replan_steps=10,
        policy_version="p",
        start_mode="standalone",
    )
    runner = EpisodeRunner(NS(infer=infer), run_cfg=cfg)
    log, _ = runner.run_s1(task, 10, memory_only=True)
    assert log.success is success and log.num_steps == steps and log.vlm_calls == 0
    assert bool(log.collision_or_safety_violation) == bool(stop)
    log.init_state_index = 10
    EpisodeWriter(tmp_path).write(log, {})
    req = dict(
        case=[*TASKS[0], 10, 7],
        split="report",
        round=4,
        condition=dict(
            condition("p", "h", "r", mode="standalone"), start_mode="standalone"
        ),
        memory=dict(
            strategy=m.ONLY, profile_id="p", memory_id="m", harness="h", arm="hybrid"
        ),
    )
    backend = object.__new__(LiveBackend)
    backend.protocol = NS(r2_upgrade=True)
    row = backend._outcome(req, tmp_path)
    assert row["memory"]["effective"] == m.ONLY and row["costs"]["api_calls"] == 0
    row["costs"]["api_calls"] = 1
    with pytest.raises(ValueError):
        m.audit_episode(req, row, log.agent_trace)
    runner.vlm = object()
    with pytest.raises(ValueError):
        runner.run_s1(task, 10, memory_only=True)
    runner.vlm = None
    runner.policy = NS(infer=lambda x: dict(actions=np.full((2, 7), np.nan)))
    with pytest.raises(ValueError):
        runner.run_s1(task, 10, memory_only=True)
    assert task.i == 0


def test_system_and_standalone_reports_are_separate(tmp_path, monkeypatch):
    e = object.__new__(Engine)
    e.root, e.runtime, e.experiment, e.v4 = tmp_path, "r", "test", True
    e.protocol = NS(seed=7, r2_upgrade=True, max_concurrency=5, episode_attempts=1)
    e.backend = NS(
        config={"coverage_sampling": True, "experiment_root": str(tmp_path / "active")}
    )
    freeze(tmp_path / "M_prior.json", prior())
    freeze(tmp_path / "round_3/release.json", dict(round=3, policy="p", harness="h"))
    e.start_modes = {}
    assert not m.enabled(e, 3) and m.enabled(e, 4) and m.enabled(e, 5)
    folder = tmp_path / "round_4"
    rel = dict(round=4, policy="p", harness="h")
    monkeypatch.setattr(m, "_patches", lambda registry, ident: [])
    route = m.publish(e, folder, 4, "p", "h", discovery())
    done = dict(memory_id=route["memory_id"], execution_profile=route["profile_id"])
    freeze(folder / "route_next.json", route)
    freeze(folder / "complete.json", done)
    plan = report_plan(e, rel)
    assert plan["hybrid_start"] == m.VERSION
    freeze(folder / "report_plan.json", plan)
    m.verify(folder, route, rel, done)

    def call(name, req, fn, attempts):
        c = req["condition"]
        x = req.get("memory", {})
        if x.get("strategy") == m.ONLY:
            assert c["mode"] == "standalone" and c["harness"] == "none"
        elif x:
            assert c["mode"] == "hybrid" and c["harness"] == "h"
        return dict(
            case=req["case"],
            valid=True,
            source_split=req["split"],
            condition=c,
            success=True,
            event_id=digest(req),
            source_hash=digest(req),
            costs=dict(api_calls=int(c["mode"] == "hybrid")),
            memory=dict(x, effective=x["strategy"]) if x else {},
        )

    e.call = call
    cases = report_cases(7)
    rows = e.collect("r4/report_hybrid", cases, "p", "h", "report", 4)
    assert len(rows) == len({tuple(r["case"]) for r in rows}) == 800
    assert Counter(r["memory"]["strategy"] for r in rows) == {
        m.ONLY: 10,
        m.FIRST: 10,
        m.HYBRID: 780,
    }
    assert m.totals(rows)[m.ONLY]["s2_calls"] == 0
    single = e.collect("r4/select", cases, "p", "h", "report", 4, mode="standalone")
    assert not any(x["memory"] or x["costs"]["api_calls"] for x in single)
    code = e.collect("r4/code", cases[:1], "p", "h", "report", 4, route="code")
    assert code[0]["condition"]["start_mode"] == "code" and not code[0]["memory"]
    with pytest.raises(ValueError):
        e.collect("r4/report_hybrid", cases[:1], "p", "other", "report", 4)
    changed = copy.deepcopy(route)
    changed["tasks"][m.key(TASKS[0])]["start"] = "hybrid"
    with pytest.raises(ValueError):
        m.verify(folder, changed, rel, done)


def test_exclusive_worker_arguments(tmp_path, monkeypatch):
    import queue, sys
    from pathlib import Path
    from evoreflex.evolve.v3 import backend as backend_module

    backend = object.__new__(LiveBackend)
    backend.protocol = NS(v4=True, runtime_model="test", runtime_effort="test")
    backend.repo = Path(__file__).resolve().parents[1]
    backend.serve = lambda policy: None
    backend.ports = queue.Queue()
    backend.ports.put(8651)
    backend.split_active = False
    backend.config = {"python": sys.executable}
    backend.env = {
        "EVOREFLEX_V42": "unused",
        "ASTRA_API_KEY": "test",
        "EVOREFLEX_V42_BUDGET": "test",
    }
    state = {}

    def spawn(argv, **kwargs):
        state.update(argv=argv, env=kwargs["env"])
        return NS()

    monkeypatch.setattr(backend_module.subprocess, "Popen", spawn)
    monkeypatch.setattr(backend_module, "wait_owned", lambda *a, **kw: 0)
    backend._outcome = lambda req, attempt: True
    req = dict(
        case=[*TASKS[0], 10, 7],
        split="report",
        round=4,
        condition=dict(
            condition("p", "h", "r", mode="standalone"), start_mode="standalone"
        ),
        memory=dict(
            strategy=m.ONLY, profile_id="p", memory_id="m", harness="h", arm="hybrid"
        ),
    )
    assert backend.episode(req, tmp_path)
    argv = state["argv"]
    assert (
        "--memory-only" in argv
        and "--harness" not in argv
        and "--no-save-arrays" in argv
    )
    assert (
        argv[argv.index("--mode") + 1] == "s1"
        and argv[argv.index("--start-mode") + 1] == "standalone"
    )
    assert not set(state["env"]).intersection(backend.env)
    assert Path(argv[1]) == backend.repo / "scripts/collect.py"


def test_r3_reads_only_the_discovery_profile(tmp_path):
    from evoreflex.evolve.adaptation import inheritance
    from evoreflex.evolve.v3.contracts import digest, freeze, TASKS
    from evoreflex.evolve.v42.routing import key, VERSION

    release = dict(round=3, policy="p", harness="h")
    route = dict(round=3, version=VERSION, policy="p",
                 tasks={key(t): {"start": "s2_first"} for t in TASKS})
    route["profile_id"] = digest(route)
    freeze(tmp_path / "release.json", release)
    freeze(tmp_path / "route_next.json", route)
    freeze(tmp_path / "complete.json", dict(release_hash=digest(release),
                                            execution_profile=route["profile_id"]))
    prior = inheritance.extract(tmp_path, 4)
    assert prior["counts"] == {"hybrid": 80}
    assert prior["source"] == "route_next"
    assert prior["profile_id"] == route["profile_id"]
    (tmp_path / "route_next.json").write_text("{}", encoding="utf-8")
    with pytest.raises((ValueError, KeyError)):
        inheritance.extract(tmp_path, 4)


@pytest.mark.parametrize(
    "previous,old,new,expected",
    [
        (m.ONLY, (0, 1), (2, 2), m.ONLY),
        (m.ONLY, (2, 1), (1, 0), m.FIRST),
        (m.ONLY, (2, 1), (0, 2), m.FIRST),
        (m.FIRST, (2, 1), (2, 0), m.ONLY),
        (m.FIRST, (2, 2), (2, 1), m.FIRST),
        (m.FIRST, (1, 2), (1, 2), m.HYBRID),
        (m.FIRST, (2, 2), (0, 0), m.HYBRID),
        (m.FIRST, (2, 2), (1, 2), m.FIRST),
        (m.HYBRID, (2, 1), (2, 1), m.FIRST),
        (m.HYBRID, (0, 2), (2, 0), m.HYBRID),
        (m.HYBRID, (1, 2), (2, 2), m.FIRST),
    ],
)
def test_incremental_decisions(previous, old, new, expected):
    a = dict(p_autonomous=0.75, weighted_calls=0.0)
    b = dict(p_success=0.6, weighted_calls=2.0)
    recent = [
        dict(round=i, solo=p[0], hybrid=p[1], unsafe=0)
        for i, p in enumerate([old, new], 3)
    ]
    assert inherit.adjust(previous, a, b, recent)[0] == expected
    recent[-1]["unsafe"] = 1
    assert inherit.adjust(previous, a, b, recent)[0] == m.HYBRID


def test_inherited_release_chain(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "_patches", lambda registry, ident: [])
    stage = tmp_path / "stage4"
    root = stage / "experiment/run"
    folder = root / "round_4"
    cfg = dict(experiment_root=str(root.parent))
    e = NS(root=root, backend=NS(config=cfg))
    freeze(stage / "M_prior.json", prior(4, m.HYBRID))
    freeze(root / "round_3/release.json", dict(round=3, policy="p", harness="h"))
    rel = dict(round=4, policy="p", harness="h", parent="h", parent_policy="p")
    freeze(folder / "release.json", rel)
    route = m.publish(e, folder, 4, "p", "h", discovery())
    done = dict(
        memory_id=route["memory_id"],
        execution_profile=route["profile_id"],
        release_hash=digest(rel),
    )
    freeze(folder / "complete.json", done)
    freeze(folder / "route_next.json", route)
    prev = inherit.pin(folder, tmp_path / "stage5", 5)
    assert prev["source"] == "M_next" and prev["memory_id"] == done["memory_id"]
    assert prev["tasks"][m.key(TASKS[0])] == m.FIRST
    next_m = m.build(discovery(5), 5, "p", "h", None, patches={"h": []}, prior=prev)
    assert next_m["M_task"][m.key(TASKS[0])]["previous_start"] == m.FIRST
    assert next_m["M_task"][m.key(TASKS[0])]["proposed_start"] == m.ONLY
    assert next_m["meta"]["n"] == 1600 and next_m["meta"]["independent_test"] is False
    with pytest.raises(ValueError):
        inherit.valid(prev, 6)
    with pytest.raises(ValueError):
        inherit.valid(prev, 5, dict(rel, policy="wrong"))
    bad = copy.deepcopy(prev)
    bad["tasks"][m.key(TASKS[0])] = m.ONLY
    with pytest.raises(ValueError):
        inherit.valid(bad, 5)
    with pytest.raises(ValueError):
        inherit.extract(folder, 6)
