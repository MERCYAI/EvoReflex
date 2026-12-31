"""Offline checks for the fixed checkpoint and single-pass evaluation contract."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace as NS

import json

import pytest

from evoreflex.evolve.v3.backend import LiveBackend
from evoreflex.evolve.v3.contracts import (
    TASKS,
    condition,
    digest,
    file_hash,
    freeze,
    read,
)
from evoreflex.evolve.v4.review import review_wave
from evoreflex.evolve.v42 import Protocol, checkpoint, release
from evoreflex.evolve.v42.development import Scheduler
from evoreflex.evolve.v42.pipeline import HarnessPipeline


@pytest.mark.parametrize("steps", [7000, 9000])
def test_final_update_only(tmp_path, steps):
    root = tmp_path / "checkpoints"
    path = root / str(steps - 1)
    freeze(root / "999" / "params" / "weights", {"unused": True})
    freeze(path / "params" / "weights", {"step": steps})
    freeze(path / "_CHECKPOINT_METADATA", dict(commit_timestamp_nsecs=1))
    norm = path / "assets" / "norm_stats.json"
    freeze(norm, {"state": [1]})
    receipt = dict(
        checkpoint=str(path),
        recipe=dict(steps=steps),
        completed_steps=steps,
        audit=dict(
            checkpoint_loadable=True,
            normalization_hashes={str(norm.relative_to(path)): file_hash(norm)},
        ),
    )
    freeze(tmp_path / "receipt.json", receipt)
    backend = object.__new__(LiveBackend)
    backend.registry = tmp_path / "registry"
    result = checkpoint.bind_final(tmp_path, receipt, backend.register_policy)
    checkpoint.verify_final(result, backend.registry)
    with pytest.raises(ValueError):
        checkpoint.verify_final(
            dict(result, checkpoint=str(root / "999")), backend.registry
        )
    with pytest.raises(ValueError):
        checkpoint.bind_final(
            tmp_path, dict(receipt, completed_steps=steps - 1), backend.register_policy
        )
    norm.write_text("{}", encoding="utf8")
    with pytest.raises(ValueError):
        checkpoint.bind_final(tmp_path, receipt, backend.register_policy)


def make_row(case, label, success, mode="hybrid", split="report"):
    identity = condition("policy", label, "runtime", mode=mode)
    identity["start_mode"] = mode
    return dict(
        case=case,
        instruction="grasp the bowl",
        condition=identity,
        source_split=split,
        event_id=digest([label, case]),
        source_hash=digest(case),
        valid=True,
        success=success,
        actions=[],
    )


def test_development_uses_all_original_pairs_once(tmp_path):
    cases = [[*TASKS[0], i, 7] for i in range(4)]
    group = dict(
        id="group", cases=cases, original_failures=cases[1:], representatives=[cases[1]]
    )
    patch = dict(id="patch", layer="control", trigger={}, hash="hash")
    scheduler = NS(directory=tmp_path, screens={}, protocol=Protocol(rounds=4))
    calls = []

    def evaluate(label, keys):
        calls.append((label, keys))
        return [
            make_row(k, label, i == int(label == "patch"), split="development")
            for i, k in enumerate(keys)
        ]

    parent, child = Scheduler.screen(
        scheduler,
        group,
        patch,
        lambda ks: evaluate("base", ks),
        lambda ks: evaluate("patch", ks),
    )
    assert calls == [("base", cases), ("patch", cases)]
    record = dict(layer="control", patch_hash="hash", tag="potential")
    review_wave(tmp_path, {"patch": (group, parent, child, record)}, version="v42")
    assert record["review"]["pairs"] == 4
    assert record["review"]["W"] == record["review"]["L"] == 1
    rows = read(tmp_path / "reviews/patch.json")["cases"]
    assert [r["original"] for r in rows] == cases
    assert all(len(r["observations"]) == 1 for r in rows)
    with pytest.raises(ValueError):
        review_wave(
            tmp_path,
            {"patch": (group, parent, child + child[:1], record)},
            version="v42",
        )


def test_pipeline_respects_each_groups_stop():
    visits = {"a": [], "b": []}

    def advance(group, wave):
        visits[group["id"]].append(wave)
        return group["id"] == "a"

    with ThreadPoolExecutor(2) as pool:
        HarnessPipeline().run(pool, [dict(id=k) for k in visits], advance)
    assert visits == {"a": [0], "b": [0, 1, 2, 3]}


def test_failed_bridge_keeps_verified_parent_without_retry(tmp_path):
    calls = []
    case = [*TASKS[0], 1, 7]

    def collect(name, keys, *args):
        calls.append(name)
        return [
            dict(case=list(k), event_id=str(k), safety_events=["blocked"]) for k in keys
        ]

    engine = NS(
        protocol=NS(interaction_budget=10),
        collect=collect,
        journal=NS(operation=lambda name, req, fn: fn()),
        backend=NS(bridge=lambda req: {"simulation_calls": 0, "ok": True}),
    )
    patch = dict(id="patch", cases=[case])
    result = release.bridge(
        engine, 4, tmp_path, "p", "parent", "new", [patch], {"patch": {"review": {}}}, 0
    )
    assert result == ("parent", [], {"patch": "technical_block"}, 1)
    assert calls == ["r4/policy_bridge/0"]


def synthetic_run(tmp_path, fault=None):
    folder = tmp_path / "round_4"
    calls = []

    def collect(name, cases, policy, harness, split, number, mode="hybrid"):
        calls.append((mode, len(cases)))
        rows = [
            make_row(k, mode, i % 2 == int(mode == "hybrid"), mode)
            for i, k in enumerate(cases)
        ]
        if mode == "hybrid":
            if fault == "duplicate":
                rows[-1] = rows[0]
            if fault == "missing":
                rows.pop()
            if fault == "invalid":
                rows[1]["valid"] = False
            if fault == "reuse":
                rows[0]["event_id"] = digest(["standalone", cases[0]])
        return rows

    engine = NS(
        protocol=NS(rounds=4, seed=7),
        first_round=4,
        v42=True,
        experiment="trial",
        root=tmp_path,
        initial_policy="old",
        initial_harness="base",
        binding={},
        journal=NS(owner=nullcontext),
        backend=NS(preflight=lambda b: None),
        collect=collect,
    )
    bridge = {"checks": []}
    rel = dict(
        round=4,
        policy="policy",
        harness="h",
        parent_policy="old",
        parent="base",
        selected=[],
        bridge_hash=digest(bridge),
        evaluation_protocol=checkpoint.PROTOCOL,
    )
    freeze(folder / "policy_bridge.json", bridge)
    freeze(folder / "release.json", rel)
    freeze(folder / "complete.json", dict(rel, release_hash=digest(rel)))
    freeze(folder / "report_plan.json", release.report_plan(engine, rel))
    return engine, calls


def test_complete_report_counts_losses_and_is_idempotent(tmp_path):
    engine, calls = synthetic_run(tmp_path)
    (result,) = release.run_reports(engine, 4)
    assert result["s1"] == result["hybrid"] == [400, 800]
    assert len(result["paired"]["losses"]) == len(result["paired"]["wins"]) == 400
    assert release.run_reports(engine, 4) == [result]
    assert calls == [("standalone", 800), ("hybrid", 800)]
    path = tmp_path / "round_4/report_complete.json"
    altered = read(path)
    altered["hybrid"][0] += 1
    path.write_text(json.dumps(altered), encoding="utf8")
    with pytest.raises(ValueError, match="sealed"):
        release.run_reports(engine, 4)
    assert len(calls) == 2


@pytest.mark.parametrize("fault", ["duplicate", "missing", "invalid", "reuse"])
def test_no_partial_or_reused_evidence(tmp_path, fault):
    engine, calls = synthetic_run(tmp_path, fault)
    with pytest.raises(ValueError, match="report"):
        release.run_reports(engine, 4)
    assert not (tmp_path / "round_4/report_complete.json").exists()
    assert len(calls) == 2


def test_incompatible_interaction_is_skipped(tmp_path, monkeypatch):
    from evoreflex.evolve.v42 import integration

    monkeypatch.setattr(integration, "conflict", lambda a, b: None)
    monkeypatch.setattr(integration, "interaction_risks", lambda patches: True)
    key = [*TASKS[0], 1, 7]
    patches = [dict(id=pid, cases=[key]) for pid in ("a", "b")]
    records = {pid: dict(review={"losses": [], "grade": "A"}) for pid in ("a", "b")}
    rows = {pid: [dict(case=key, condition={"route": "code"})] for pid in ("a", "b")}
    engine = NS(
        protocol=NS(interaction_budget=10),
        backend=NS(materialize=lambda parent, bundle, folder: "harness"),
    )
    _, bundle, checks, cost = integration.integrate(
        engine, 4, tmp_path, {}, patches, records, rows, [], "policy", "base"
    )
    assert bundle == patches[:1] and checks == [] and cost == 0
    assert (
        read(tmp_path / "merge.json")["deferred"]["b"]["reason"]
        == "incompatible_execution_route"
    )
