"""Reconstruct retrospective R3 recommendations from matched report cases.

Only the recommended strategy per task is inherited. These comparisons use
report outcomes, so they cannot serve as an independent evaluation.
"""

from collections import Counter
from copy import deepcopy
from pathlib import Path

from ..v3.contracts import TASKS, digest, freeze, read, validate_case
from ..v42.routing import checked_profile, key
from .memory import ONLY, FIRST, HYBRID

VERSION = "r3_task10_revised_v1"
OPERATION = "r3/report_hybrid_m"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def decide(first, second, system, old):
    """Compare success counts over identical initial states. Ties preserve the prior."""
    if min(first, second) > system:
        return ONLY, "both_s1_runs_ahead"
    if max(first, second) > system:
        return FIRST, "one_s1_run_ahead"
    return old, "unchanged"


def _match_cases(plan, initial, result, rows, pair, trials):
    """Index unique, valid outcomes in the order specified by the report plan."""
    from ..v42.release import report_cases

    seed = result["seed"]
    require(type(seed) is int and seed == pair["seed"], "Mismatched report seeds")
    expected = report_cases(seed)
    data = {tuple(r["case"]): r for r in rows}
    s1 = {tuple(r["case"]): r for r in trials}
    require(
        digest(expected) == plan["cases_hash"]
        and len(rows) == len(trials) == len(expected)
        and data.keys() == s1.keys() == set(map(tuple, expected)),
        "Expected one paired observation per planned report case",
    )
    by_task = {t: [] for t in TASKS}
    for c in map(tuple, expected):
        r = data[c]
        validate_case(r["case"], "report")
        validate_case(s1[c]["case"], "report")
        require(
            r["valid"] is True
            and r["source_split"] == "report"
            and r["condition"]["mode"] == "hybrid"
            and r["condition"]["policy"] == plan["policy"]
            and r["condition"]["harness"] == plan["harness"]
            and r["route_id"] == initial["profile_id"]
            and r["instruction"] == s1[c]["instruction"]
            and all(
                type(row["success"]) is bool
                for row in (r, s1[c]["first"], s1[c]["second"])
            ),
            "Mismatched R3 case",
        )
        by_task[c[:2]].append(c)
    wins = sum(r["success"] for r in rows)
    require(
        result.get("total", len(rows)) == len(rows)
        and result.get("successes", wins) == wins,
        "Hybrid summary disagrees with its cases",
    )
    return by_task, data, s1


def build(folder, hybrid_dir, paired_dir, deployment):
    """Freeze M_revised and route_next_revised alongside a completed R3 release.

    The hybrid report supplies result.json and rows.json. The paired S1
    report supplies result.json, paired_cases.json and task_groups.json.
    The deployment JSON binds the two policy identifiers to one checkpoint.
    """
    folder, h, b = map(Path, (folder, hybrid_dir, paired_dir))
    dep = read(deployment)
    release = read(folder / "release.json")
    complete = read(folder / "complete.json")
    plan = read(folder / "report_plan.json")
    initial = checked_profile(folder, "route_next.json", 3, release["policy"])
    result, rows = read(h / "result.json"), read(h / "rows.json")
    pair, trials = read(b / "result.json"), read(b / "paired_cases.json")
    groups = read(b / "task_groups.json")
    require(
        initial["profile_id"] == complete["execution_profile"]
        and digest(release) == complete["release_hash"] == plan["release_hash"]
        and digest(rows) == result["rows"]
        and digest(trials) == pair["paired_cases_hash"]
        and digest(groups) == pair["task_groups_hash"]
        and result["plan"] == digest(plan),
        "Changed R3 evidence",
    )
    require(
        dep["policy"] == result["policy"] == release["policy"] == plan["policy"]
        and result["round"] == release["round"] == plan["round"] == 3
        and result["harness"] == release["harness"] == plan["harness"]
        and pair["policy"] == dep["standalone_policy"]
        and dep["source"] == pair["checkpoint"]
        and dep["weights_hash"] == pair["weights_hash"]
        and type(dep["selected_step"]) is int
        and dep["selected_step"] == pair["checkpoint_step"] > 0
        and result["mode"] == "hybrid"
        and pair["mode"] == "standalone",
        "Wrong R3 version",
    )
    require(
        len(groups) == len(TASKS)
        and {(g["suite"], g["task_id"]) for g in groups} == set(TASKS)
        and set(initial["tasks"]) == {key(t) for t in TASKS},
        "Incomplete R3 task coverage",
    )
    by_task, data, s1 = _match_cases(plan, initial, result, rows, pair, trials)
    tasks, stats, route = {}, {}, deepcopy(initial)
    for g in groups:
        k = (g["suite"], g["task_id"])
        keys = by_task[k]
        t = key(k)
        old = initial["tasks"][t]["start"]
        first, second = (
            sum(s1[c][a]["success"] for c in keys) for a in ("first", "second")
        )
        system = sum(data[c]["success"] for c in keys)
        require(
            (first, second, max(first, second), len(keys))
            == (g["first_successes"], g["second_successes"], g["successes"], g["total"])
            and all(s1[c]["chosen_run"] == g["chosen_run"] for c in keys),
            "Wrong task-level selection",
        )
        start, reason = decide(first, second, system, old)
        tasks[t] = dict(
            goal=data[keys[0]]["instruction"],
            original_start=old,
            proposed_start=start,
            strategy=HYBRID if start == "s2_first" else start,
            reason=reason,
            ability_ref=t,
        )
        stats[t] = dict(first=first, second=second, hybrid=system, total=len(keys))
        route["tasks"][t]["start"] = start
    reasons = Counter(v["reason"] for v in tasks.values())
    meta = dict(
        version=VERSION,
        round=3,
        selected_step=dep["selected_step"],
        retrospective=True,
        independent_test=False,
        discovery_input=False,
        operation=OPERATION,
        policy=release["policy"],
        harness=release["harness"],
        comparison_counts=dict(reasons),
        counts=dict(Counter(v["strategy"] for v in tasks.values())),
        original_profile=initial["profile_id"],
        source_hybrid=result["rows"],
        paired_s1=pair["paired_cases_hash"],
        release_hash=digest(release),
    )
    m = dict(meta=meta, M_task=tasks, comparison=stats)
    route.pop("profile_id")
    route.update(
        memory_version=VERSION,
        memory_id=digest(m),
        harness=release["harness"],
        parent_profile=initial["profile_id"],
        retrospective=True,
    )
    route["profile_id"] = digest(route)
    freeze(folder / "M_revised.json", m)
    freeze(folder / "route_next_revised.json", route)
    check = load(folder, dep["policy"], release["harness"])
    require(check == route, "Could not verify revised recommendations")
    return m


def load(folder, policy, harness):
    """Verify the frozen profile and recompute each decision from its counts."""
    folder = Path(folder)
    prev = checked_profile(folder, "route_next.json", 3, policy)
    revised = checked_profile(folder, "route_next_revised.json", 3, policy)
    m = read(folder / "M_revised.json")
    meta = m["meta"]
    require(
        meta["version"] == revised["memory_version"] == VERSION
        and meta["round"] == 3
        and meta["operation"] == OPERATION
        and meta["discovery_input"] is False
        and meta["retrospective"] is True
        and meta["independent_test"] is False
        and meta["release_hash"] == digest(read(folder / "release.json"))
        and meta["harness"] == revised["harness"] == harness
        and meta["policy"] == policy
        and meta["original_profile"] == prev["profile_id"] == revised["parent_profile"]
        and revised["memory_id"] == digest(m)
        and m["M_task"].keys()
        == prev["tasks"].keys()
        == revised["tasks"].keys()
        == m["comparison"].keys()
        == {key(t) for t in TASKS},
        "Incompatible R3 recommendation revision",
    )
    for k, old in prev["tasks"].items():
        a = m["comparison"][k]
        require(
            a["total"] == 10
            and all(
                type(a[arm]) is int and 0 <= a[arm] <= a["total"]
                for arm in ("first", "second", "hybrid")
            ),
            "Invalid R3 task counts",
        )
        mode, why = decide(a["first"], a["second"], a["hybrid"], old["start"])
        require(
            revised["tasks"][k] == dict(old, start=mode)
            and m["M_task"][k]["original_start"] == old["start"]
            and m["M_task"][k]["strategy"] == (HYBRID if mode == "s2_first" else mode)
            and (mode, why)
            == (m["M_task"][k]["proposed_start"], m["M_task"][k]["reason"]),
            "R3 task routing drift",
        )
    require(
        meta["comparison_counts"]
        == dict(Counter(v["reason"] for v in m["M_task"].values()))
        and meta["counts"]
        == dict(Counter(v["strategy"] for v in m["M_task"].values())),
        "Invalid R3 recommendation summary",
    )
    return revised
