"""Task-level execution memory. Inherit recommendations, updating statistics only from balanced Discovery."""

from collections import Counter, defaultdict
from pathlib import Path

from ..v3.contracts import TASKS, digest, file_hash, freeze, read, validate_case
from ..v42.routing import checked_profile, key, profile

from . import inheritance, setting

VERSION = "m_v43_inherited_v2"
ONLY, FIRST, HYBRID = "s1_only", "s1_first", "hybrid"
RULE = dict(
    decay=0.7,
    old_policy=0.5,
    other_controller=0.8,
    other_patches=0.8,
    inherit=True,
    recent_rounds=2,
    latest_for_autonomy=2,
    only_wins=4,
    first_wins=3,
)


def enabled(engine, number):
    cfg = getattr(getattr(engine, "backend", None), "config", {})
    return (
        number >= 4
        and bool(setting(cfg, "coverage_sampling"))
        and not setting(cfg, "coverage_study")
        and getattr(engine.protocol, "r2_upgrade", False)
    )


def _patches(registry, identity):
    import yaml

    info = read(Path(registry) / (identity + ".json"))
    path = Path(info["path"])
    if not path.exists() and path.name == "harness_c0.yaml":
        path = Path(__file__).resolve().parents[3] / "configs" / path.name
    if file_hash(path) != info["sha256"]:
        raise ValueError("Changed Discovery harness")
    return yaml.safe_load(path.read_bytes()).get("v3_patches") or []


def _scoped(patches, task, arm):
    return [
        digest(p)
        for p in patches
        if p["capability_route"] == "code_policy"
        and list(task) in p["scope"]
        and p["trigger"].get("start_mode", arm) == arm
    ]


def native(row):
    """No extension or post-budget call is credited to the original decision."""
    a = row["condition"]["start_mode"]
    prefix = row.get("s1_first_result")
    calls = row["costs"]["api_calls"]
    ok = row["success"]
    if prefix is not None:
        if a != FIRST or prefix["prefix_steps"] > prefix["native_budget"]:
            raise ValueError("Invalid S1 prefix")
        ok = prefix["native_success"]
        if ok and (prefix["recovery_started"] or calls or not row["success"]):
            raise ValueError("Not an independent native success")
        calls = 0
    unsafe = bool(row["skill_errors"] or row["safety_events"])
    success = bool(ok and not unsafe)
    solo = bool(
        a == FIRST
        and success
        and calls == 0
        and row["actions"]
        and all(t["op"] == "vla_act" for t in row["actions"])
    )
    return success, solo, calls, unsafe


def _stats(rows):
    n = len(rows)
    mass = sum(x[0] for x in rows)

    def post(index):
        return (1 + sum(x[0] * x[index] for x in rows)) / (2 + mass)

    return dict(
        n=n,
        successes=sum(r[1] for r in rows),
        autonomous=sum(r[2] for r in rows),
        p_success=post(1),
        p_autonomous=post(2),
        weighted_calls=sum(r[0] * r[3] for r in rows) / mass,
    )


def build(events, number, policy, harness, registry, *, prior, patches=None):
    """Build one task card per task, binding the evidence, policy and released harness."""
    inheritance.valid(prior, number)
    cache = {} if patches is None else dict(patches)
    if harness not in cache:
        cache[harness] = _patches(registry, harness)
    groups = defaultdict(list)
    counts, seen, ids = Counter(), set(), set()
    evidence = []
    for event in sorted(events, key=lambda v: (v["round"], v["row"]["event_id"])):
        row, i = event["row"], event["round"]
        c, case, eid = row["condition"], row["case"], row["event_id"]
        arm, task = c["start_mode"], key(case)
        validate_case(case, "discovery")
        if (
            event["split"] != "discovery"
            or row["source_split"] != "discovery"
            or not 1 <= i <= number
            or not row["valid"]
            or case[2] not in range(10)
            or c["mode"] != "hybrid"
            or c["route"] != "code_policy"
            or arm not in (FIRST, HYBRID)
            or (i, *case[:3]) in seen
            or eid in ids
        ):
            raise ValueError("Invalid, duplicate or non-Discovery evidence")
        seen.add((i, *case[:3]))
        ids.add(eid)
        counts[i, task, arm] += 1
        if c["harness"] not in cache:
            root = Path(row["episode_file"]).parents[4]
            cache[c["harness"]] = _patches(root / "artifacts/harnesses", c["harness"])
        old = _scoped(cache[c["harness"]], case[:2], arm)
        new = _scoped(cache[harness], case[:2], arm)
        w = RULE["decay"] ** (number - i)
        if c["policy"] != policy:
            w *= RULE["old_policy"]
        if not row.get("route_id") or (arm == FIRST and not row.get("s1_first_result")):
            w *= RULE["other_controller"]
        if old != new:
            w *= RULE["other_patches"]
        groups[task].append((i, row, (w, *native(row))))
        evidence.append((i, eid, row["source_hash"], tuple(case), arm))
    if len(events) != number * len(TASKS) * 4 or any(
        counts[i, key(t), a] != 2
        for i in range(1, number + 1)
        for t in TASKS
        for a in (FIRST, HYBRID)
    ):
        raise ValueError("M requires two Discovery cases per task, arm and round")
    m = dict(
        meta=dict(
            version=VERSION,
            round=number,
            policy=policy,
            harness=harness,
            n=len(events),
            split="discovery",
            evidence=digest(evidence),
            rules=dict(RULE),
            prior_id=prior["prior_id"],
            prior_round=prior["round"],
            prior_source=prior["source"],
            origin=prior["origin"],
            independent_test=False,
        ),
        M_task={},
        M_ability={},
        M_stage={},
        M_failure={},
    )
    for task, items in sorted(groups.items()):
        abilities = {
            a: _stats([v for _, r, v in items if r["condition"]["start_mode"] == a])
            for a in (FIRST, HYBRID)
        }
        rounds = {
            i: dict(round=i, solo=0, hybrid=0, unsafe=0) for i in range(1, number + 1)
        }
        failures, stages = Counter(), Counter()
        for i, row, (_, ok, solo, calls, unsafe) in items:
            a = row["condition"]["start_mode"]
            rounds[i]["solo"] += int(solo)
            rounds[i]["hybrid"] += int(ok and a == HYBRID)
            rounds[i]["unsafe"] += int(unsafe)
            if not ok:
                reason = (
                    "native_timeout"
                    if (row.get("s1_first_result") or {}).get("recovery_started")
                    else row["exit_reason"]
                )
                failures[a + "/" + str(reason)] += 1
            for label, value in (row.get("execution_stages") or {}).items():
                if isinstance(value, int):
                    stages[a + "/" + label] += value
        recent = list(rounds.values())[-RULE["recent_rounds"] :]
        previous = prior["tasks"][task]
        mode, reason = inheritance.adjust(
            previous, abilities[FIRST], abilities[HYBRID], recent
        )
        m["M_task"][task] = dict(
            goal=items[-1][1]["instruction"],
            previous_start=previous,
            proposed_start=mode,
            reason=reason,
            ability_ref=task,
            recent=recent,
        )
        m["M_ability"][task] = abilities
        m["M_stage"][task] = dict(stages)
        m["M_failure"][task] = dict(failures)
    m["meta"]["counts"] = dict(
        Counter(v["proposed_start"] for v in m["M_task"].values())
    )
    m["meta"]["transitions"] = dict(
        Counter(
            v["previous_start"] + "->" + v["proposed_start"]
            for v in m["M_task"].values()
        )
    )
    return m


def publish(engine, folder, number, policy, harness, events):
    prior = inheritance.for_run(engine.backend.config, engine.root, number)
    freeze(folder / "M_prior.json", prior)
    m = build(
        events,
        number,
        policy,
        harness,
        engine.root / "artifacts/harnesses",
        prior=prior,
    )
    freeze(folder / "M_next.json", m)
    route = profile(events, number, policy)
    route.pop("profile_id")
    route.update(memory_version=VERSION, memory_id=digest(m), harness=harness)
    for task, item in route["tasks"].items():
        card = m["M_task"][task]
        item.update(start=card["proposed_start"], reason=card["reason"])
    return dict(route, profile_id=digest(route))


def verify(folder, route, release, receipt):
    m = read(folder / "M_next.json")
    meta = m["meta"]
    prior = inheritance.valid(read(folder / "M_prior.json"), release["round"])
    if (
        prior["prior_id"] != meta["prior_id"]
        or prior["origin"] != meta["origin"]
        or meta["independent_test"] is not False
        or (
            "parent_policy" in release
            and (release["parent_policy"], release["parent"])
            != (prior["policy"], prior["harness"])
        )
    ):
        raise ValueError("Invalid M continuity")
    if (
        route.get("memory_version") != VERSION
        or meta["version"] != VERSION
        or meta["rules"] != RULE
        or meta["split"] != "discovery"
        or any(
            meta[k] != release[k] or route[k] != release[k]
            for k in ("round", "policy", "harness")
        )
        or not (digest(m) == route["memory_id"] == receipt["memory_id"])
        or set(m["M_task"]) != {key(t) for t in TASKS}
        or set(route["tasks"]) != set(m["M_task"])
    ):
        raise ValueError("Unbound M profile")
    for k, card in m["M_task"].items():
        a = m["M_ability"][k]
        if (
            card["previous_start"] != prior["tasks"][k]
            or card["recent"][-1]["round"] != release["round"]
        ):
            raise ValueError("Changed parent decision or stale round")
        decision = inheritance.adjust(
            prior["tasks"][k], a[FIRST], a[HYBRID], card["recent"]
        )
        if decision != (card["proposed_start"], card["reason"]) or decision != (
            route["tasks"][k]["start"],
            route["tasks"][k]["reason"],
        ):
            raise ValueError("M decision mismatch")


def report_profile(engine, number, policy, harness):
    folder = engine.root / f"round_{number}"
    route = checked_profile(folder, "route_next.json", number, policy)
    done = read(folder / "complete.json")
    if (
        route.get("memory_version") != VERSION
        or route.get("harness") != harness
        or route["profile_id"] != done["execution_profile"]
        or route["memory_id"] != done["memory_id"]
        or read(folder / "report_plan.json")["hybrid_start"] != VERSION
    ):
        raise ValueError("Report requires the released M profile")
    return route


def choice(route, case):
    validate_case(case, "report")
    start = route["tasks"][key(case)]["start"]
    mode = HYBRID if route.get("retrospective") and start == "s2_first" else start
    if mode not in (ONLY, FIRST, HYBRID):
        raise ValueError("Unknown task recommendation")
    return dict(
        strategy=mode,
        proposed=start,
        version=route["memory_version"],
        profile_id=route["profile_id"],
        memory_id=route["memory_id"],
        harness=route["harness"],
        arm="hybrid",
    )


def audit_episode(request, row, trace):
    control = request["memory"]
    mode = control["strategy"]
    if request["split"] != "report":
        raise ValueError("M dispatch outside report")
    if mode == ONLY:
        proof = [x for x in trace if x.get("kind") == "s1_only"]
        if (
            row["condition"]["mode"] != "standalone"
            or row["costs"]["api_calls"]
            or row["triggered_patches"]
            or len(proof) != 1
            or row["env_steps"] > proof[0]["budget"]
            or any(x.get("kind") not in ("s1_only", "safety_violation") for x in trace)
        ):
            raise ValueError("Invalid S1-only rollout")
        effective = ONLY
    else:
        proof = [x for x in trace if x.get("kind") == "execution_routing"]
        if (
            mode not in (FIRST, HYBRID)
            or len(proof) != 1
            or proof[0]["proposed"] != control["proposed"]
            or proof[0]["profile_id"] != control["profile_id"]
            or not proof[0]["adaptive"]
        ):
            raise ValueError("M route receipt mismatch")
        effective = proof[0]["effective"]
    row.update(
        memory=dict(control, effective=effective), route_id=control["profile_id"]
    )


def totals(rows):
    values = defaultdict(Counter)
    for r in rows:
        item = r["memory"]
        c = values[item["strategy"]]
        c["cases"] += 1
        c["successes"] += int(r["success"])
        c["s2_cases"] += int(r["costs"]["api_calls"] > 0)
        c["s2_calls"] += r["costs"]["api_calls"]
        c["overrides"] += int(item["effective"] != item["strategy"])
    return {k: dict(v) for k, v in values.items()}
