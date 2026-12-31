"""One release policy for every round. Held-out outcomes are never inputs."""

from collections import Counter

from ..v3.contracts import TASKS, condition, digest, freeze, read
from ..v3.observations import blocked
from ..v3.reporting import snapshot
from ..v4.metrics import metrics, report
from ..v41.attribution import bridge_ok
from ..v41.reporting import elapsed, paired_report, save_yield, seal
from .integration import bridge_keys
from .checkpoint import PROTOCOL
from ..adaptation import memory
from ..adaptation.inheritance import ORIGIN


def bridge(engine, number, directory, policy, parent, draft, selected, records, used):
    limit = engine.protocol.interaction_budget
    dropped, checks = {}, []
    if selected:
        keys = sorted(set().union(*(bridge_keys(p, records) for p in selected)))
        if not keys or used + len(keys) > limit:
            raise ValueError("Unreserved V4.2 bridge")
        request = dict(parent=parent, draft=draft, patches=selected,
                       policy=policy, remaining_K=limit - used)
        warm = engine.journal.operation(
            f"r{number}/bridge/0", request, lambda: engine.backend.bridge(request)
        )
        if warm.get("simulation_calls") != 0 or warm.get("policy", policy) != policy:
            raise ValueError("Bridge warmup cannot substitute for counted rollouts")
        check = dict(harness=draft, tested=[p["id"] for p in selected], warmup=warm)
        checks.append(check)
        failure = None
        if warm.get("ok") is not True:
            failure = "bundle_load_failed"
        else:
            rows = engine.collect(
                f"r{number}/policy_bridge/0", keys, policy, draft, "bridge", number
            )
            used += len(keys)
            check.update(cases=keys, event_refs=[r["event_id"] for r in rows])
            if sorted(tuple(r["case"]) for r in rows) != [tuple(k) for k in keys]:
                raise ValueError("Incomplete bridge evidence")
            if any(blocked(r) for r in rows):
                failure = "technical_block"
            elif any(not bridge_ok(p, [r for r in rows if tuple(r["case"]) in bridge_keys(p, records)])
                     for p in selected):
                failure = "unverified_handoff"
        # Only the complete tested bundle is eligible. A subset would be unverified.
        if failure:
            dropped = {p["id"]: failure for p in selected}
            selected = []

    keep = draft if selected else parent
    freeze(
        directory / "policy_bridge.json",
        dict(
            policy=policy,
            checks=checks,
            dropped=dropped,
            harness=keep,
            success_gate=False,
            remaining_K=limit - used,
        ),
    )
    return keep, selected, dropped, used


def report_cases(seed):
    return [[*task, initial, seed] for task in TASKS for initial in range(10, 20)]


def report_plan(engine, release):
    return dict(
        round=release["round"],
        policy=release["policy"],
        harness=release["harness"],
        evaluation_protocol=PROTOCOL,
        cases_hash=digest(report_cases(engine.protocol.seed)),
        arms=["standalone", "hybrid"],
        **({"hybrid_start": memory.VERSION if memory.enabled(engine, release["round"]) else "adaptive_v1"}
           if getattr(engine.protocol,"r2_upgrade",False) else {}),
        release_hash=digest(release),
        experiment=engine.experiment,
        blocking=False,
    )


def finish(
    engine,
    directory,
    number,
    policy,
    parent,
    training,
    merged,
    discovery,
    groups,
    patches,
    records,
    outcomes,
    links,
    partial,
):
    if training.get("evaluation_protocol") != PROTOCOL:
        raise ValueError("Expected the final training update")
    new_policy = training["policy"]
    draft, selected, interactions, used = merged
    interaction_cost = used
    keep, retained, dropped, used = bridge(
        engine, number, directory, new_policy, parent, draft, selected, records, used
    )
    bridge_cost = used - interaction_cost
    keys = sorted(
        {tuple(x["case"]) for x in links},
        key=lambda k: digest([engine.protocol.seed, number, k]),
    )
    keys = keys[
        : min(
            engine.protocol.absorption_probes, engine.protocol.interaction_budget - used
        )
    ]
    freeze(directory / "absorption_plan.json", keys)
    probes = (
        engine.collect(
            f"r{number}/absorption",
            keys,
            new_policy,
            keep,
            "absorption",
            number,
            mode="standalone",
        )
        if keys
        else []
    )
    used += len(probes)
    freeze(
        directory / "absorption.json",
        dict(
            n=len(probes),
            successes=sum(r["success"] for r in probes),
            references=[r["event_id"] for r in probes],
            causal_claim=False,
            performance_gate=False,
        ),
    )

    merge = (
        read(directory / "merge.json") if (directory / "merge.json").exists() else {}
    )
    ids = [p["id"] for p in retained]
    release = dict(
        round=number,
        evaluation_protocol=PROTOCOL,
        rule=engine.protocol.release_mode,
        parent_policy=policy,
        policy=new_policy,
        parent=parent,
        draft=draft,
        harness=keep,
        selected=ids,
        rollback_to=parent,
        removed=dropped,
        deferred=merge.get("deferred", {}),
        patches={
            pid: {
                k: p[k]
                for k in (
                    "hash",
                    "scope",
                    "dependencies",
                    "replaces",
                    "read_set",
                    "write_set",
                )
            }
            for pid, p in patches.items()
        },
        K=dict(
            interaction=interaction_cost, bridge=bridge_cost, absorption=len(probes)
        ),
        interaction_checks=len(interactions),
        bridge_hash=digest(read(directory / "policy_bridge.json")),
    )
    freeze(directory / "release.json", release)
    freeze(directory / "report_plan.json", report_plan(engine, release))
    tiers = {}
    if engine.protocol.tiered:
        for name in ("potential", "avoidance"):
            for item in read(directory / f"{name}_pool.json"):
                if item["round"] == number:
                    tiers[item["patch_id"]] = item["tier"]
    freeze(
        directory / "patch_lifecycle.json",
        {
            key: dict(
                state="released"
                if key in ids
                else "rolled_back"
                if key in dropped
                else "deferred"
                if key in release["deferred"]
                else "avoidance"
                if tiers.get(key) in ("D-", "E")
                else "potential"
                if row["tag"] == "potential"
                else "archived",
                evidence_tag=row["tag"],
                **({"tier": tiers[key]} if key in tiers else {}),
            )
            for key, row in records.items()
        },
    )
    summary = dict(
        round=number,
        policy=new_policy,
        harness=keep,
        selected=ids,
        release_hash=digest(release),
        discovery_n=len(discovery),
        discovery_successes=sum(r["success"] for r in discovery),
        discovery_metrics=metrics(discovery),
        groups=len(groups),
        candidate_versions=len(patches),
        development_executions=engine.screened_executions
        + sum(map(len, outcomes.values())),
        control_executions=read(directory / "parent_controls.json")["count"],
        K_used=used,
        admission_executions=0,
        report_plan="report_plan.json",
        distinct_direct_repairs=len({tuple(link["case"]) for link in links}),
        distinct_progress_cases=len({tuple(link["case"]) for link in partial}),
        replay_plan_hash=digest(read(directory / "training/replay_plan.json")),
        grades=dict(Counter(r["review"]["grade"] for r in records.values())),
        reviews=read(directory / "reviews/summary.json"),
        v42=dict(
            features=engine.protocol.features(),
            screened_out_executions=engine.screened_executions,
        ),
    )
    if engine.protocol.active("C"):
        stages = read(directory / "development_v42.json")
        summary["v42"].update(
            proposal_slots=len(stages["proposals"]),
            **({"skill_probes":stages["skill_probes"]} if "skill_probes" in stages else {}),
            screened_out_versions=sum(
                not v["expanded"] for v in stages["screens"].values()
            ),
            full_versions=len(patches),
        )
    summary["executions"] = (
        len(discovery)
        + summary["development_executions"]
        + summary["control_executions"]
        + summary["v42"].get("skill_probes",{}).get("episodes",0)
        + used
    )
    summary["evaluation_protocol"] = PROTOCOL
    summary["checkpoint_step"] = training["completed_steps"]
    if "hgi" in training:
        summary["hgi"] = {k: v for k, v in training["hgi"].items() if k != "history"}
        summary["executions"] += training["hgi"]["executions"]
    save_yield(directory, discovery, number, training)
    engine.store.complete(
        number, discovery, expected=len(read(directory / "sampling.json")["cases"])
    )
    profile = engine.store.profile(
        "integration", number, condition(new_policy, keep, engine.runtime)
    )
    profile.update(schema="capability_profile_v42")
    if "hgi" in training:
        profile["hgi_history"] = training["hgi"]["history"]
    profile["profile_id"] = digest(
        {k: v for k, v in profile.items() if k != "profile_id"}
    )
    freeze(directory / "profile_next.json", profile)
    if getattr(engine.protocol, "r2_upgrade", False):
        from .routing import profile as routing_profile
        history = engine.store.history(number+1)
        if memory.enabled(engine, number):
            route = memory.publish(engine, directory, number, new_policy, keep, history)
            summary["memory_id"] = route["memory_id"]
            summary["memory_prior"] = read(directory/"M_next.json")["meta"]["prior_id"]
        else:
            route = routing_profile(history, number, new_policy)
        freeze(directory / "route_next.json", route)
        summary["execution_profile"] = route["profile_id"]
        from .routing import checked_profile
        current = checked_profile(directory, "route_development.json", number, policy)
        summary["development_profile"] = current["profile_id"]
    elapsed(directory)
    freeze(directory / "complete.json", summary)
    return summary


def verify_release(engine, number, policy, harness):
    folder = engine.root / f"round_{number}"
    receipt = read(folder / "complete.json")
    release = read(folder / "release.json")
    if (
        release.get("evaluation_protocol") != PROTOCOL
        or receipt.get("evaluation_protocol") != PROTOCOL
        or release["parent_policy"] != policy
        or release["parent"] != harness
        or release["round"] != number
        or receipt["release_hash"] != digest(release)
        or any(
            receipt[k] != release[k] for k in ("round", "policy", "harness", "selected")
        )
        or release["bridge_hash"] != digest(read(folder / "policy_bridge.json"))
        or read(folder / "report_plan.json") != report_plan(engine, release)
    ):
        raise ValueError("Frozen V4.2 release mismatch")
    if getattr(engine.protocol, "r2_upgrade", False):
        from .routing import checked_profile
        current = checked_profile(folder, "route_development.json", number, policy)
        prior = checked_profile(folder, "route_prior.json", number, policy)
        if (current["profile_id"] != receipt.get("development_profile")
                or current["paired"]["prior_id"] != prior["profile_id"]
                or current["plan_hash"] != read(folder / "sampling.json")["plan_hash"]):
            raise ValueError("Changed development routing profile")
        data = read(folder/"route_next.json")
        if memory.enabled(engine, number):
            memory.verify(folder, data, release, receipt)
        if (data["profile_id"]!=receipt.get("execution_profile") or data["policy"]!=release["policy"]
                or digest({k:v for k,v in data.items() if k!="profile_id"})!=data["profile_id"]):
            raise ValueError("Execution profile no longer matches the frozen round")
    return receipt


def _completed_report(folder, number, policy, harness, cases):
    """Reuse a sealed run only when its cases, release and totals still agree."""
    result = read(folder / "report_complete.json")
    rows = read(folder / "sealed_reports.json")
    for arm in ("s1", "hybrid"):
        if ([r["case"] for r in rows[arm]] != cases
                or any(type(r["success"]) is not bool for r in rows[arm])):
            raise ValueError("Invalid sealed report cases")
    counts = paired_report(rows["s1"], rows["hybrid"])
    if (result.get("evaluation_protocol") != PROTOCOL
            or result["round"] != number or result["policy"] != policy
            or result["harness"] != harness or digest(result["paired"]) != digest(counts)
            or result["s1"] != [counts["baseline"], len(cases)]
            or result["hybrid"] != [counts["candidate"], len(cases)]
            or result["sealed_hash"] != digest(rows)
            or result["plan_hash"] != digest(read(folder / "report_plan.json"))):
        raise ValueError("Report does not match the sealed observations")
    return result


def run_reports(engine, number=None):
    """Separate, restartable evaluation command. The training loop never calls this."""
    first = getattr(engine, "first_round", 1)
    if not engine.v42 or (
        number is not None and not first <= number <= engine.protocol.rounds
    ):
        raise ValueError("Choose a valid V4.2 round")
    with engine.journal.owner():
        policy, harness = engine.initial_policy, engine.initial_harness
        targets = []
        for n in range(first, (number or engine.protocol.rounds) + 1):
            folder = engine.root / f"round_{n}"
            if not (folder / "complete.json").is_file():
                if number is not None:
                    raise ValueError("Report requires a completed round")
                break
            receipt = verify_release(engine, n, policy, harness)
            policy, harness = receipt["policy"], receipt["harness"]
            if number is None or n == number:
                targets.append((n, folder, policy, harness))
        if not targets:
            raise ValueError("No completed V4.2 rounds")
        cases = report_cases(engine.protocol.seed)
        results = []
        ready = False
        for n, folder, policy, harness in targets:
            if (folder / "report_complete.json").exists():
                results.append(_completed_report(folder, n, policy, harness, cases))
                continue
            if not ready:
                getattr(engine.backend, "preflight_report", engine.backend.preflight)(engine.binding)
                ready = True
            standalone = engine.collect(
                f"r{n}/report_s1",
                cases,
                policy,
                harness,
                "report",
                n,
                mode="standalone",
            )
            hybrid = engine.collect(
                f"r{n}/report_hybrid", cases, policy, harness, "report", n
            )
            event_ids = set()
            for rows in (standalone, hybrid):
                if ([list(r["case"]) for r in rows] != cases or
                        any(type(r["success"]) is not bool or r.get("valid") is not True
                            or r.get("source_split") != "report" for r in rows)):
                    raise ValueError("Expected one valid outcome for each planned report case")
                event_ids.update(r["event_id"] for r in rows)
            if len(event_ids) != 2 * len(cases):
                raise ValueError("Each report episode must have a distinct event ID")
            comparison = paired_report(standalone, hybrid)
            seal(folder, standalone, hybrid)
            freeze(folder / "report_behavior.json", snapshot(hybrid))
            freeze(folder / "report_metrics.json", report(standalone, hybrid))
            result = dict(
                round=n,
                policy=policy,
                harness=harness,
                evaluation_protocol=PROTOCOL,
                independent_test=False,
                plan_hash=digest(read(folder / "report_plan.json")),
                sealed_hash=digest(read(folder / "sealed_reports.json")),
                executions=2 * len(cases),
                s1=[comparison["baseline"], 800],
                hybrid=[comparison["candidate"], 800],
                paired=comparison,
                causal_claim=False,
            )
            if memory.enabled(engine, n):
                result["memory"] = memory.totals(hybrid)
                result["recommendation_origin"] = ORIGIN
            freeze(folder / "report_complete.json", result)
            results.append(read(folder / "report_complete.json"))
        return results
