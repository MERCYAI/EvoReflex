"""V4 development review. A repeated rollout never adds a new initial state.

Developer-only raw pairs stay outside the episode store, HGI, S1 and release.
The original contribution and all of its training links retain their identities.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from ..v3.contracts import digest, freeze, paired, read, validate_case
from ..v3.observations import behavior_changed, blocked, credit_indices
from ..v3.patches import V4_REQUIRED


def observe(pid, parent, child):
    """Measure what can be grounded in actual execution, including failed episodes."""
    triggered = pid in child.get("triggered_patches", ())
    changed = triggered and behavior_changed(pid, parent, child)
    old = parent.get("actions", [])
    verified = [a for j, a in enumerate(child.get("actions", []))
                if changed and pid in a["patches"] and a.get("progress_eligible")
                and (j >= len(old) or a["hash"] != old[j]["hash"])]
    win = child["success"] and not parent["success"]
    loss = parent["success"] and not child["success"]
    credit = credit_indices(pid, parent, child) if win and changed else []
    costs = {}
    for field in ("env_steps", "api_calls"):
        a, b = (r.get("costs", {}).get(field) if field == "api_calls" else r.get(field)
                for r in (parent, child))
        if type(a) is int and type(b) is int:
            costs[field] = b - a
    # Operations are observable intermediate signals, not oracle subgoal labels.
    ops = {a["op"] for a in verified if a.get("op")}
    before = {a["op"] for a in old if a.get("progress_eligible") and a.get("op")}
    return dict(case=child["case"], parent=parent["event_id"], child=child["event_id"],
                parent_success=parent["success"], child_success=child["success"],
                win=win, loss=loss, changed_loss=changed and loss, direct=bool(credit),
                triggered=triggered, shown=pid in child.get("guidance_patches", ()),
                changed=changed, progress=bool(verified), verified_ops=sorted(ops),
                new_ops=sorted(ops - before), tool_indices=[a["index"] for a in verified],
                recovery=any(a.get("verified_recovery") for a in verified),
                cost_delta=costs, pair_costs={name: sum(r.get("costs", {}).get(name, 0) for r in (parent, child))
                                             for name in ("api_calls", "input_tokens", "output_tokens", "seconds")},
                blocked=blocked(parent) or blocked(child))


def priority(row, target):
    if target and row["progress"] and not row["direct"]:
        # Prefer a new verified operation or a recovery over repeated familiar motion.
        return 0 if row["new_ops"] or row["recovery"] else 1
    if row["loss"] or row["direct"]:
        return 2
    if target and (row["changed"] or row["triggered"]):
        return 3
    return None


def unstable(rows):
    """Spend a second block only if paired outcomes or execution evidence changed."""
    return len({(r["parent_success"], r["child_success"], r["direct"], r["progress"],
                 r["changed"]) for r in rows}) > 1


def summarize(cases, targets, initial_tag, *, deferred):
    """One strict majority per original state. Never select the best repetition."""
    totals, costs, measured, retest_costs = Counter(), Counter(), Counter(), Counter()
    repairs, direct, losses, related, progress, mixed = [], [], [], [], [], []
    for key, rows in sorted(cases.items()):
        if len(rows) not in (1, 3, 5) and not rows[-1]["blocked"]:
            raise ValueError("Incomplete paired retest block")
        for r in rows[1:]:
            retest_costs.update(r["pair_costs"])
        for r in rows:
            for name in ("win", "loss", "direct", "changed_loss", "changed", "triggered", "shown",
                         "progress", "recovery", "blocked", "parent_success", "child_success"):
                totals[name] += int(r[name])
            costs.update(r["cost_delta"])
            measured.update(r["cost_delta"].keys())
        majority = lambda field: sum(r[field] for r in rows) * 2 > len(rows)
        if majority("direct"):
            direct.append(list(key))
            if key in targets:
                repairs.append(list(key))
        if majority("loss"):
            losses.append(list(key))
        if majority("changed_loss"):
            related.append(list(key))
        if key in targets and any(r["progress"] for r in rows):
            progress.append(list(key))
        if unstable(rows):
            mixed.append(list(key))

    # A loss without an associated changed action still counts against system
    # retention. It cannot, on its own, prove a defect in the patch.
    balance = len(direct) - len(related)
    conservative = len(direct) - len(losses)
    if totals["blocked"] or initial_tag == "technical_blocked":
        tag, reason = "technical_blocked", "blocked_pair"
    elif initial_tag == "scope_unverified":
        tag, reason = "scope_unverified", "insufficient_control_scope"
    elif len(direct) == 1 and len(cases[tuple(direct[0])]) == 1 and deferred:
        # Budget starvation is not corroboration. Keep a one-off repair
        # available to the exploratory merger but not as regular support.
        tag, reason = ("diagnosis_pending" if repairs else "potential"), "unreplicated_gain"
    elif direct and (balance > 0 or (balance == 0 and repairs)) and conservative >= 0:
        tag, reason = "development_supported", "direct_evidence"
    elif repairs:
        tag, reason = "diagnosis_pending", "repair_with_regression"
    elif progress or totals["direct"]:
        tag, reason = "potential", "local_progress" if progress else "unstable_gain"
    elif not totals["triggered"]:
        tag, reason = "archived", "check_selection_and_trigger"
    elif not totals["changed"]:
        tag, reason = "archived", "check_skill_invocation"
    else:
        tag, reason = "archived", "no_verified_progress"
    return dict(tag=tag, reason=reason, initial_tag=initial_tag, original_cases=len(cases),
                pairs=sum(map(len, cases.values())), observed=dict(totals),
                direct=direct, repairs=repairs, losses=losses, changed_losses=related,
                progress=progress, unstable=mixed, deferred=deferred,
                changed_path_balance=balance, conservative_balance=conservative,
                cost_delta=dict(costs), cost_pairs=dict(measured),
                retest_costs=dict(retest_costs), causal_claim=False)


def _trial(engine, number, pid, case, old, new, index, observer=observe, *, dispatch_arms=None):
    # Same initial-state index; different seeds for repetitions, identical within each pair.
    seed = (case[3] + 1 + int(digest([number, pid, case])[:7], 16) + index) % (2**31)
    key = [*case[:3], seed]
    validate_case(key, "development")
    root = f"r{number}/retest/{pid}/{digest(case)}/{index}"
    arms = {"parent": old, "candidate": new}
    order = list(arms) if index % 2 == 0 else list(reversed(arms))
    def execute(role):
        c = arms[role]["condition"]
        row, = engine.collect(root + "/" + role, [key], c["policy"], c["harness"],
                              "retest", number, route=c["route"], retest_start=c["start_mode"])
        if row["condition"] != c or row["instruction"] != old["instruction"]:
            raise ValueError("Retest changed the original execution condition or instruction")
        return row

    def finish(results):
        paired([results["parent"]], [results["candidate"]], [key])
        return observer(pid, results["parent"], results["candidate"])

    if dispatch_arms is not None:
        return dispatch_arms(order, execute, finish)
    return finish({role: execute(role) for role in order}) | {"order": order}


def review_wave(engine, number, directory, wave, batch, available):
    """Issue deterministic two-pair blocks after the whole wave has completed.

    The same plans and journal names must be generated after an interruption,
    regardless of worker completion order. Each tuple holds one patch version.
    """
    folder = directory / "retests"
    cases, arms, targets, requests = {}, {}, {}, {}
    for pid, (group, baseline, current, record) in sorted(batch.items()):
        old, new = paired(baseline, current, group["cases"])
        targets[pid] = set(map(tuple, group["original_failures"]))
        cases[pid] = {k: [observe(pid, old[k], new[k])] for k in sorted(old)}
        if record["tag"] in {"technical_blocked", "scope_unverified"} or any(
                v[0]["blocked"] for v in cases[pid].values()):
            continue
        for k, values in cases[pid].items():
            p = priority(values[0], k in targets[pid])
            if p is not None:
                arms[pid, k] = old[k], new[k]
                requests[pid, k] = p

    used = 0
    deferred = {pid: [] for pid in batch}
    for block in range(2):
        # Spread the first block across patches before spending more on a single patch.
        rank, ordered = Counter(), []
        for pid, k in sorted(requests, key=lambda x: (requests[x], digest([number, x]))):
            ordered.append((rank[pid], requests[pid, k], digest([number, pid, k]), pid, k))
            rank[pid] += 1
        slots = (available - used) // 4
        if block == 0 and len(ordered) > slots:
            slots -= slots // 4  # Preserve room to resolve mixed repeats.
        chosen = [(pid, k) for _, _, _, pid, k in sorted(ordered)[:slots]]
        for pid, k in sorted(set(requests) - set(chosen)):
            deferred[pid].append(dict(case=list(k), additional_pairs=2, block=block))
        freeze(folder / f"wave_{wave}_block_{block}.json",
               dict(selected=chosen, available=available-used, requests=len(requests)))
        if not chosen:
            break

        # Concurrency across patches only. Stop dispatching a patch at its first
        # blocked pair, including its other scheduled initial states.
        by_patch = {}
        for pid, key in chosen:
            by_patch.setdefault(pid, []).append(key)

        def run(pid):
            count = 0
            for key in by_patch[pid]:
                for i in (block * 2, block * 2 + 1):
                    result = _trial(engine, number, pid, key, *arms[pid, key], i)
                    cases[pid][key].append(result)
                    count += 2
                    if result["blocked"]:
                        return count
            return count

        with ThreadPoolExecutor(max_workers=engine.protocol.max_concurrency) as pool:
            used += sum(pool.map(run, by_patch))
        requests = {(p, k): 0 for p, k in chosen if unstable(cases[p][k])
                    and not any(r["blocked"] for rows in cases[p].values() for r in rows)}
    for pid, (_, _, _, record) in sorted(batch.items()):
        review = summarize(cases[pid], targets[pid], record["tag"], deferred=deferred[pid])
        freeze(folder / (pid + ".json"), dict(patch_hash=record["patch_hash"], review=review,
               cases=[dict(original=list(k), observations=v) for k, v in cases[pid].items()]))
        record.update(tag=review["tag"], review=review, state=review["tag"])
        freeze(directory / "contributions" / (pid + ".json"), record)
    return used


def history(root, round_number, group, route):
    """Only a previous completed round may supply hypotheses, never current outcomes."""
    if round_number == 1:
        return []
    previous = root / f"round_{round_number - 1}"
    if not (previous / "complete.json").exists():
        raise ValueError("Potential history requires a completed preceding round")
    candidates = read(previous / "potential_pool.json")
    return [r for r in candidates if r["mechanism"] == group["mechanism_key"]
            and r["scope"] == group["scope"] and r["route"] == route][:2]


def save_pool(root, number, directory, groups, patches, records):
    """Keep the latest unpromoted hypotheses, without inheriting a previous score."""
    previous = read(root / f"round_{number-1}" / "potential_pool.json") if number > 1 else []
    mechanisms = {g["id"]: g["mechanism_key"] for g in groups}
    pool = []
    for pid, patch in sorted(patches.items()):
        record = records[pid]
        if record["tag"] != "potential":
            continue
        pool.append(dict(round=number, patch_id=pid, patch_hash=patch["hash"],
                         mechanism=mechanisms[patch["group_id"]], scope=patch["scope"],
                         route=patch["capability_route"], reason=record["review"]["reason"],
                         policy=record["base_condition"]["policy"], parent=record["base_condition"]["harness"],
                         progress_events=record["observable_progress_refs"],
                         evidence_file=f"round_{number}/retests/{pid}.json",
                         proposal={k: patch[k] for k in sorted(V4_REQUIRED) if k != "evidence_refs"}))
    seen = set()
    kept = []
    for row in pool + previous:
        key = digest([row["mechanism"], row["scope"], row["route"], row["proposal"]])
        if key not in seen:
            seen.add(key)
            kept.append(row)
    freeze(directory / "potential_pool.json", kept)
    return len(kept)
