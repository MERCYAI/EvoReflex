"""Review each patch using the original paired development outcomes."""
from __future__ import annotations

from collections import Counter

from ..v3.contracts import digest, freeze, paired, read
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


def summarize(cases, targets, initial_tag):
    """Count each original state once."""
    totals, costs, measured = Counter(), Counter(), Counter()
    repairs, direct, losses, related, progress = [], [], [], [], []
    for key, rows in sorted(cases.items()):
        if len(rows) != 1:
            raise ValueError("Expected one observation per case")
        for r in rows:
            for name in ("win", "loss", "direct", "changed_loss", "changed", "triggered", "shown",
                         "progress", "recovery", "blocked", "parent_success", "child_success"):
                totals[name] += int(r[name])
            costs.update(r["cost_delta"])
            measured.update(r["cost_delta"].keys())
        if rows[0]["direct"]:
            direct.append(list(key))
            if key in targets:
                repairs.append(list(key))
        if rows[0]["loss"]:
            losses.append(list(key))
        if rows[0]["changed_loss"]:
            related.append(list(key))
        if key in targets and any(r["progress"] for r in rows):
            progress.append(list(key))

    # A loss without an associated changed action still counts against system
    # retention. It cannot, on its own, prove a defect in the patch.
    balance = len(direct) - len(related)
    conservative = len(direct) - len(losses)
    if totals["blocked"] or initial_tag == "technical_blocked":
        tag, reason = "technical_blocked", "blocked_pair"
    elif initial_tag == "scope_unverified":
        tag, reason = "scope_unverified", "insufficient_control_scope"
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
                progress=progress, unstable=[], deferred=[],
                changed_path_balance=balance, conservative_balance=conservative,
                cost_delta=dict(costs), cost_pairs=dict(measured),
                causal_claim=False)


def review_wave(directory, batch, *, version):
    """Grade saved observations without dispatching additional episodes."""
    if version not in ("v4", "v41", "v42"):
        raise ValueError("Unknown review protocol")
    if version in ("v41", "v42"):
        from ..v41.review import observation
        if version == "v42":
            from ..v42.review import grade
        else:
            from ..v41.review import grade

    for pid, (group, baseline, current, record) in sorted(batch.items()):
        old, new = paired(baseline, current, group["cases"])
        targets = set(map(tuple, group["original_failures"]))
        if version == "v4":
            cases = {k: [observe(pid, old[k], new[k])] for k in sorted(old)}
            review = summarize(cases, targets, record["tag"])
        else:
            layer = record["layer"]
            cases = {k: [observation(pid, old[k], new[k], layer=layer)] for k in sorted(old)}
            review = grade(cases, targets, record["tag"], layer)
        if review["tag"] == "technical_blocked":
            record.update(repair_links=[], progress_links=[])
        freeze(directory / "reviews" / (pid + ".json"), dict(
            patch_hash=record["patch_hash"], review=review,
            cases=[dict(original=list(k), observations=rows) for k, rows in cases.items()]))
        record.update(tag=review["tag"], review=review, state=review["tag"])
        freeze(directory / "contributions" / (pid + ".json"), record)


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
                         evidence_file=f"round_{number}/reviews/{pid}.json",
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
