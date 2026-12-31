"""Paired performance, action evidence and exposure are three different measurements."""

from collections import Counter, defaultdict

from ..v4.review import observe, summarize
from .attribution import already_present, applied_ids


def observation(pid, parent, child, *, layer):
    row = observe(pid, parent, child)
    ids = set(applied_ids(child, pid, layer))
    old = parent.get("actions", [])
    # Control interrupts a plan. Only a later, verified action can demonstrate its benefit.
    witnesses = (
        {a["index"] for a in child.get("actions", []) if pid in a["patches"]} if layer == "control" else ids
    )
    verified = [
        a["index"]
        for j, a in enumerate(child.get("actions", []))
        if a["index"] in witnesses
        and a.get("progress_eligible")
        and (j >= len(old) or a["hash"] != old[j]["hash"])
    ]
    row.update(
        applied=bool(ids),
        applied_indices=sorted(ids),
        verified_indices=verified,
        progress=bool(verified),
        executor=child.get("finish_source"),
        negative_control=pid in child.get("not_applicable", []) and not ids,
        no_progress_delta=int(child.get("agent_exit_reason", child.get("exit_reason")) == "no_progress")
        - int(parent.get("agent_exit_reason", parent.get("exit_reason")) == "no_progress"),
    )
    if layer == "task":
        row["decisions"] = [
            dict(e, parent_same_sequence=already_present(parent, e.get("required_sequence", e["expected"])))
            for e in child.get("task_decisions", {}).get(pid, [])
        ]
        row["applied"] = any(e["adopted"] and not e["parent_same_sequence"] for e in row["decisions"])
        if any("required_sequence" in e for e in row["decisions"]):
            eligible = {i for e in row["decisions"] if e["adopted"] and not e["parent_same_sequence"]
                        for i in e["indices"]}
            row["verified_indices"] = sorted(eligible.intersection(verified))
            row["progress"] = bool(row["verified_indices"])
    if layer == "control":
        row["control_effects"] = child.get("control_effects", {}).get(pid, [])
    if layer == "perception":
        # A prompt alone, an unchanged next action, or unverified movement earns no credit.
        row["applied"] = bool(verified)
        row["shown"] = pid in child.get("perception_shown", [])
        row["triggered"] = row["shown"]
    row["direct"] = row["direct"] and bool(ids) and layer not in {"task", "perception"}
    row["changed_loss"] = row["loss"] and bool(verified or row["changed"] and ids)
    return row


def grade(cases, targets, initial, layer):
    result = summarize(cases, targets, initial)
    wins, effects, replicated, tasks, progress = [], [], [], defaultdict(Counter), set()
    losses = result["losses"]
    all_rows = [r for rows in cases.values() for r in rows]
    for key, rows in sorted(cases.items()):
        count = tasks[key[:2]]
        count["n"] += 1
        if any(r["progress"] and r["applied"] for r in rows):
            progress.add(key[:2])
        if list(key) in losses:
            count["L"] += 1
        if 2 * sum(r["win"] for r in rows) <= len(rows):
            continue
        wins.append(list(key))
        count["W"] += 1
        if key in targets and 2 * sum(r["win"] and r["applied"] for r in rows) > len(rows):
            effects.append(list(key))
    g = len(wins) - len(losses)
    targets_won = [k for k in wins if tuple(k) in targets]
    scope = layer != "control" or (len(progress) >= 2 and any(r["negative_control"] for r in all_rows))
    stable = bool(effects and len(wins) >= 2)
    blocked = result["tag"] == "technical_blocked"
    if blocked:
        letter, why = "E", "technical_block"
    elif g < 0:
        letter, why = "E", "negative_balance"
    elif not scope:
        letter, why = "D", "insufficient_control_scope"
    elif targets_won and stable and g > 0 and not losses:
        letter, why = ("A", "direct_repair") if result["repairs"] else ("B", "replicated_effect")
    elif targets_won:
        letter, why = "C", "gain_with_risk_or_limited_replication"
    elif progress:
        letter, why = "D", "local_progress"
    else:
        letter = "E"
        why = (
            "not_triggered"
            if not any(r["triggered"] or r["shown"] for r in all_rows)
            else "not_applied"
            if not any(r["applied"] for r in all_rows)
            else "no_effect"
        )
    tag = {
        "A": "development_supported",
        "B": "development_supported",
        "C": "diagnosis_pending",
        "D": "potential",
        "E": "technical_blocked" if blocked else "archived",
    }[letter]
    result.update(
        grade=letter,
        reason=why,
        tag=tag,
        W=len(wins),
        L=len(losses),
        G=g,
        R=len(effects),
        wins=wins,
        target_wins=targets_won,
        effect_cases=effects,
        replicated=replicated,
        net_rate=g / len(cases),
        scope_verified=scope,
        task_count=len(tasks),
        application_count=sum(r["applied"] for r in all_rows),
        best_support=letter == "A" or (letter == "B" and bool(replicated)),
        no_progress_delta=sum(r["no_progress_delta"] for r in all_rows),
        task_results=[
            dict(task=list(k), n=c["n"], W=c["W"], L=c["L"], G=c["W"] - c["L"])
            for k, c in sorted(tasks.items())
        ],
    )
    return result
