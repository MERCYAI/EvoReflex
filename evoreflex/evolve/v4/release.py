"""One paired independent cohort, two release pointers."""
from __future__ import annotations

from ..v3.admission import balanced_schedule, decide
from ..v3.contracts import paired
from ..v3.observations import blocked


def schedule(keys, seed, *, parent, candidate, anchor, best):
    if parent == candidate:
        raise ValueError("An unchanged draft needs no independent comparison")
    arms, roles = {}, {}
    for role, value in dict(parent=parent, candidate=candidate, anchor=anchor, best=best).items():
        actual = next((k for k, v in arms.items() if v == value), role)
        arms[actual] = value
        roles[role] = actual
    plan = balanced_schedule(keys, seed, "anchor" in arms)
    if "best" in arms:
        for i, item in enumerate(plan):
            item["order"].insert(i % len(arms), "best")
    return arms, roles, plan


def efficiency(rows):
    if not all(type(r.get("costs", {}).get("api_calls")) is int and
               type(r.get("env_steps")) is int and r.get("exit_reason") for r in rows):
        return None
    return dict(calls=sum(r["costs"]["api_calls"] for r in rows),
                zero_actions=sum(r["env_steps"] == 0 for r in rows),
                stalled=sum("no_progress" in (r["exit_reason"], r.get("agent_exit_reason")) for r in rows))


def decide_release(parent, candidate, anchor, best, keys, *, supported, max_drop_pp=5):
    result = decide(parent, candidate, anchor, keys, max_drop_pp=max_drop_pp)
    old, new = paired(best, candidate, keys)
    for arm in (parent, anchor, best, candidate):
        if any(r.get("source_split") != "admission" or r["condition"].get("start_mode") != "hybrid"
               or r["condition"]["route"] != "code_policy" or r["condition"]["mode"] != "hybrid" for r in arm):
            raise ValueError("Independent release requires standard Hybrid and sealed admission evidence")
    if any(blocked(r) for r in parent + anchor + best):
        raise ValueError("Unsafe or invalid comparator; release not committed")
    previous, count = sum(r["success"] for r in old.values()), sum(r["success"] for r in new.values())
    baseline, observed = efficiency(best), efficiency(candidate)
    better_cost = bool(baseline and observed and observed["calls"] < baseline["calls"]
                       and observed["zero_actions"] <= baseline["zero_actions"]
                       and observed["stalled"] <= baseline["stalled"])
    promote = result["accepted"] and supported and (count > previous or count == previous and better_cost)
    result.update(best_promoted=promote, incumbent_successes=previous, supported=supported,
                  best_efficiency=baseline, candidate_efficiency=observed, efficient_tie=count == previous and better_cost,
                  best_wins=sum(not old[k]["success"] and new[k]["success"] for k in old),
                  best_losses=sum(old[k]["success"] and not new[k]["success"] for k in old))
    return result
