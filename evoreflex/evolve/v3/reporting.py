"""Descriptive paired checks. Output belongs to held-out reports, never the Evidence Reader."""
from __future__ import annotations

from collections import Counter
from statistics import mean


def snapshot(rows):
    # Only per-case comparisons need the hashes. Never copy images, API messages or action arrays.
    return [dict(case=list(row["case"]), success=row["success"], instruction=row["instruction"],
                 behavior=row.get("behavior", {}), finish_source=row.get("finish_source"),
                 activated=row.get("triggered_patches", []),
                 used=sorted({p for a in row.get("actions", []) for p in a.get("patches", [])}),
                 exit_reason=row.get("exit_reason"), policy=row["condition"]["policy"],
                 harness=row["condition"]["harness"])
            for row in sorted(rows, key=lambda r: r["case"])]


def summarize_arm(rows):
    behavior = [v["behavior"] for v in rows if v.get("behavior")]
    reasoning = [v["first_reasoning_tokens"] for v in behavior if v.get("first_reasoning_tokens") is not None]
    return dict(n=len(rows), successes=sum(r["success"] for r in rows),
                observed=len(behavior), first_grasp_place=sum(b["first_grasp_place"] for b in behavior),
                average_first_reasoning_tokens=mean(reasoning) if reasoning else None,
                reobservations=sum(b["reobservations"] for b in behavior),
                repeated_finish_recovery=sum(b["finish_recoveries"] > 1 for b in behavior),
                first_policy_after_70_percent=sum(b["policy_start"] is not None and b["action_budget"] > 0
                    and b["policy_start"] * 10 >= 7 * b["action_budget"] for b in behavior),
                unused_failure_steps=sum(r["behavior"].get("remaining_steps", 0) for r in rows if not r["success"]),
                effects=dict(sum((Counter(b["effects"]) for b in behavior), Counter())),
                exits=dict(Counter(str(v["exit_reason"]) for v in rows)),
                successes_by_controller=dict(Counter(str(v["finish_source"]) for v in rows if v["success"])))


def compare_behavior(previous, current, selected):
    """Separate intended task scope from actual triggers and exact initial input matches."""
    old = {tuple(r["case"]): r for r in previous}
    new = {tuple(r["case"]): r for r in current}
    if (len(old) != len(previous) or len(new) != len(current) or old.keys() != new.keys()
            or any(old[k]["instruction"] != new[k]["instruction"] for k in old)):
        raise ValueError("Behavior comparison requires identical, unique cases and instructions")
    scope = {tuple(task) for patch in selected for task in patch["scope"]}

    def stats(keys):
        keys = sorted(keys)
        same = [k for k in keys if old[k]["behavior"].get("first_input")
                and old[k]["behavior"]["first_input"] == new[k]["behavior"].get("first_input")]
        before = summarize_arm([old[k] for k in keys])
        after = summarize_arm([new[k] for k in keys])
        return dict(before=before, after=after, net_successes=after["successes"] - before["successes"],
                    wins=sum(new[k]["success"] and not old[k]["success"] for k in keys),
                    losses=sum(old[k]["success"] and not new[k]["success"] for k in keys),
                    identical_first_inputs=len(same),
                    changed_first_requests=sum(old[k]["behavior"]["first_requested"] !=
                                               new[k]["behavior"]["first_requested"] for k in same),
                    changed_first_calls=sum(
                        old[k]["behavior"]["first_calls"] != new[k]["behavior"]["first_calls"] for k in same))

    per_patch = {}
    for patch in selected:
        pid = patch["id"]
        keys = [k for k in old if list(k[:2]) in patch["scope"]]
        per_patch[pid] = dict(**stats(keys), activated=sum(pid in new[k]["activated"] for k in keys),
                              executed_override=sum(pid in new[k]["used"] for k in keys))
    return dict(diagnostic_only=True, causal_claim=False, same_policy=all(old[k]["policy"] == new[k]["policy"] for k in old),
                changed_scope=stats(k for k in old if k[:2] in scope),
                unchanged_scope=stats(k for k in old if k[:2] not in scope),
                per_patch_scope=per_patch,
                scopes_may_overlap=True)
