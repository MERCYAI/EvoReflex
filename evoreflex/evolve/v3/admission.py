"""One frozen candidate; fixed policy, parent and anchor. No learning feedback."""
from __future__ import annotations

import math
import random
from .observations import blocked, error_summary
from collections import Counter
from pathlib import Path

from .contracts import TASKS, Journal, digest, freeze, paired, read, validate_case


def reserve(ledger, experiment, round_number, seed=7, excluded=()):
    """Shared ledger lock prevents another experiment from reserving the same cases."""
    ledger = Path(ledger)
    owner = Journal(ledger)
    with owner.owner():
        request = dict(experiment=experiment, round=round_number, seed=seed)
        path = ledger / "reservations" / (digest(request) + ".json")
        if path.exists():
            result = read(path)
            if result["request"] != request:
                raise ValueError("Reservation identity changed")
            return result["cases"]
        used = {tuple(k[:3]) for k in excluded}
        for saved in (ledger / "reservations").glob("*.json"):
            used.update(tuple(k[:3]) for k in read(saved)["cases"])
        cases = []
        for task in TASKS:
            available = [i for i in range(50, 130) if (*task, i) not in used]
            if len(available) < 5:
                raise ValueError("Independent initial-state inventory exhausted")
            cases.extend([*task, i, seed] for i in available[:5])
        freeze(path, dict(request=request, cases=cases, status="reserved_never_recycle"))
        return cases


def decide(parent, candidate, anchor, keys, *, max_drop_pp=5):
    if not 0 <= max_drop_pp <= 5:
        raise ValueError("Admission tolerance must be in [0, 5] percentage points")
    keys = list(map(tuple, keys))
    if len(keys) != 400 or Counter(k[:2] for k in keys) != Counter({t: 5 for t in TASKS}):
        raise ValueError("Admission requires exactly 80 tasks x 5 unique reserved initial states")
    for key in keys:
        validate_case(key, "admission")
    old, new = paired(parent, candidate, keys)
    reference, _ = paired(anchor, candidate, keys)
    errors = {name: dict(episodes=sum(bool(r.get("skill_errors")) for r in rows),
                         rate=sum(bool(r.get("skill_errors")) for r in rows) / len(rows),
                         **error_summary([e for r in rows for e in r.get("skill_errors", [])]))
              for name, rows in (("parent", parent), ("candidate", candidate), ("anchor", anchor))}
    if any(blocked(r) for r in candidate):
        return dict(accepted=False, reason="technical_or_safety_failure", n=400, skill_errors=errors)
    counts = dict(parent=sum(r["success"] for r in old.values()),
                  candidate=sum(r["success"] for r in new.values()),
                  anchor=sum(r["success"] for r in reference.values()))
    allowance = math.floor(len(keys) * max_drop_pp / 100)
    accepted = counts["candidate"] >= 1 and all(counts[role] - counts["candidate"] <= allowance for role in ("parent", "anchor"))
    wins = sum(not old[k]["success"] and new[k]["success"] for k in keys)
    losses = sum(old[k]["success"] and not new[k]["success"] for k in keys)
    delta = (wins - losses) / len(keys)
    # Paired standard error is a descriptive approximation, never an admission threshold.
    variance = max(0, (wins + losses) / len(keys) - delta ** 2) / len(keys)
    return dict(accepted=accepted, reason="overall_retention" if accepted else "outside_retention_or_zero_success",
                n=len(keys), successes=counts, allowed_loss=allowance, max_drop_pp=max_drop_pp,
                minimum_successes=max(1, counts["parent"] - allowance, counts["anchor"] - allowance),
                rule="independent_paired_parent_and_anchor", scope_diagnostics_are_vetoes=False,
                paired_wins=wins, paired_losses=losses, skill_errors=errors,
                outcome=("rejected" if not accepted else "observed_gain" if wins > losses else
                         "observed_tie" if wins == losses else "exploratory_decline"),
                approximate_delta_interval_pp=[100 * max(-1, delta - 1.96 * variance ** .5),
                                               100 * min(1, delta + 1.96 * variance ** .5)],
                statistical_superiority_claim=False, task_setting_veto=False)


def balanced_schedule(keys, seed, include_anchor):
    """Half each direction, with a rotating independent reference position."""
    rng = random.Random(seed)
    keys = list(keys)
    rng.shuffle(keys)
    plan = []
    for index, key in enumerate(keys):
        order = ["parent", "candidate"] if index % 2 == 0 else ["candidate", "parent"]
        if include_anchor:
            order.insert(index % 3, "anchor")
        plan.append(dict(case=list(key), order=order))
    return plan
