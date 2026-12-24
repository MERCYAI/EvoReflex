"""Retain the original four draws, then extend only round one."""

import random
from collections import Counter

from ..v3.contracts import TASKS, digest
from ..v3.sampling import weighted_draw


def expand(plan, protocol, history=()):
    plan.update(schema="v41_discovery", reserved=[], extra_draws=[])
    cases = plan["cases"]
    for task, estimate in zip(TASKS, plan["estimates"]):
        remaining = sorted(set(range(10)) - {r["key"][2] for r in cases if tuple(r["key"][:2]) == task})
        rng = random.Random(digest(["extension", protocol.seed, plan["round"], task]))
        rng.shuffle(remaining)
        if plan["round"] == 1 and protocol.first_discovery == 640:
            for reason in ("coverage", "difficulty"):
                for mode in ("s1_first", "hybrid"):
                    weights = {i: 1 if reason == "coverage" else estimate["weights"][i] for i in remaining}
                    state = weighted_draw(rng, remaining[:], weights, 1)[0]
                    plan["extra_draws"].append(
                        dict(
                            task=list(task),
                            reason=reason,
                            mode=mode,
                            selected=state,
                            options=remaining[:],
                            probability=weights[state] / sum(weights.values()),
                        )
                    )
                    remaining.remove(state)
                    cases.append(dict(key=[*task, state, protocol.seed], reason=reason, start_mode=mode))
        seen = {e["row"]["case"][2] for e in history if tuple(e["row"]["case"][:2]) == task}
        unseen = [i for i in remaining if i not in seen][:2]
        plan["reserved"].append(dict(task=list(task), initials=unseen, shortfall=2 - len(unseen)))


def validate(plan, keys):
    count = len(keys)
    if count not in (320, 640) or count != len(set(keys)) or (count == 640 and plan["round"] != 1):
        raise ValueError("Bad Discovery size or duplicate")
    for offset in range(0, count, 320):
        got = Counter(
            (tuple(r["key"][:2]), r["reason"], r["start_mode"]) for r in plan["cases"][offset : offset + 320]
        )
        if got != Counter(
            (t, reason, mode)
            for t in TASKS
            for reason in ("coverage", "difficulty")
            for mode in ("s1_first", "hybrid")
        ):
            raise ValueError("Unbalanced extension")
    if [tuple(r["task"]) for r in plan["reserved"]] != list(TASKS):
        raise ValueError("Missing reserved tasks")
    for r in plan["reserved"]:
        ids = r["initials"]
        if (
            len(ids) > 2
            or len(set(ids)) != len(ids)
            or r["shortfall"] != 2 - len(ids)
            or not set(ids) <= set(range(10))
            or any((*r["task"], i, plan["seed"]) in keys for i in ids)
        ):
            raise ValueError("Invalid retest reservation")
