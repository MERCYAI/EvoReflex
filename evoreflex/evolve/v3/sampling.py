"""320-case discovery plans: two coverage and two weighted slots PER TASK."""
from __future__ import annotations

from collections import Counter
import random

from .contracts import TASKS, digest, freeze, read, validate_case


def weighted_draw(rng, population, weights, count):
    population = list(population)
    result = []
    for _ in range(count):
        value = rng.choices(population, weights=[weights[i] for i in population], k=1)[0]
        result.append(value)
        population.remove(value)
    return result


def choose_decay(history, protocol):
    """Rolling-origin Brier loss on Discovery only. Never score a round using itself."""
    from collections import defaultdict
    candidates = {"configured": protocol.decay, "uniform": 1.0, "previous": 0.0}
    scores, modes = {}, {}
    for name, decay in candidates.items():
        errors = []
        by_mode = defaultdict(list)
        for target in sorted({e["round"] for e in history if e["round"] >= 3}):
            stats = defaultdict(lambda: [0., 0.])
            for e in history:
                if e["round"] >= target:
                    continue
                w = decay ** (target - 1 - e["round"])
                key = tuple(e["row"]["case"][:3])
                for level in (key, key[:1]):
                    stats[level][0] += w * (not e["row"]["success"])
                    stats[level][1] += w
            for e in history:
                if e["round"] != target:
                    continue
                key = tuple(e["row"]["case"][:3])
                total, n = stats[key[:1]]
                q = total / n if n else .5
                f, m = stats[key]
                pred = (f + protocol.prior_strength * q) / (m + protocol.prior_strength)
                errors.append((pred - int(not e["row"]["success"])) ** 2)
                if protocol.v4:
                    by_mode[e["row"]["condition"]["start_mode"]].append(errors[-1])
        modes[name] = {k: dict(n=len(v), brier=sum(v)/len(v)) for k, v in by_mode.items()}
        scores[name] = sum(errors) / len(errors) if errors else None
    best = min(scores, key=scores.get) if errors else "configured"
    return dict(decay=candidates[best], selected=best, brier=scores, n=len(errors), **({"by_mode": modes} if protocol.v4 else {}))


def build_plan(round_number, protocol, history, *, priorities=None):
    if not 1 <= round_number <= protocol.rounds:
        raise ValueError("Round out of range")
    if any(e["split"] != "discovery" or e["round"] >= round_number for e in history):
        raise ValueError("Weights only use earlier completed Discovery")
    calibration = choose_decay(history, protocol)
    cases, estimates = [], []
    for task in TASKS:
        rows = [e for e in history if tuple(e["row"]["case"][:2]) == task]
        seen = Counter(e["row"]["case"][2] for e in rows)
        last = {i: max((e["round"] for e in rows if e["row"]["case"][2] == i), default=0) for i in range(10)}
        rng = random.Random(int(digest([protocol.seed, round_number, task])[:16], 16))
        tie = {i: rng.random() for i in range(10)}
        coverage = sorted(range(10), key=lambda i: (seen[i], last[i], tie[i]))[:2]
        remaining = sorted(set(range(10)) - set(coverage))
        setting_rows = [e for e in history if e["row"]["case"][0] == task[0]]
        def weight(e):
            return calibration["decay"] ** (round_number - 1 - e["round"])
        setting_n = sum(weight(e) for e in setting_rows)
        q = sum(weight(e) * (not e["row"]["success"]) for e in setting_rows) / setting_n if setting_n else .5
        weights = {}
        for initial in range(10):
            same = [e for e in rows if e["row"]["case"][2] == initial]
            n = sum(weight(e) for e in same)
            failures = sum(weight(e) * (not e["row"]["success"]) for e in same)
            weights[initial] = protocol.weight_floor + (failures + protocol.prior_strength * q) / (n + protocol.prior_strength)
        subset, source = (priorities(task, remaining) if priorities and round_number > 1 else ([], None))
        pools = subset if isinstance(subset, dict) else {"persistent": subset, "recheck": subset}
        hard, draws = [], []
        for slot in ("persistent", "recheck"):
            options = pools[slot]
            if len(set(options)) != len(options) or not set(options) <= set(remaining):
                raise ValueError("Reader Q must map to remaining legal states")
            pool = sorted(set(options) - set(hard))
            # Save a scarce recheck opportunity for the second slot if there is an alternative.
            if slot == "persistent" and len(pools["recheck"]) == 1:
                pool = sorted(set(pool) - set(pools["recheck"]))
            fallback = not pool
            if fallback:
                pool = sorted(set(remaining) - set(hard))
                if slot == "persistent" and len(pools["recheck"]) == 1:
                    pool = sorted(set(pool) - set(pools["recheck"]))
            chosen = weighted_draw(rng, pool, weights, 1)[0]
            hard.append(chosen)
            draws.append(dict(slot=slot, pool=pool, selected=chosen, fallback=fallback,
                              conditional_probability=weights[chosen] / sum(weights[i] for i in pool)))
        for reason, values in (("coverage", coverage), ("difficulty", hard)):
            for j, i in enumerate(values):
                item = dict(key=[*task, i, protocol.seed], reason=reason)
                if protocol.v4:
                    parity = int(digest([protocol.seed, task, reason])[:8], 16) + round_number + j
                    item["start_mode"] = "s1_first" if parity % 2 else "hybrid"
                cases.append(item)
        estimates.append(dict(task=list(task), q=q, weights=weights, priority_subset=subset, draws=draws, reader_source=source))
    result = dict(schema="v4_balanced_320" if protocol.v4 else "v3_320_2coverage_2difficulty", round=round_number, seed=protocol.seed,
                  calibration=calibration, history_hash=digest(history), cases=cases, estimates=estimates)
    if hasattr(protocol, "first_discovery"):
        from ..v41.discovery import expand
        expand(result, protocol, history)
    result["plan_hash"] = digest(result)
    validate_plan(result)
    return result


def validate_plan(plan):
    if plan["plan_hash"] != digest({k: v for k, v in plan.items() if k != "plan_hash"}):
        raise ValueError("Sampling plan hash mismatch")
    counts = Counter()
    keys = []
    for item in plan["cases"]:
        key = item["key"]
        validate_case(key, "discovery")
        if key[3] != plan["seed"] or item["reason"] not in {"coverage", "difficulty"}:
            raise ValueError("Sampling protocol mismatch")
        counts[(tuple(key[:2]), item["reason"])] += 1
        keys.append(tuple(key))
    if plan["schema"] == "v41_discovery":
        from ..v41.discovery import validate
        validate(plan, keys)
        return keys
    if len(keys) != 320 or len(set(keys)) != 320 or any(counts[t, r] != 2 for t in TASKS for r in ("coverage", "difficulty")):
        raise ValueError("Expected 80 tasks, each with four distinct states and 2+2 slots")
    if plan["schema"] == "v4_balanced_320":
        if Counter((tuple(x["key"][:2]), x["reason"], x["start_mode"]) for x in plan["cases"]) != Counter(
                (task, reason, mode) for task in TASKS for reason in ("coverage", "difficulty")
                for mode in ("s1_first", "hybrid")):
            raise ValueError("Each task requires one coverage and one difficulty for each controller")
    return keys


def ensure_plan(path, round_number, protocol, history, priorities=None):
    from pathlib import Path
    if Path(path).exists():
        result = read(path)
        validate_plan(result)
        if hasattr(protocol, "first_discovery"):
            expected = build_plan(round_number, protocol, history, priorities=priorities)
            if expected["plan_hash"] != result["plan_hash"]:
                raise ValueError("V4.1 frozen Discovery inputs changed")
        elif result["schema"] == "v41_discovery" or protocol.v4 != (result["schema"] == "v4_balanced_320"):
            raise ValueError("Sampling protocol changed")
        if result["round"] != round_number or result["seed"] != protocol.seed or result["history_hash"] != digest(history):
            raise ValueError("Frozen sampling history changed on resume")
        return result
    result = build_plan(round_number, protocol, history, priorities=priorities)
    freeze(path, result)
    return result
