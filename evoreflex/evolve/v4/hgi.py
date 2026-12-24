"""Handoff-guided internalization. No simulator or training imports in the protocol layer."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

from ..v3.contracts import digest, freeze, read, TASKS


@dataclass(frozen=True)
class HGI:
    enabled: bool = False
    cases: int = 20
    points: int = 4
    trials: int = 3
    alpha: float = 4.0
    autonomy_weight: float = 0.1
    head_epochs: int = 4
    timeout_seconds: int = 21600

    @property
    def budget(self):
        return self.cases * self.points * self.trials if self.enabled else 0

    @classmethod
    def parse(cls, config):
        opts = config.get("hgi", {})
        if not isinstance(opts, dict) or opts.keys() - cls.__dataclass_fields__.keys():
            raise ValueError("Unknown HGI configuration")
        obj = cls(**opts)
        if type(obj.enabled) is not bool or (obj.enabled and config["protocol"].get("schema") not in ("evoreflex_v4", "evoreflex_v4_1", "evoreflex_v4_2")):
            raise ValueError("HGI requires the V4 protocol and a boolean enabled flag")
        if any(type(v) is not int or v <= 0 for v in
               (obj.cases, obj.points, obj.trials, obj.head_epochs, obj.timeout_seconds)) or obj.points < 2:
            raise ValueError("HGI needs positive integer limits and at least two boundaries")
        for value in (obj.alpha, obj.autonomy_weight):
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError("Invalid HGI loss coefficient")
        return obj


def _span(row, segment, limit):
    """Pick a single contiguous correction, never attributing gains across gaps."""
    if row.get("admission") == "verified_demo":
        # V4.1 unlinked reruns are ordinary imitation only, even after a policy deviation.
        return []
    witnesses = row["evidence"]["witnesses"]
    link = row.get("repair_link") or {}
    runs = []
    for key in segment["tools"]:
        w = witnesses[str(key)]
        if not ((w.get("deviation") or {}).get("source") == "policy" or
                (row["split"] == "development" and key in link.get("tool_indices", []))):
            continue
        if not runs or runs[-1][-1] != w["start"]:
            runs.append([w["start"]])
        runs[-1].append(w["end"])
    if not runs:
        return []
    times = max(runs, key=lambda v: v[-1] - v[0])
    # A terminal action leaves no decision for S1. The recorded observations
    # are pre-action, so a handback must be strictly before len(actions).
    if times[-1] >= row["steps"]:
        times[-1] = row["steps"] - 1
        times = sorted(set(times))
    if len(times) < 2:
        return []
    if len(times) > limit:
        return [times[round(i * (len(times)-1) / (limit-1))] for i in range(limit)]
    # Prefer skill boundaries. Subdivide a long atomic primitive at chunk boundaries.
    while len(times) < limit:
        a, b = max(zip(times, times[1:]), key=lambda pair: pair[1] - pair[0])
        if b - a < 20:
            break
        times.append(a + 10 * ((b-a)//20))
        times.sort()
    return times


def make_plan(selected, request):
    cfg = HGI.parse(request["config"])
    if not cfg.enabled:
        raise ValueError("Cannot generate probes with HGI disabled")
    seed = request["config"]["protocol"].get("seed", 7)
    policy, rnd = request["parent_policy"], request["round"]
    candidates = []
    for row in selected:
        if row["round"] != rnd:
            continue
        case = row["case"]
        if (row["split"] not in {"development", "correction", "discovery"} or
                tuple(case[:2]) not in TASKS or case[2] not in range(10) or row["policy"] != policy):
            raise ValueError("Invalid probe source or frozen policy")
        for seg in row["segments"]:
            times = _span(row, seg, cfg.points)
            if times:
                candidates.append(dict(event_id=row["event_id"], segment=seg["segment_hash"], case=case,
                    arrays_hash=row["arrays_hash"], instruction=row["instruction"], budget=row["budget"],
                    **({"recovery_start":row["recovery_start"]} if "recovery_start" in row else {}),
                    times=times, patch=(row.get("repair_link") or {}).get("patch_id"),
                    operations=seg["phases"]))
    cases, seen = [], set()
    for item in sorted(candidates, key=lambda c: digest([seed, rnd, c["segment"]])):
        if tuple(item["case"]) not in seen:
            cases.append(item)
            seen.add(tuple(item["case"]))
        if len(cases) == cfg.cases:
            break
    return dict(schema="v4_hgi_1", round=rnd, policy=policy, seed=seed, settings=asdict(cfg), cases=cases)


def trials(plan):
    root = digest(plan)
    for case in plan["cases"]:
        for t in case["times"]:
            if not 0 <= t < case["budget"]:
                raise ValueError("Handoff outside the original horizon")
            for i in range(plan["settings"]["trials"]):
                # Common random numbers within a case for each paired repeat.
                seed = int(digest([root, case["segment"], i])[:8], 16)
                yield dict(plan=root, event_id=case["event_id"], segment=case["segment"], t=t,
                           repeat=i, seed=seed, remaining=case["budget"]-t)


def summarize(plan, results):
    outcomes = {}
    expected = list(trials(plan))
    if len(results) != len(expected):
        raise ValueError("Incomplete HGI trials")
    for trial, result in zip(expected, results):
        if result["trial"] != trial or type(result["success"]) is not bool:
            raise ValueError("Unmatched HGI trial")
        steps = result["steps"]
        if type(steps) is not int or not 1 <= steps <= trial["remaining"] or (
                not result["success"] and steps != trial["remaining"]):
            raise ValueError("Truncated rollout or reset step budget")
        outcomes.setdefault((trial["segment"], trial["t"]), []).append(result["success"])
    values, gains, feedback = [], {}, []
    for case in plan["cases"]:
        key = case["segment"]
        scores, gains[key] = [], []
        for t in case["times"]:
            ys = outcomes[key, t]
            scores.append(sum(ys)/len(ys))
            values.append(dict(event_id=case["event_id"], t=t, segment=key, wins=sum(ys),
                               n=len(ys), target=scores[-1], remaining=(case["budget"]-t)/case["budget"]))
        for i, (a, b) in enumerate(zip(case["times"], case["times"][1:])):
            # Difference between two Beta(1,1) posterior means. Keep negative evidence.
            n = plan["settings"]["trials"]
            gains[key].append([a, b, (scores[i+1]-scores[i])*n/(n+2)])
        feedback.append(dict(task=case["case"][:2], event_id=case["event_id"], patch=case["patch"],
                             operations=case["operations"], times=case["times"], rates=scores, trials=n))
    return dict(plan_hash=digest(plan), results_hash=digest(results), executions=len(results),
                continuation_steps=sum(r["steps"] for r in results), replayed_steps=sum(r["trial"]["t"] for r in results),
                gains=gains, labels=values, history=dict(round=plan["round"], policy=plan["policy"],
                interpretation="Historical S1-only handback rates, not current capability or causal patch credit.",
                cases=feedback))


def verified_summary(folder, selected, request):
    plan = make_plan(selected, request)
    freeze(folder / "plan.json", plan)
    results = [read(folder / "trials" / (digest(t) + ".json")) for t in trials(plan)]
    summary = summarize(plan, results)
    if read(folder / "summary.json") != summary:
        raise ValueError("Changed HGI observations or labels")
    return summary


def loss_weights(selected, indices, summary, alpha, chunk=10, *, pure_code_weight=1.0):
    """Map raw [start,end) steps to LeRobot global offsets, then to actual training draws."""
    from collections import Counter
    counts = Counter(indices)
    weights = {}
    if pure_code_weight not in (1.0, 0.5):
        raise ValueError("Invalid Code imitation weight")
    if pure_code_weight != 1.0:
        from ..adaptation.imitation import all_code, PURE_CODE_SCOPE
    code_windows = set()
    pure_trajectories = 0
    offset = 0
    for row in selected:
        pure = pure_code_weight != 1.0 and all_code(row)
        pure_trajectories += int(pure)
        for seg in row["segments"]:
            length = seg["end"] - seg["start"]
            if seg["repeats"] != 1:
                raise ValueError("HGI requires unique V4 intervals")
            if pure:
                # Offset follows the original frame plan. Never include replay or padded tails.
                code_windows.update(j for j in range(offset, offset + length - chunk + 1) if counts[j])
            if seg.get("imitation_scale") is not None:
                if seg["imitation_scale"]!=.5 or not row["evidence"].get("independent") or seg["tools"]:
                    raise ValueError("Imitation discount is only for autonomous success")
                for i in range(length-chunk+1):
                    if counts[offset+i]:
                        weights[offset+i]=.5
            spans = summary["gains"].get(seg["segment_hash"], [])
            if spans:
                for i in range(length - chunk + 1):
                    if not counts[offset+i]:
                        continue
                    t = seg["start"] + i
                    gain = sum(max(0, min(t+chunk, b)-max(t, a)) * max(0., delta) for a, b, delta in spans)
                    if gain > 0 and alpha > 0:
                        weights[offset+i] = 1.0 + alpha * gain/chunk
            offset += length
    raw = [weights.get(index, 1.) for index in indices]
    audit = {}
    if pure_code_weight != 1.0:
        # Preserve the HGI multiplier and the shared mean-one normalisation.
        audit = dict(pure_code_weight=pure_code_weight, pure_code_scope=PURE_CODE_SCOPE,
                     pure_code_trajectories=pure_trajectories, pure_code_unique_windows=len(code_windows),
                     pure_code_draws=sum(counts[j] for j in code_windows),
                     pure_code_hgi_draws=sum(counts[j] for j in code_windows if weights.get(j, 1.) > 1.))
        raw = [w * pure_code_weight if j in code_windows else w for j, w in zip(indices, raw)]
    mean = sum(raw) / len(raw)
    return [w/mean for w in raw], dict(raw_mean=mean, boosted=sum(w > 1. for w in raw),
                                      unique_boosted=len(weights), weight_hash=digest(raw), **audit)


def head_schedule(n, steps, epochs, seed):
    """Independent BCE-only labels. Never turn continuation actions into SFT data."""
    import random
    rng, total = random.Random(seed), min(n*epochs, steps)
    order = []
    while len(order) < total:
        order.extend(rng.sample(range(n), n))
    return {i*steps//total: label for i, label in enumerate(order[:total])}
