"""Sample valid chunk starts by shuffled epoch or by source quotas."""
from collections import Counter, defaultdict, deque
import random

from ..v3.contracts import digest

EVOLUTION_SOURCES = ("discovery", "correction", "development")
BALANCED_ALLOCATION = "balanced_available_v1"
EVOLUTION_DRAW_CAP = 4
# Give the available evolution pool twice the budget weight of Replay.
EVOLUTION_BUDGET_WEIGHT = 2


def allocate(n, weights):
    total = sum(weights.values())
    amounts = {s: n * w // total for s, w in weights.items()}
    order = sorted(weights, key=lambda s: (-(n * weights[s] % total), s))
    for s in order[:n - sum(amounts.values())]:
        amounts[s] += 1
    return amounts


def balanced_quotas(draws, sizes):
    capacity = {s: sizes[s] * EVOLUTION_DRAW_CAP for s in EVOLUTION_SOURCES}
    evolution_weight = EVOLUTION_BUDGET_WEIGHT * sum(sizes[s] for s in capacity)
    total_weight = sizes["replay"] + evolution_weight
    budget = min(draws - 1, (draws * evolution_weight + total_weight // 2) // total_weight)
    allocated = {s: 0 for s in capacity}
    remaining = budget
    while remaining:
        available = {s: 1 for s in capacity if allocated[s] < capacity[s]}
        if not available:
            break
        for source, amount in allocate(remaining, available).items():
            take = min(amount, capacity[source] - allocated[source])
            allocated[source] += take
            remaining -= take
    allocated["replay"] = draws - sum(allocated.values())
    return allocated, budget, remaining


def balanced_indices(meta, quotas, rng):
    pools = {s: defaultdict(list) for s in quotas}
    for start, (source, _, _, task, _) in meta.items():
        pools[source][task if source != "replay" else None].append(start)
    indices = []
    for source, quota in quotas.items():
        groups = list(pools[source].values())
        while quota:
            # Each pass visits every distinct start before any start is repeated.
            order = rng.sample(groups, len(groups))
            active = deque(rng.sample(group, len(group)) for group in order)
            while active and quota:
                group = active.popleft()
                indices.append(group.pop())
                quota -= 1
                if group:
                    active.append(group)
    rng.shuffle(indices)
    return indices


def verify_uniform_plan(plan, draws, recipe):
    """Verify fixed-Replay schedules, including V4.2 source allocation."""
    labels = {*EVOLUTION_SOURCES, "replay"}
    sizes, counts = plan["source_starts"], plan["draws"]
    if (set(sizes) != labels or set(counts) != labels
            or any(type(n) is not int or n < 0 for n in (*sizes.values(), *counts.values()))
            or not 0 < sizes["replay"] < sum(sizes.values())):
        raise ValueError("Invalid uniform V4.1 window pool")
    if plan.get("source_allocation") == BALANCED_ALLOCATION:
        quotas, budget, gap = balanced_quotas(draws, sizes)
        if (recipe.get("protocol") != "evoreflex_v4_2"
                or plan.get("sampling") != recipe["sampling"]
                or plan.get("sampling_scope") != "source_epoch"
                or plan.get("max_new_frame_draws") != EVOLUTION_DRAW_CAP
                or plan.get("evolution_budget_weight") != EVOLUTION_BUDGET_WEIGHT
                or plan.get("evolution_budget") != budget or plan["replay_backfill"] != gap
                or plan.get("targets") is not None or counts != quotas
                or any(plan["details"][s]["unique_used"] != min(counts[s], sizes[s]) for s in labels)
                or plan["max_new_repeats"] != max(
                    (-(-counts[s] // sizes[s]) for s in EVOLUTION_SOURCES if sizes[s]), default=0)):
            raise ValueError("Invalid balanced V4.2 window schedule")
        return
    full, tail = divmod(draws, sum(sizes.values()))
    extra = {s: counts[s] - full * sizes[s] for s in labels}
    if (plan.get("sampling") != recipe["sampling"] or plan.get("sampling_scope") != recipe["sampling_scope"]
            or plan.get("targets") is not None or plan["replay_backfill"] != 0
            or plan.get("full_epochs") != full or plan.get("partial_epoch_draws") != tail
            or sum(extra.values()) != tail or any(not 0 <= extra[s] <= sizes[s] for s in labels)
            or any(plan["details"][s]["unique_used"] != min(counts[s], sizes[s]) for s in labels)
            or plan["max_new_repeats"] != full + int(any(extra[s] for s in labels if s != "replay"))):
        raise ValueError("Invalid uniform V4.1 window schedule")


def frame_plan(lengths, sources, draws, *, seed, fractions, cap=None, phases, intervals, chunk=10,
               hgi=False, replay_without_replacement=False, balanced=False, retention=False, coverage=None):
    """With no quotas, exhaust each random permutation before starting the next."""
    fresh = EVOLUTION_SOURCES
    uniform = fractions is None
    labels = (*fresh, "replay") if uniform else tuple(fractions)
    if not uniform and (set(labels) != {*fresh, "replay"} or min(fractions.values()) <= 0 or sum(fractions.values()) != 100):
        raise ValueError("Invalid V4 source fractions")
    if (len({len(x) for x in (lengths, sources, phases, intervals)}) != 1
            or (not uniform and (balanced or cap is None or cap < 1))
            or (balanced and replay_without_replacement) or draws < 1):
        raise ValueError("Invalid V4 frame schedule")
    buckets = {s: defaultdict(list) for s in labels}
    size = Counter()
    meta, offset = {}, 0
    purposes={}
    for length, source, phase, interval in zip(lengths, sources, phases, intervals):
        if length < chunk or (source != "replay" and length < 15):
            raise ValueError("No complete training window")
        recovery = interval.get("core", [])
        if any(not 0 <= lo < hi <= length for lo, hi in recovery):
            raise ValueError("Invalid recovery core boundary")
        mask = [0] * length
        for lo, hi in recovery:
            mask[lo:hi] = [1] * (hi - lo)
        for i in range(length - chunk + 1):
            k = sum(mask[i:i+chunk])
            start = offset + i
            if retention and source!="replay":
                purposes[start]=interval["purpose"]
            if not uniform:
                buckets[source][k].append(start)
            size[source] += 1
            meta[start] = (source, phase, k, interval.get("task"), interval.get("executor"))
        offset += length
    if not set(size).issubset(labels) or not size["replay"] or not sum(size[s] for s in fresh):
        raise ValueError("Need at least one replay and one new source")
    epoch_info = {}
    if coverage is not None:
        from ..adaptation.sampling import schedule
        if not (uniform and balanced and retention and chunk == 10):
            raise ValueError("Coverage requires the fixed 10-action layout")
        indices, quotas, gap, epoch_info = schedule(meta, lengths, intervals, coverage, draws, seed)
        cap, targets, counts = 2, None, Counter(indices)
    elif retention:
        from ..v42.learning import schedule
        if not balanced or not uniform:
            raise ValueError("Retention requires balanced fixed Replay")
        cap=EVOLUTION_DRAW_CAP
        indices,quotas,gap,epoch_info=schedule(meta,purposes,draws,size,random.Random(seed))
        targets=None
        counts=Counter(indices)
    elif balanced:
        cap = EVOLUTION_DRAW_CAP
        quotas, budget, gap = balanced_quotas(draws, size)
        indices = balanced_indices(meta, quotas, random.Random(seed))
        counts = Counter(indices)
        targets = None
        epoch_info = dict(sampling="uniform_without_replacement", sampling_scope="source_epoch",
                          source_allocation=BALANCED_ALLOCATION, evolution_budget=budget,
                          evolution_budget_weight=EVOLUTION_BUDGET_WEIGHT, max_new_frame_draws=cap)
    elif uniform:
        # Use one RNG stream for all epochs so a resumed run can slice the same plan.
        rng, population, indices = random.Random(seed), list(meta), []
        full, tail = divmod(draws, len(population))
        for _ in range(full):
            indices.extend(rng.sample(population, len(population)))
        if tail:
            indices.extend(rng.sample(population, tail))
        epoch_info = dict(sampling="uniform_without_replacement", sampling_scope="epoch",
                          full_epochs=full, partial_epoch_draws=tail)
        counts = Counter(indices)
        realized = Counter(meta[i][0] for i in indices)
        quotas = {s: realized[s] for s in labels}
        targets, gap = None, 0
    else:
        targets = allocate(draws, fractions)
        quotas = {s: min(targets[s], cap * size[s]) for s in fresh}
        gap = draws - targets["replay"] - sum(quotas.values())
        while gap:
            room = {s: fractions[s] for s in fresh if cap * size[s] > quotas[s]}
            if not room:
                break
            for s, extra in allocate(gap, room).items():
                take = min(cap * size[s] - quotas[s], extra)
                quotas[s] += take
                gap -= take
        quotas["replay"] = targets["replay"] + gap
        rng = random.Random(seed)
        indices, counts = [], Counter()
        for source, n in quotas.items():
            groups = buckets[source]
            if source == "replay" and replay_without_replacement and n>size[source]:
                raise ValueError("Replay demand exceeds distinct window starts")
            for _ in range(n):
                choices = [k for k in groups if groups[k]]
                # HGI applies correction gains inside the loss, never a second time here.
                k = rng.choices(choices, weights=[(chunk + (0 if hgi else k)) * len(groups[k]) for k in choices])[0]
                pool = groups[k]
                j = rng.randrange(len(pool))
                start = pool[j]
                counts[start] += 1
                indices.append(start)
                if (source == "replay" and replay_without_replacement) or (source != "replay" and counts[start] == cap):
                    pool[j] = pool[-1]
                    pool.pop()
        rng.shuffle(indices)
    details = {}
    for source in labels:
        members = [i for i in meta if meta[i][0] == source]
        means = {}
        for label, k in (("ordinary", 0), ("core", chunk)):
            group = [i for i in members if meta[i][2] == k]
            means[label] = sum(counts[i] for i in group) / len(group) if group else None
        details[source] = dict(unique_used=sum(counts[i] > 0 for i in members),
            saturated=sum(counts[i] == cap for i in members) if source != "replay" and (balanced or not uniform) else None,
            core_mean=means["core"], normal_mean=means["ordinary"],
            effective_multiplier=means["core"] / means["ordinary"] if means["ordinary"] and means["core"] is not None else None,
            core_steps=sum(meta[i][2] * counts[i] for i in members),
            mixed_draws=sum(counts[i] for i in members if 0 < meta[i][2] < chunk),
            **{label: dict(Counter(meta[i][j] or "other" for i in indices if meta[i][0] == source))
               for label, j in (("phase", 1), ("task", 3), ("executor", 4))})
    if uniform or replay_without_replacement:
        details["replay"]["unique_by_task"]=dict(Counter(
            meta[i][3] for i in counts if counts[i] and meta[i][0]=="replay"))
    if uniform:
        size = {s: size[s] for s in labels}
    return indices, dict(source_starts=dict(size), targets=targets, draws=quotas, details=details,
                         **epoch_info,
                         replay_backfill=gap, schedule_hash=digest(indices), seed=seed, total_frames=offset,
                         max_new_repeats=max((counts[i] for i in counts if meta[i][0] != "replay"), default=0),
                         realized_percent={s: 100 * n / draws for s, n in quotas.items()})
