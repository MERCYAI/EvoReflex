"""Deterministic 1k-block sampling for fixed-batch pi0.5 runs.

The replay catalog, supervision, Fisher pass, HGI probe set and loss are
orthogonal to the sampler. IDs below are valid 10-action start offsets.
"""

from collections import Counter, defaultdict
import random
from ..v3.contracts import digest
from . import setting

ALLOCATION = "v43_coverage_v1"
SOURCES = ("discovery", "correction", "development")
FIX = {"correction", "development"}
BATCH = 32
INTERVAL = 1000
BLOCK = INTERVAL * BATCH
ROUND_STEPS = {4: 7000, 5: 9000}


def round_steps(number):
    """Use the original 5k budget for the R3 study and historical schedules."""
    return ROUND_STEPS.get(number, 5000)


def feedback(history, number):
    """Only consecutive, matched original LIBERO S1 measurements affect later rounds."""
    adjustment = 0
    seen = set()
    for row in history:
        rnd = row["round"]
        if (
            type(rnd) is not int
            or not 0 < rnd < number
            or rnd in seen
            or (seen and rnd <= max(seen))
            or row.get("benchmark") != "LIBERO"
            or row.get("arm") != "s1"
            or row.get("independent") is not True
            or not row.get("case_hash")
            or row["case_hash"] != row.get("reference_case_hash")
            or type(row["n"]) is not int
            or row["n"] <= 0
            or any(
                type(row[k]) is not int or not 0 <= row[k] <= row["n"]
                for k in ("reference_successes", "successes")
            )
        ):
            raise ValueError("Expected matched original LIBERO S1 retention evidence")
        seen.add(rnd)
        drop = (row["reference_successes"] - row["successes"]) * 100
        if drop > 3 * row["n"]:
            adjustment = min(35, adjustment + 5)
        else:
            adjustment = max(0, adjustment - 5)
    return adjustment


def policy(config, number):
    """Do not activate on earlier live rounds. An explicit R3 S1-only study is separate."""
    if type(number) is not int or number < 1:
        raise ValueError("Invalid sampling round")
    study = setting(config, "coverage_study") is True
    if number < 4 and not (number == 3 and study):
        return None
    if study and number != 3:
        raise ValueError("Invalid isolated comparison")
    history = setting(config, "retention", [])
    return dict(
        round=number,
        replay_bonus_pp=feedback(history, number),
        feedback_hash=digest(history),
        study=study,
    )


def budget(n, fixes, bonus, *, draws=160000):
    if not 0 <= fixes <= n or bonus not in range(0, 36, 5):
        raise ValueError("Invalid coverage budget")
    # A measured decline adds five points of Replay per affected round.
    return max(
        0, min(draws * 60 // 100, max(draws // 4, n + fixes)) - bonus * draws // 100
    )


def _fair(items, tags, rng):
    pools = defaultdict(list)
    for j in items:
        pools[tags[j][2]].append(j)
    for pool in pools.values():
        rng.shuffle(pool)
    while pools:
        tasks = list(pools)
        rng.shuffle(tasks)
        for task in tasks:
            yield pools[task].pop()
            if not pools[task]:
                del pools[task]


def _select(tags, trajectories, n_draw, number, rng):
    """Cover first. When saturated rotate old windows using a stable per-task permutation."""
    fresh = [j for j, (r, src, *_) in tags.items() if r == number]
    fixes = [j for j in fresh if tags[j][1] in FIX]
    if n_draw < len(trajectories):
        raise ValueError("No room for trajectory coverage")
    if len(tags) <= n_draw:
        chosen = list(tags)
    else:
        reserved = {rng.choice(xs) for xs in trajectories.values()}

        def priority(j):
            rnd, src, _, risk, _ = tags[j]
            if rnd == number:
                return 0 if src in FIX else 1 if src != "own" else 2
            return 3 if risk else 4 if src in FIX else 5

        grouped = defaultdict(list)
        for j in tags:
            if j not in reserved:
                grouped[priority(j)].append(j)
        for tier in sorted(grouped):
            if len(reserved) == n_draw:
                break
            order = list(_fair(grouped[tier], tags, random.Random(43 + tier)))
            shift = ((number - 4) * max(1, n_draw - len(reserved))) % len(order)
            reserved.update((order[shift:] + order[:shift])[: n_draw - len(reserved)])
        chosen = sorted(reserved)
    extra = n_draw - len(chosen)
    duplicates = list(_fair(fixes, tags, rng))[:extra]
    remaining = extra - len(duplicates)
    if remaining:
        spare = [
            j for j in chosen if tags[j][0] == number and tags[j][1] == "discovery"
        ]
        duplicates.extend(list(_fair(spare, tags, rng))[:remaining])
    return chosen, duplicates


def _blocks(chosen, duplicates, tags, rng, sections):
    # Each trajectory is represented by step 1000. Put second exposures two
    # checkpoints away and keep source x origin proportions close across blocks.
    pools = defaultdict(list)
    for j in chosen:
        pools[tags[j][4]].append(j)
    twice = set(duplicates)
    forced = {rng.choice([j for j in xs if j in twice] or xs) for xs in pools.values()}
    blocks = [[] for _ in range(sections)]
    for repeat, members in (
        (True, duplicates),
        (False, [j for j in chosen if j not in twice]),
    ):
        groups = defaultdict(list)
        for j in members:
            groups[tags[j][:2]].append(j)
        for key in sorted(groups):
            vals = groups[key]
            parts = [[] for _ in range(sections)]
            parts[0].extend(j for j in vals if j in forced)
            for j in _fair([j for j in vals if j not in forced], tags, rng):
                b = min(range(sections), key=lambda x: len(parts[x]))
                parts[b].append(j)
            for b, part in enumerate(parts):
                blocks[b].extend(part)
                if repeat:
                    blocks[(b + 2) % sections].extend(part)
    return blocks


def schedule(meta, lengths, intervals, settings, draws, seed):
    number = settings["round"]
    if draws != round_steps(number) * BATCH:
        raise ValueError(f"Unexpected training budget for round {number}")
    rng = random.Random(seed)
    tags, trajectories, replay = {}, defaultdict(list), []
    offset = 0
    for length, seg in zip(lengths, intervals, strict=True):
        src = meta[offset][0]
        starts = range(offset, offset + length - 9)
        if src == "replay":
            replay.extend(starts)
        else:
            r, tid = seg["origin_round"], seg["trajectory_id"]
            if src not in SOURCES or r not in range(1, number + 1) or not tid:
                raise ValueError("Unclassified or future window")
            src = "own" if seg["independent"] else src
            tag = (r, src, seg["task"], seg["retention_risk"], tid)
            trajectories[tid].extend(starts)
            tags.update(dict.fromkeys(starts, tag))
        offset += length
    if not tags or not replay or len(tags) + len(replay) != len(meta):
        raise ValueError("Incomplete 10-step window pool")
    n = len(tags)
    f = sum(r == number and src in FIX for r, src, *_ in tags.values())
    target = budget(n, f, settings["replay_bonus_pp"], draws=draws)
    # In a tiny or heavily penalized pool keep one window per trajectory.
    chosen, dup = _select(
        tags, trajectories, max(target, len(trajectories)), number, rng
    )
    blocks = _blocks(chosen, dup, tags, rng, draws // BLOCK)
    total = len(chosen) + len(dup)
    replay_needed = draws - total
    full, tail = divmod(replay_needed, len(replay))
    stream = []
    for _ in range(full):
        stream.extend(rng.sample(replay, len(replay)))
    stream.extend(rng.sample(replay, tail))
    out, progress = [], []
    for block in blocks:
        if len(block) > BLOCK or len(set(block)) != len(block):
            raise ValueError("Unbalanced coverage block")
        progress.append(
            dict(draws=len(block), trajectories=len({tags[j][4] for j in block}))
        )
        k = BLOCK - len(block)
        block.extend(stream[:k])
        del stream[:k]
        rng.shuffle(block)
        out.extend(block)
    if stream or len(out) != draws or progress[0]["trajectories"] != len(trajectories):
        raise ValueError("Invalid flattened schedule")
    source_counts = Counter(meta[j][0] for j in out)
    quotas = {key: source_counts[key] for key in (*SOURCES, "replay")}
    summary = dict(
        source_allocation=ALLOCATION,
        sampling="coverage",
        sampling_scope="checkpoint",
        settings=settings,
        available=n,
        fresh_repairs=f,
        requested=target,
        evolution_budget=total,
        distinct=len(chosen),
        duplicate_draws=len(dup),
        fresh_repairs_twice=sum(tags[j][1] in FIX for j in dup),
        trajectories=len(trajectories),
        blocks=progress,
        max_new_frame_draws=2,
    )
    return out, quotas, max(0, target - total), summary
