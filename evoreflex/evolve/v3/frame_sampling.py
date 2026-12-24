"""Deterministic frame sampling for LeRobot. No expansion of episode arrays on disk."""
from __future__ import annotations

from collections import Counter, defaultdict
import random

from .contracts import digest


def frame_plan(lengths, sources, draws, *, seed, fractions, cap, phases=None):
    """Limit reuse of scarce new frames; replay fills any deficit. Draws are chunk starts."""
    if (len(lengths) != len(sources) or any(type(n) is not int or n < 1 for n in lengths)
            or set(sources) - set(fractions) or set(fractions) != {"discovery", "development", "replay"}
            or sum(fractions.values()) != 100 or min(fractions.values()) < 0 or draws < 1 or cap < 1):
        raise ValueError("Invalid source schedule")
    rng = random.Random(seed)
    if phases is None:
        phases = list(sources)
    if len(phases) != len(lengths) or not all(isinstance(p, str) and p for p in phases):
        raise ValueError("Missing per-segment phase")
    offset, pools, by_phase = 0, defaultdict(list), defaultdict(lambda: defaultdict(list))
    for length, source, phase in zip(lengths, sources, phases):
        pools[source].extend(range(offset, offset + length))
        by_phase[source][phase].extend(range(offset, offset + length))
        offset += length
    if not pools["replay"]:
        raise ValueError("Missing replay frames")
    counts = {s: min(round(draws * fractions[s] / 100), cap * len(pools[s]))
              for s in ("discovery", "development")}
    counts["replay"] = draws - sum(counts.values())
    if counts["replay"] == draws:
        raise ValueError("No effective non-replay frames")
    indices = []
    phase_counts = {}
    for source, count in counts.items():
        groups = by_phase[source]
        # Equal draw opportunities per observed phase, redistributing exhausted quotas
        # within that source. The per-frame cap still applies to every new segment.
        quota = {p: 0 for p in groups}
        while count:
            available = [p for p in sorted(groups) if source == "replay" or quota[p] < len(groups[p]) * cap]
            if not available:
                raise ValueError("Requested draws exceed phase capacity")
            share = max(1, count // len(available))
            for phase in available:
                room = count if source == "replay" else cap * len(groups[phase]) - quota[phase]
                take = min(share, count, room)
                quota[phase] += take
                count -= take
        phase_counts[source] = quota
        for phase, need in sorted(quota.items()):
            while need:
                rng.shuffle(groups[phase])
                take = min(len(groups[phase]), need)
                indices.extend(groups[phase][:take])
                need -= take
    rng.shuffle(indices)
    audit = dict(source_frames={k: len(pools[k]) for k in fractions}, draws=counts, phase_draws=phase_counts,
                 max_repeats=max(Counter(indices).values()), target_percent=fractions,
                 realized_percent={s: 100 * n / draws for s, n in counts.items()},
                 schedule_hash=digest(indices), seed=seed, total_frames=offset)
    return indices, audit


def make_loader(config, sharding, layout, *, offset=0):
    """Use the installed OpenPI transforms and JAX collation, replacing only the index sampler."""
    from openpi.training import data_loader as dl
    data = config.data.create(config.assets_dirs, config.model)
    ds = dl.create_torch_dataset(data, config.model.action_horizon, config.model)
    if len(ds) != sum(layout["lengths"]):
        raise ValueError("Saved LeRobot frame count differs from source layout")
    ds = dl.transform_dataset(ds, data)
    sampler = layout["indices"][offset:]
    if not sampler or len(sampler) % config.batch_size:
        raise ValueError("Invalid resume offset in training schedule")
    loader = dl.TorchDataLoader(ds, local_batch_size=config.batch_size, sharding=sharding,
                                sampler=sampler, shuffle=False, num_workers=config.num_workers, seed=config.seed)
    return dl.DataLoaderImpl(data, loader)
