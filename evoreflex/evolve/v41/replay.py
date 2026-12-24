"""Fixed 800-demo replay and legacy controls. Hold out one diagnostic demo per task."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from ..v3.contracts import digest, freeze, read
from ..v3.training import V4_RECIPE, V41_BATCH_SIZE


def capacity(segments, *, horizon=10, draws=V4_RECIPE["steps"] * V41_BATCH_SIZE, cap=4, uniform=False):
    """Only quota-based historical controls have a minimum replay demand."""
    n = sum(max(0, s["end"] - s["start"] - horizon + 1) for s in segments)
    if not n:
        raise ValueError("No eligible evolution windows")
    return n, None if uniform else max(draws * 30 // 100, draws - cap * n)


def catalog(config):
    source = Path(config["replay_root"]).resolve()
    metadata = Path(config.get("replay_catalog") or source / "meta/replay_sources.jsonl")
    tasks = {
        r["task_index"]: r["task"]
        for r in map(json.loads, (source / "meta/tasks.jsonl").read_text(encoding="utf8").splitlines())
    }
    if set(tasks) != set(range(40)):
        raise ValueError("Expected the complete set of 40 original tasks")
    rows, seen = [], set()
    files = {p.relative_to(source).as_posix() for p in source.glob("data/*/*.parquet")}
    for r in map(json.loads, metadata.read_text(encoding="utf8").splitlines()):
        if r["path"] not in files:
            continue
        identity = digest(
            [Path(r["original_hdf5"]).parent.name, Path(r["original_hdf5"]).name, r["original_demo"]]
        )
        if (
            identity in seen
            or r["length"] < 10
            or r["instruction"] != tasks[r["task_index"]]
            or (source / r["path"]).resolve().parent.parent != source / "data"
        ):
            raise ValueError("Invalid or repeated replay source")
        seen.add(identity)
        files.remove(r["path"])
        rows.append(
            dict(
                path=r["path"],
                task_index=r["task_index"],
                episode_index=r["episode_index"],
                frames=r["length"],
                sha256=r["sha256"],
                uid=identity,
                original=r["source"] == "existing_600",
            )
        )
    if files or len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Replay catalog incomplete or duplicated")
    expected = (
        600 if source.name == "libero_replay" else 2000 if source.name == "libero_replay_2000" else len(rows)
    )
    if (
        len(rows) != expected
        or len(rows) not in (600, 2000)
        or sum(r["original"] for r in rows) != 600
        or len({r["episode_index"] for r in rows}) != len(rows)
        or set(Counter(r["task_index"] for r in rows).values()) != {len(rows) // 40}
    ):
        raise ValueError("Replay pool must contain the complete balanced 600 or 2,000 source")
    return rows, tasks


def choose(rows, tasks, demand, number, seed, previous=(), dynamic=True, *, fixed_per_task=5):
    fixed800 = not dynamic and fixed_per_task == 20
    if fixed800:
        if demand is not None or len(rows) != 2000 or len(tasks) != 40:
            raise ValueError("Fixed800 needs the full 2000-demo catalog and no source quotas")
    elif fixed_per_task != 5 or demand is None:
        raise ValueError("Invalid legacy replay mode or demand")
    groups = defaultdict(list)
    for r in rows:
        groups[r["task_index"]].append(r)
    if set(groups) != set(tasks):
        raise ValueError("Missing task")
    version = digest(rows)
    usage = Counter()
    if [p["round"] for p in previous] != list(range(1, number)):
        raise ValueError("Noncontiguous replay history")
    for p in previous:
        if p["catalog_hash"] != version or len(set(p["ids"])) != len(p["ids"]):
            raise ValueError("Changed replay pool or duplicate history")
        usage.update(p["ids"])
    ordered, holdout = {}, []
    for t, group in sorted(groups.items()):
        # Match the V4 seed-7 ranking on the original pool in all four arms.
        original = sorted((r for r in group if r["original"]), key=lambda r: digest([7, [t, r["path"]]]))
        if len(original) < 6:
            raise ValueError("Missing legacy replay or diagnostic episode")
        held = original[5]
        if held["frames"] < 40:
            raise ValueError("Short diagnostic episode")
        holdout.append(held)

        def order(r):
            tie = [seed, [t, r["path"]]] if number == 1 else [seed, number, t, r["uid"]]
            return usage[r["uid"]], digest(tie)

        candidates = [r for r in group if r != held]
        if fixed800:
            # Freeze the seed ranking across rounds, regardless of usage and training draws.
            ordered[t] = sorted(candidates, key=lambda r: digest([seed, [t, r["path"]]]))
        else:
            ordered[t] = sorted(candidates, key=order) if dynamic else original[:5]
    per = fixed_per_task
    while True:
        if any(len(g) < per for g in ordered.values()):
            raise ValueError("Insufficient balanced replay capacity after holdout")
        selected = [r for g in ordered.values() for r in g[:per]]
        starts = sum(r["frames"] - 9 for r in selected)
        if not dynamic or starts >= demand:
            break
        per += 1
    ids = [r["uid"] for r in selected]
    if fixed800 and any(p["ids"] != ids for p in previous):
        raise ValueError("Fixed800 replay IDs differ from an earlier round")
    return dict(
        round=number,
        seed=seed,
        dynamic=dynamic,
        catalog_hash=version,
        history_hash=digest(previous),
        history_counts=dict(usage),
        demand=demand,
        capacity=starts,
        episodes=selected,
        holdout=holdout,
        ids=ids,
        selected_episodes=len(ids),
        selected_frames=sum(r["frames"] for r in selected),
        historical_coverage=len(set(usage) | set(ids)),
        pool_size=len(rows),
        coverage_rate=len(set(usage) | set(ids)) / len(rows),
        per_task=[
            dict(
                task_index=t,
                task=tasks[t],
                available=len(groups[t]),
                selected=per,
                frames=sum(e["frames"] for e in ordered[t][:per]),
            )
            for t in sorted(tasks)
        ],
    )


def prior_rounds(root, number):
    result = []
    for r in range(1, number):
        folder = Path(root) / f"round_{r}"
        audit = read(folder / "training/replay_plan.json")
        summary = read(folder / "complete.json")
        if summary["replay_plan_hash"] != digest(audit):
            raise ValueError("Previous replay allocation changed")
        result.append({k: audit[k] for k in ("round", "catalog_hash", "ids")})
    return result


def allocate(request, directory, recipe):
    from ..v3.training import select_examples

    config = request["config"]
    selected, _ = select_examples(request["events"], repair_links=request["repair_links"],
                                  v4=True, config=request["config"])
    n, demand = capacity(
        [s for r in selected for s in r["segments"]], draws=recipe["steps"] * recipe["batch_size"],
        uniform=recipe["replay_mode"] == "fixed800",
    )
    rows, tasks = catalog(config)
    cache = directory.parent / "cache_inventory.json"
    if cache.exists():
        receipt = read(cache)
        if (
            receipt["replay_catalog"] != digest(rows)
            or receipt["tasks"] != digest(tasks)
            or receipt["policy"] != request["parent_policy"]
            or receipt["recipe"] != digest(config)
            or digest(read(directory.parent / "replay_index.json")) != digest(rows)
        ):
            raise ValueError("Preflight data changed before replay allocation")
    protocol = config["protocol"]
    plan = choose(
        rows,
        tasks,
        demand,
        request["round"],
        protocol.get("seed", 7),
        request["replay_history"],
        recipe["replay_mode"] == "dynamic",
        fixed_per_task=recipe["replay_per_task"] or 5,
    )
    plan.update(evolution_starts=n, selection_hash=digest(selected))
    freeze(directory / "replay_plan.json", plan)
    return [Path(config["replay_root"]) / r["path"] for r in plan["episodes"]], plan
