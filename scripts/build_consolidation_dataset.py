"""OpenPI image preprocessing and task-balanced replay selection."""

from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import numpy as np

RES = 224


def resize_pad(img: np.ndarray) -> np.ndarray:
    from openpi_client import image_tools

    return image_tools.convert_to_uint8(image_tools.resize_with_pad(img, RES, RES))


def file_sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_replay_episodes(
    src: pathlib.Path, count: int, seed: int, *, holdout_per_task: int = 0
):
    """Select complete demonstrations evenly across every declared source task."""
    import pyarrow.parquet as pq

    if type(count) is not int or count < 0:
        raise ValueError("replay_episodes must be a nonnegative integer")
    if type(holdout_per_task) is not int or holdout_per_task < 0:
        raise ValueError("holdout_per_task must be a nonnegative integer")
    src = pathlib.Path(src).resolve()
    audit = {
        "algorithm": "task_balanced_sha256_v1",
        "source": str(src),
        "seed": seed,
        "requested_episodes": count,
        "selected_episodes": 0,
        "selected_frames": 0,
        "per_task": [],
        "episodes": [],
    }
    if count == 0:
        return [], audit
    tasks_path = src / "meta/tasks.jsonl"
    task_rows = [
        json.loads(line) for line in tasks_path.read_text().splitlines() if line.strip()
    ]
    tasks = {row["task_index"]: row["task"] for row in task_rows}
    if not tasks or len(tasks) != len(task_rows):
        raise ValueError("replay task metadata must contain unique task indices")
    if count < len(tasks):
        raise ValueError(
            f"{count} replay episodes cannot cover all {len(tasks)} source tasks"
        )
    groups, seen = collections.defaultdict(list), set()
    for path in sorted(src.glob("data/*/*.parquet")):
        parquet = pq.ParquetFile(path)
        if parquet.metadata.num_rows < 1:
            raise ValueError(f"empty replay episode: {path}")
        columns = parquet.read(columns=["task_index", "episode_index"]).to_pydict()
        task_ids, episode_ids = (
            set(columns["task_index"]),
            set(columns["episode_index"]),
        )
        if len(task_ids) != 1 or len(episode_ids) != 1:
            raise ValueError(
                f"replay file must contain one task and one episode: {path}"
            )
        task_id, episode_id = next(iter(task_ids)), next(iter(episode_ids))
        if task_id not in tasks or episode_id in seen:
            raise ValueError(f"unknown replay task or duplicate episode index: {path}")
        seen.add(episode_id)
        groups[task_id].append(
            {
                "path": path.relative_to(src).as_posix(),
                "task_index": task_id,
                "episode_index": episode_id,
                "frames": parquet.metadata.num_rows,
            }
        )

    def rank(value):
        return hashlib.sha256(
            json.dumps([seed, value], separators=(",", ":")).encode()
        ).hexdigest()

    quota, remainder = divmod(count, len(tasks))
    extra_tasks = set(sorted(tasks, key=rank)[:remainder])
    chosen = []
    for task_id in sorted(tasks):
        needed = quota + int(task_id in extra_tasks)
        available = groups[task_id]
        required = needed + holdout_per_task
        if len(available) < required:
            raise ValueError(
                f"replay task {task_id} has {len(available)} episodes; requires {required}"
            )
        ranked = sorted(available, key=lambda entry: rank([task_id, entry["path"]]))
        selected = ranked[:needed]
        if holdout_per_task:
            audit.setdefault("holdout", []).extend(ranked[needed:required])
        chosen.extend(selected)
        audit["per_task"].append(
            {
                "task_index": task_id,
                "task": tasks[task_id],
                "available": len(available),
                "selected": len(selected),
                "frames": sum(entry["frames"] for entry in selected),
            }
        )
    for entry in chosen + audit.get("holdout", []):
        entry["sha256"] = file_sha256(src / entry["path"])
    audit.update(
        tasks_metadata_sha256=file_sha256(tasks_path),
        selected_episodes=len(chosen),
        selected_frames=sum(x["frames"] for x in chosen),
        episodes=chosen,
    )
    return [src / entry["path"] for entry in chosen], audit
