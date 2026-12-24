"""Deterministic per-episode LeRobot v2.1 materialization for V4.3.

Each child owns a private one-episode dataset. The parent alone writes the
shared task table, episode statistics, metadata and final readiness marker.
"""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context, set_forkserver_preload
from pathlib import Path
from tempfile import TemporaryDirectory
import io
import os
import time

from evoreflex.evolve.v3.contracts import digest, file_hash, freeze, read


def layout(manifest, plan):
    if (
        manifest["manifest_hash"]
        != digest({k: v for k, v in manifest.items() if k != "manifest_hash"})
        or manifest["replay_plan_hash"] != digest(plan)
        or digest(manifest["selected"]) != plan["selection_hash"]
    ):
        raise ValueError("Dataset or replay selection changed")
    rows = []
    for row in manifest["selected"]:
        for seg in row["segments"]:
            start, end = seg["start"], seg["end"]
            if not (0 <= start < end and seg["repeats"] >= 0):
                raise ValueError("Invalid training interval")
            for _ in range(seg["repeats"]):
                rows.append((row, start, end - start))
    if sum(n for _, _, n in rows) != manifest["effective_new_frames"]:
        raise ValueError("Evolution frame count changed")
    for row, record in zip(manifest["replay"], plan["episodes"], strict=True):
        if (
            record["frames"] <= 0
            or row["task"] != record["task_index"]
            or row["sha256"] != record["sha256"]
        ):
            raise ValueError("Replay mismatch")
        rows.append((row, None, record["frames"]))
    tasks, offset = {}, 0
    for i, (r, start, n) in enumerate(rows):
        task = tasks.setdefault(r["instruction"], len(tasks))
        yield i, offset, task, n, start, r
        offset += n


def create(repo_id, root):
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    def camera():
        return dict(
            dtype="image", shape=(224, 224, 3), names=["height", "width", "channel"]
        )

    return LeRobotDataset.create(
        repo_id=repo_id,
        root=root,
        robot_type="panda",
        fps=10,
        features=dict(
            image=camera(),
            wrist_image=camera(),
            state=dict(dtype="float32", shape=(8,), names=["state"]),
            actions=dict(dtype="float32", shape=(7,), names=["actions"]),
        ),
    )


def frames(row, start, n):
    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image
    from scripts.build_consolidation_dataset import resize_pad
    from evoreflex.logs.schema import load_arrays

    if start is not None:
        root = Path(row["source"]).parent
        if (
            (root / "arrays" / (row["episode_id"] + ".npz")).resolve()
            != Path(row["arrays"]).resolve()
            or file_hash(row["source"]) != row["source_hash"]
            or file_hash(row["arrays"]) != row["arrays_hash"]
        ):
            raise ValueError("Frozen training source changed")
        a = load_arrays(root, row["episode_id"])
        for i in range(start, start + n):
            yield dict(
                image=resize_pad(a["image"][i]),
                wrist_image=resize_pad(a["wrist_image"][i]),
                state=a["state"][i].astype(np.float32),
                actions=a["action"][i].astype(np.float32),
                task=row["instruction"],
            )
    else:
        if file_hash(row["path"]) != row["sha256"]:
            raise ValueError("Frozen replay changed")
        for item in pq.read_table(row["path"], use_threads=False).to_pylist():
            images = {
                k: resize_pad(
                    np.asarray(Image.open(io.BytesIO(item[k]["bytes"])).convert("RGB"))
                )
                for k in ("image", "wrist_image")
            }
            yield dict(
                **images,
                state=np.asarray(item["state"], np.float32),
                actions=np.asarray(item["actions"], np.float32),
                task=row["instruction"],
            )


def init_worker():
    import torch
    import pyarrow as pa
    import datasets

    datasets.disable_progress_bars()
    torch.set_num_threads(1)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)


def check_table(path, job):
    import numpy as np
    import pyarrow.parquet as pq

    i, offset, task, n, _, _ = job
    expected = {
        "frame_index": np.arange(n),
        "index": np.arange(offset, offset + n),
        "episode_index": np.full(n, i),
        "task_index": np.full(n, task),
        "timestamp": (np.arange(n) / 10).astype(np.float32),
    }
    table = pq.read_table(path, columns=list(expected), use_threads=False)
    if table.num_rows != n or any(
        not np.array_equal(table[k].to_numpy(), v) for k, v in expected.items()
    ):
        raise ValueError(f"Bad episode layout at {i}")


def render(arg):
    job, repo, stage, rel = arg
    i, offset, task, n, start, row = job
    target = stage / rel
    label = row["instruction"]
    with TemporaryDirectory(dir=stage, prefix=f".worker_{i}_") as temp:
        ds = create(repo, Path(temp) / "shard")
        # Project the global LeRobot indices into this single-episode subset.
        ds.episodes = [i]
        ds.meta.info.update(total_episodes=i, total_frames=offset, total_tasks=task + 1)
        ds.meta.task_to_task_index[label] = task
        ds.meta.tasks[task] = label
        ds.episode_buffer = ds.create_episode_buffer(i)
        for frame in frames(row, start, n):
            ds.add_frame(frame)
        if ds.episode_buffer["size"] != n:
            raise ValueError(f"Length mismatch in episode {i}")
        ds.save_episode()
        table = ds.root / rel
        check_table(table, job)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(table, target)
        return i, ds.meta.episodes_stats[i]


def build(manifest, plan, repo, destination, *, workers=32):
    """Use an isolated process pool. Publish by one rename on the same volume."""
    started = time.monotonic()
    dst = Path(destination)
    ready = dict(manifest_hash=manifest["manifest_hash"], recipe=manifest["recipe"])
    jobs = list(layout(manifest, plan))
    if dst.exists():
        if read(dst / "v3_ready.json") != ready:
            raise ValueError("Conflicting existing dataset")
        return
    dst.parent.mkdir(exist_ok=True, parents=True)
    workers = min(workers, len(jobs), max(1, len(os.sched_getaffinity(0)) // 2))
    if workers < 1:
        raise ValueError("No episodes or workers")
    print(f"[Parallel dataset] {workers} workers, {len(jobs)} episodes", flush=True)
    set_forkserver_preload(
        ["lerobot.common.datasets.lerobot_dataset", "pyarrow.parquet"]
    )
    with TemporaryDirectory(dir=dst.parent, prefix=f".{dst.name}.building-") as tmp:
        stage = Path(tmp) / "dataset"
        ds = create(repo, stage)
        args = [(j, repo, stage, ds.meta.get_data_file_path(j[0])) for j in jobs]
        with ProcessPoolExecutor(
            workers, mp_context=get_context("forkserver"), initializer=init_worker
        ) as pool:
            for job, (i, stats) in zip(jobs, pool.map(render, args), strict=True):
                idx, offset, tid, n, _, r = job
                label = r["instruction"]
                if ds.meta.get_task_index(label) is None:
                    ds.meta.add_task(label)
                if (
                    idx != i
                    or ds.meta.total_episodes != i
                    or ds.meta.total_frames != offset
                    or ds.meta.get_task_index(label) != tid
                    or not (stage / args[i][3]).is_file()
                ):
                    raise ValueError(f"Out of order output at {i}")
                ds.meta.save_episode(i, n, [label], stats)
                if i == 0 or (i + 1) % 50 == 0 or i + 1 == len(jobs):
                    elapsed = time.monotonic() - started
                    print(
                        f"[Parallel dataset] {i + 1}/{len(jobs)} episodes, {offset + n} frames, "
                        f"{elapsed:.1f} s, {(offset + n) / elapsed:.1f} fps",
                        flush=True,
                    )
        if (
            {p.relative_to(stage) for p in (stage / "data").rglob("*.parquet")}
            != {Path(a[3]) for a in args}
            or ds.meta.total_frames != sum(j[3] for j in jobs)
            or len(ds.meta.episodes_stats) != len(jobs)
        ):
            raise ValueError("Dataset output incomplete")
        freeze(stage / "v3_ready.json", ready)
        if dst.exists():
            raise FileExistsError(dst)
        stage.rename(dst)
