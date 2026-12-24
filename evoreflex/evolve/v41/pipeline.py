"""Freeze selections before the fork. Resume an arm by its own immutable journal key."""

import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from ..v3.contracts import digest, file_hash, freeze
from .replay import catalog


def prewarm(backend, rows, folder, policy):
    # Only read and hash immutable data here. Final eligibility depends on both waves.
    if not hasattr(backend, "config"):
        return
    config = backend.config
    index, tasks = catalog(config)
    sources = []
    for r in rows:
        if r["source_split"] != "discovery" or r["condition"]["policy"] != policy:
            raise ValueError("Mixed policy in Discovery preflight")
        if r["success"]:
            if file_hash(Path(r["episode_file"])) != r["source_hash"]:
                raise ValueError("Modified Discovery source")
            from evoreflex.logs.schema import read_episodes

            from ..v4.supervision import evidence

            path = Path(r["episode_file"]).parent
            (ep,) = read_episodes(path)
            arrays = path / "arrays" / (ep.episode_id + ".npz")
            if file_hash(arrays) != r["arrays_hash"]:
                raise ValueError("Modified synchronized Discovery arrays")
            sources.append(
                dict(
                    event=r["event_id"],
                    episode=r["source_hash"],
                    arrays=r["arrays_hash"],
                    preliminary=evidence(ep.agent_trace, True),
                )
            )
    source = Path(config["replay_root"])
    for item in index:
        if file_hash(source / item["path"]) != item["sha256"]:
            raise ValueError("Replay changed while warming the file cache")
    freeze(folder / "replay_index.json", index)
    freeze(
        folder / "cache_inventory.json",
        dict(
            policy=policy,
            recipe=digest(config),
            sources=sources,
            replay_catalog=digest(index),
            tasks=digest(tasks),
        ),
    )


@contextmanager
def overlap_prepare(engine, discovery, folder, policy):
    if not getattr(engine, "v41", False):
        yield
        return
    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(prewarm, engine.backend, discovery, folder, policy)
        yield
        task.result()


def sample_memory(devices, stop, peaks):
    # Device-level readings are explicitly labeled. No process enumeration.
    while devices and not stop.is_set():
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "-i",
                    ",".join(devices),
                    "--query-gpu=index,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=4,
                check=True,
            )
            for line in result.stdout.splitlines():
                gpu, mib = map(str.strip, line.split(","))
                peaks[gpu] = max(peaks.get(gpu, 0), int(mib))
        except (OSError, subprocess.SubprocessError, ValueError):
            return
        stop.wait(3)


def timed(folder, key, function, binding, devices=()):
    run = uuid.uuid4().hex
    base = folder / "branches" / key
    started = time.time()
    stop = threading.Event()
    peaks = {}
    worker = threading.Thread(target=sample_memory, args=(devices, stop, peaks), daemon=True)
    freeze(base / (run + ".start.json"), dict(input=binding, started=started))
    ok = False
    worker.start()
    value = None
    try:
        value = function()
        ok = True
        return value
    finally:
        finish = time.time()
        stop.set()
        worker.join(timeout=5)
        count = (
            value[3]
            if key == "integration" and isinstance(value, (list, tuple)) and len(value) == 4
            else None
        )
        freeze(
            base / (run + ".end.json"),
            dict(
                input=binding,
                finished=finish,
                ok=ok,
                seconds=finish - started,
                shared_device_peak_mib=peaks or None,
                interaction_episodes=count,
                interactions_per_wall_hour=3600 * count / (finish - started)
                if count and finish > started
                else None,
            ),
        )


def execute(engine, folder, number, policy, merge_input, integrate, train_input, train):
    # Never pass training outputs to integration or integration rows to the trainer.
    backend = engine.backend
    par = engine.protocol.parallel and not getattr(backend, "force_serial", False)
    config = getattr(backend, "config", {})
    devices = sorted(
        {c["env"]["CUDA_VISIBLE_DEVICES"] for c in config.get("policy_commands", [])}
        | (set(str(config["train_gpu"]).split(",")) if "train_gpu" in config else set())
    )

    def branch(key, payload, fn):
        return engine.journal.operation(
            f"r{number}/{key}", payload, lambda: timed(folder, key, fn, digest(payload), devices)
        )

    def fit():
        receipt = branch("train", train_input, train)
        backend.verify_training(receipt)
        return receipt

    def combine():
        return branch("integration", merge_input, integrate)

    identity = dict(training=digest(train_input), integration=digest(merge_input))
    freeze(folder / "branches" / "inputs.json", identity)
    if not par:
        draft = combine()
        receipt = fit()
    else:
        # V4.2 gives both parent endpoints to the frozen HGI trials. Only after
        # all trials finish does the integration branch acquire the second server.
        if getattr(engine, "v42", False) and hasattr(backend, "prepare_hgi"):
            timed(folder, "hgi", lambda: backend.prepare_hgi(train_input, folder / "training"),
                  identity["training"], devices)
        # A failed arm never cancels a successful peer. ThreadPoolExecutor joins both.
        if hasattr(backend, "split_services"):
            backend.split_services(policy)
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                merged = pool.submit(combine)
                trained = pool.submit(fit)
                draft, receipt = merged.result(), trained.result()
        finally:
            if hasattr(backend, "join_services"):
                backend.join_services()
    freeze(
        folder / "branches" / "joined.json",
        dict(**identity, merge_result=digest(draft), training_result=digest(receipt)),
    )
    return draft, receipt
