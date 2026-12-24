"""Train the S1 policy from a frozen EvoReflex round request."""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import uuid
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evoreflex.evolve.adaptation import setting
from evoreflex.evolve.v3.contracts import digest, file_hash, freeze, read
from evoreflex.evolve.v3.training import freeze_dataset, training_recipe


def build_dataset(manifest, repo_id, output):
    """Materialize the parent rounds in manifest order before enabling coverage sampling."""
    import numpy as np
    import pyarrow.parquet as pq
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    from PIL import Image

    from evoreflex.logs.schema import load_arrays
    from scripts.build_consolidation_dataset import resize_pad

    ready = Path(output) / "v3_ready.json"
    if ready.exists():
        if read(ready)["manifest_hash"] != manifest["manifest_hash"]:
            raise ValueError("Dataset manifest changed")
        return
    if Path(output).exists():
        raise ValueError(
            "Incomplete dataset exists; preserve it and select a new output directory explicitly"
        )
    ds = LeRobotDataset.create(
        repo_id=repo_id,
        root=output,
        robot_type="panda",
        fps=10,
        features={
            "image": {"dtype": "image", "shape": (224, 224, 3), "names": ["height", "width", "channel"]},
            "wrist_image": {
                "dtype": "image",
                "shape": (224, 224, 3),
                "names": ["height", "width", "channel"],
            },
            "state": {"dtype": "float32", "shape": (8,), "names": ["state"]},
            "actions": {"dtype": "float32", "shape": (7,), "names": ["actions"]},
        },
        image_writer_threads=4,
        image_writer_processes=2,
    )
    for row in manifest["selected"]:
        if file_hash(row["source"]) != row["source_hash"] or file_hash(row["arrays"]) != row["arrays_hash"]:
            raise ValueError("Frozen training source changed")
        arrays = load_arrays(Path(row["source"]).parent, row["episode_id"])
        for interval in row["segments"]:
            for _ in range(interval["repeats"]):
                for index in range(interval["start"], interval["end"]):
                    ds.add_frame(
                        {
                            "image": resize_pad(arrays["image"][index]),
                            "wrist_image": resize_pad(arrays["wrist_image"][index]),
                            "state": arrays["state"][index].astype(np.float32),
                            "actions": arrays["action"][index].astype(np.float32),
                            "task": row["instruction"],
                        }
                    )
                ds.save_episode()
    for replay in manifest["replay"]:
        if file_hash(replay["path"]) != replay["sha256"]:
            raise ValueError("Frozen replay source changed")
        for row in pq.read_table(replay["path"]).to_pylist():
            images = {
                key: resize_pad(np.asarray(Image.open(io.BytesIO(row[key]["bytes"])).convert("RGB")))
                for key in ("image", "wrist_image")
            }
            ds.add_frame(
                {
                    **images,
                    "state": np.asarray(row["state"], np.float32),
                    "actions": np.asarray(row["actions"], np.float32),
                    "task": replay["instruction"],
                }
            )
        ds.save_episode()
    freeze(ready, dict(manifest_hash=manifest["manifest_hash"], recipe=manifest["recipe"]))


def validate_request(request, directory):
    """Check the experiment boundary and its immutable training recipe before loading JAX."""
    config = request["config"]
    protocol = config["protocol"]
    if protocol.get("schema") != "evoreflex_v4_2" or protocol.get("replay_mode", "fixed800") != "fixed800":
        raise ValueError("Expected the EvoReflex fixed800 protocol")
    if setting(config, "coverage_sampling"):
        from evoreflex.evolve.adaptation.sampling import policy

        settings = policy(config, request["round"])
        if (
            not settings
            or setting(config, "coverage_study")
            or request["round"] != protocol["rounds"]
            or not directory.resolve().is_relative_to(Path(config["experiment_root"]).resolve())
        ):
            raise ValueError("Expected a live round inside its experiment directory")
    recipe = training_recipe(True, config)
    if setting(config, "coverage_sampling") and not recipe.get("compact_pi05"):
        raise ValueError("The coverage sampler requires the upgraded training recipe")
    if request["recipe"] != recipe:
        raise ValueError("Training request recipe differs from frozen protocol")
    return recipe


def configure(config, recipe):
    """Set device and data locations before importing OpenPI or LeRobot."""
    from evoreflex.evolve.v42.resources import configure_training

    os.environ["CUDA_VISIBLE_DEVICES"] = str(config["train_gpu"])
    configure_training(os.environ, config)
    os.environ["EVOREFLEX_EWC_LAMBDA"] = str(recipe["ewc_lambda"])
    os.environ["EVOREFLEX_EWC_BATCHES"] = str(recipe["fisher_batches"])
    os.environ["HF_LEROBOT_HOME"] = config["dataset_root"]
    os.environ["WANDB_MODE"] = "disabled"
    sys.path.insert(0, str(Path(config["openpi_root"]) / "src"))


def prepare_dataset(request, directory, recipe):
    """Bind replay to the selected trajectories, then create the training and holdout sets."""
    import pyarrow.parquet as pq

    from evoreflex.evolve.v4.open_loop import freeze_windows
    from evoreflex.evolve.v41.replay import allocate

    config = request["config"]
    source = Path(config["replay_root"])
    paths, audit = allocate(request, directory, recipe)
    tasks = {
        r["task_index"]: r["task"]
        for r in map(json.loads, (source / "meta/tasks.jsonl").read_text(encoding="utf-8").splitlines())
    }
    replay = []
    for path in paths:
        task = int(pq.read_table(path, columns=["task_index"]).column("task_index")[0].as_py())
        replay.append(dict(path=str(path), task=task, instruction=tasks[task], sha256=file_hash(path)))
    manifest = freeze_dataset(
        request["events"],
        replay,
        directory / "dataset_manifest.json",
        repair_links=request["repair_links"],
        v4=True,
        config=config,
        replay_plan=audit,
    )
    windows = freeze_windows(directory, audit, manifest["manifest_hash"], recipe["action_chunk_steps"])
    stem = "evoreflex/v42_" + manifest["manifest_hash"][:16]
    repo_id = stem
    dataset_root = Path(config["dataset_root"])
    attempt = 0
    while (dataset_root / repo_id).exists() and not (dataset_root / repo_id / "v3_ready.json").exists():
        attempt += 1
        repo_id = f"{stem}_build{attempt}"
    if setting(config, "coverage_sampling"):
        from evoreflex.evolve.adaptation.parallel_dataset import build

        build(manifest, audit, repo_id, dataset_root / repo_id)
    else:
        build_dataset(manifest, repo_id, dataset_root / repo_id)
    return manifest, replay, audit, repo_id, windows


def prepare_checkpoint(request, directory, recipe, repo_id):
    """Distinguish resumable checkpoints from partial initialization."""
    from evoreflex.evolve.v3.openpi_adapter import build_config
    from evoreflex.evolve.v42.resources import fisher_only

    checkpoint_base = directory / "checkpoints"
    experiment = "round_" + str(request["round"])
    checkpoint_dir = checkpoint_base / "evoreflex_v3" / experiment
    existing = checkpoint_dir.exists() and any(
        p.name.isdigit() and (p / "params").is_dir() for p in checkpoint_dir.iterdir()
    )
    if not existing and (checkpoint_dir / "v3_ewc/ready.json").is_file():
        existing = fisher_only(checkpoint_dir, recipe)
    if checkpoint_dir.exists() and not existing:
        # No completed checkpoint exists. Preserve failed initialization instead of overwriting it.
        checkpoint_dir.rename(checkpoint_dir.with_name(experiment + "_incomplete_" + uuid.uuid4().hex[:8]))
    training_config = build_config(
        request["parent_checkpoint"],
        repo_id=repo_id,
        output=checkpoint_base,
        experiment=experiment,
        resume=existing,
        recipe=recipe,
    )
    return replace(training_config, fsdp_devices=1), checkpoint_dir


def build_schedule(request, directory, recipe, training_config, manifest, replay, audit, repo_id):
    """Draw the Fisher and training plans independently from the same frozen layout."""
    from evoreflex.evolve.v4.hgi import (
        HGI,
        head_schedule,
        loss_weights,
        verified_summary,
    )
    from evoreflex.evolve.v4.schedule import BALANCED_ALLOCATION, frame_plan

    config = request["config"]
    episode_meta = Path(config["dataset_root"]) / repo_id / "meta" / "episodes.jsonl"
    rows = [json.loads(line) for line in episode_meta.read_text(encoding="utf-8").splitlines()]
    sources = [
        seg.get("source", r["split"])
        for r in manifest["selected"]
        for seg in r["segments"]
        for _ in range(seg["repeats"])
    ] + ["replay"] * len(replay)
    phases = [
        seg["phase"] for r in manifest["selected"] for seg in r["segments"] for _ in range(seg["repeats"])
    ] + ["replay"] * len(replay)
    if [r["episode_index"] for r in rows] != list(range(len(sources))):
        raise ValueError("LeRobot episode order differs from frozen layout")
    lengths = [r["length"] for r in rows]
    expected = [
        seg["end"] - seg["start"]
        for r in manifest["selected"]
        for seg in r["segments"]
        for _ in range(seg["repeats"])
    ]
    if lengths[: len(expected)] != expected:
        raise ValueError("Training segments differ from the realized frame layout")
    hgi_config = HGI.parse(config)
    if lengths[len(expected) :] != [e["frames"] for e in audit["episodes"]]:
        raise ValueError("Replay frame layout mismatch")
    options = dict(replay_without_replacement=audit["dynamic"])
    if hgi_config.enabled:
        summary = verified_summary(directory / "hgi", manifest["selected"], request)
        options["hgi"] = True
    schedule_path = directory / "frame_schedule.json"
    options["intervals"] = [seg for row in manifest["selected"] for seg in row["segments"]] + [
        {"task": str(row["task"]), "executor": "replay"} for row in replay
    ]
    # Keep a previously frozen schedule when resuming an existing checkpoint.
    balanced_training = (
        recipe.get("retention_allocation")
        or not schedule_path.exists()
        or read(schedule_path)["distribution"]["train"].get("source_allocation") == BALANCED_ALLOCATION
    )
    plans, distribution = {}, {}
    for key, n, seed in (
        ("fisher", recipe["fisher_batches"], 1234),
        ("train", recipe["steps"], training_config.seed),
    ):
        # Resume exactly within a round and vary the draws across rounds.
        seed += request["round"] - 1
        sampling_options = dict(options, balanced=True) if key == "train" and balanced_training else options
        if key == "train" and recipe.get("retention_allocation"):
            sampling_options = dict(options, balanced=True, retention=True)
            if setting(config, "coverage_sampling"):
                from evoreflex.evolve.adaptation.integration import options as coverage_options

                sampling_options.update(coverage_options(manifest["selected"], replay, request))
        plans[key], distribution[key] = frame_plan(
            lengths,
            sources,
            n * recipe["batch_size"],
            seed=seed,
            fractions=recipe.get("frame_percent"),
            cap=recipe.get("max_new_frame_draws"),
            phases=phases,
            **sampling_options,
        )
    if audit["demand"] is not None and distribution["train"]["draws"]["replay"] != audit["demand"]:
        raise ValueError("Training draw schedule disagrees with frozen plan")
    if setting(config, "coverage_sampling"):
        from evoreflex.evolve.adaptation.integration import verify

        verify(distribution["train"], config)
    hgi, audit_hgi = None, {}
    if hgi_config.enabled:
        from evoreflex.evolve.v4.autonomy import load_labels
        from evoreflex.evolve.adaptation.imitation import code_weight

        weights, weight_info = loss_weights(
            manifest["selected"],
            plans["train"],
            summary,
            hgi_config.alpha,
            pure_code_weight=code_weight(config, request["round"]),
        )
        if "pure_code_weight" in weight_info:
            print(
                "Pure Code action loss",
                {k: v for k, v in weight_info.items() if k.startswith("pure_code_")},
                flush=True,
            )
        labels = summary["labels"] if hgi_config.autonomy_weight else []
        schedule = head_schedule(len(labels), recipe["steps"], hgi_config.head_epochs, training_config.seed)
        hgi = dict(
            weights=weights,
            schedule=schedule,
            coefficient=hgi_config.autonomy_weight,
            labels=load_labels(training_config, manifest["selected"], labels) if labels else [],
        )
        audit_hgi = dict(
            hgi=dict(
                settings=asdict(hgi_config),
                summary_hash=digest(summary),
                history=summary["history"],
                executions=summary["executions"],
                head_updates=len(schedule),
                head_schedule_hash=digest(schedule),
                continuation_steps=summary["continuation_steps"],
                replayed_steps=summary["replayed_steps"],
                labels=len(summary["labels"]),
                **weight_info,
            )
        )
    freeze(
        schedule_path,
        dict(
            manifest_hash=manifest["manifest_hash"],
            sources=sources,
            lengths=lengths,
            distribution=distribution,
            **audit_hgi,
        ),
    )
    return lengths, plans, distribution, hgi, audit_hgi


def main(request_path):
    request_path = Path(request_path).resolve()
    request, directory = read(request_path), request_path.parent
    config = request["config"]
    recipe = validate_request(request, directory)
    if (directory / "receipt.json").exists():
        return

    configure(config, recipe)
    from evoreflex.evolve.v3.openpi_adapter import audit_trainable
    from evoreflex.evolve.v41.dependencies import prepare_monitor

    monitor_type = prepare_monitor(config)
    manifest, replay, audit, repo_id, windows = prepare_dataset(request, directory, recipe)
    training_config, checkpoint_dir = prepare_checkpoint(request, directory, recipe, repo_id)
    from ops import openpi_train_v3 as trainer

    lengths, plans, distribution, hgi, audit_hgi = build_schedule(
        request, directory, recipe, training_config, manifest, replay, audit, repo_id
    )

    def audit_state(state):
        freeze(directory / "parameter_audit.json", audit_trainable(training_config, state))

    with closing(monitor_type(directory, Path(config["replay_root"]), windows)) as monitor:
        head_hash = trainer.main(
            training_config,
            lengths=lengths,
            plans=plans,
            hgi=hgi,
            monitor=monitor,
            compact=bool(recipe.get("compact_pi05")),
            audit_state=audit_state,
        )
    if hgi is not None:
        audit_hgi["hgi"]["head_hash"] = head_hash
    # OpenPI uses a zero-based loop index for the completed update.
    final = checkpoint_dir / str(recipe["steps"] - 1)
    if not (final / "params").is_dir():
        raise ValueError(f"Missing final checkpoint after {recipe['steps']} updates")
    from openpi.policies import policy_config

    loaded = policy_config.create_trained_policy(training_config, final)
    if loaded is None:
        raise ValueError("Checkpoint did not load")
    norms = sorted((final / "assets").rglob("norm_stats.json"))
    if not norms:
        raise ValueError("Checkpoint normalization assets missing")
    parameter_audit = read(directory / "parameter_audit.json")
    freeze(
        directory / "receipt.json",
        dict(
            checkpoint=str(final),
            completed_steps=recipe["steps"],
            recipe=recipe,
            **audit_hgi,
            manifest_hash=manifest["manifest_hash"],
            dataset_repo_id=repo_id,
            frame_draws=distribution,
            audit={
                **parameter_audit,
                "checkpoint_loadable": True,
                "normalization_verified": True,
                "normalization_hashes": {str(p.relative_to(final)): file_hash(p) for p in norms},
            },
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--request",
        required=True,
        type=Path,
        help="Path to the training/request.json produced by the round engine",
    )
    main(parser.parse_args().request)
