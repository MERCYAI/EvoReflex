"""Select and bind an S1 checkpoint from a completed training run."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from evoreflex.evolve.v3.contracts import digest, file_hash, freeze, read
from evoreflex.evolve.v4.open_loop import metrics


STEPS = (1000, 2000, 3000, 4000, 5000)


def checkpoint_steps(receipt):
    """Bind the candidate grid to the scheduled round, not to files present on disk."""
    from evoreflex.evolve.adaptation.sampling import ALLOCATION, INTERVAL, round_steps
    recipe = receipt.get("recipe", {})
    steps = STEPS
    if recipe.get("retention_allocation") == ALLOCATION:
        number = receipt["frame_draws"]["train"]["settings"]["round"]
        steps = tuple(range(INTERVAL, round_steps(number) + 1, INTERVAL))
    if (receipt.get("completed_steps", steps[-1]) != steps[-1]
            or recipe.get("steps", steps[-1]) != steps[-1]
            or recipe.get("save_interval", INTERVAL) != INTERVAL):
        raise ValueError("Invalid S1 training length or checkpoint interval")
    return steps


def score_windows(directory, manifest_hash, *, nominee=None, steps=STEPS):
    folder = Path(directory) / "open_loop"
    plan = read(folder / "windows.json")
    episodes = plan["episodes"]
    if (plan["manifest_hash"] != manifest_hash or plan["horizon"] != 10
            or plan["noise_seed"] != 7 or plan["interval"] != 1000
            or len(episodes) != 40 or len({e["task_index"] for e in episodes}) != 40
            or any(len(e["starts"]) != 4 for e in episodes)):
        raise ValueError("Unexpected S1 held-out plan")
    window_id = digest(plan)
    target_id = None
    scores = []
    for step in steps:
        path = folder / f"step_{step:06d}.json"
        item = read(path)
        if (item["windows_hash"] != window_id or item["completed_steps"] != step
                or item["checkpoint_index"] != step - 1 or item["window_count"] != 160):
            raise ValueError(f"Wrong S1 evaluation identity at {step}")
        pred = np.asarray(item["predictions"], dtype=np.float64)
        target = np.asarray(item["targets"], dtype=np.float64)
        if target.shape != (160, 10, 7):
            raise ValueError(f"Incomplete S1 actions at {step}")
        mae = metrics(pred, target)["mae"]
        if mae != item["metrics"]["mae"]:
            raise ValueError(f"Stored S1 MAE differs from the actions at {step}")
        target_id = target_id or digest(item["targets"])
        if digest(item["targets"]) != target_id:
            raise ValueError("S1 targets differ across checkpoints")
        scores.append(dict(step=step, mae=mae, evaluation_hash=file_hash(path)))
        if nominee:
            loss = item["train"]["loss"]
            if type(loss) not in (float,int) or not np.isfinite(loss):
                raise ValueError("Invalid checkpoint train.loss")
            scores[-1]["loss"] = loss
    if nominee == "loss":
        winner = min(scores, key=lambda row: (row["loss"], row["step"]))
        return dict(rule="lowest_loss_then_earliest_step", windows_hash=window_id,
                    targets_hash=target_id, scores=scores, selected_step=winner["step"])
    winner = min(scores, key=lambda row: (row["mae"], row["step"]))
    return dict(rule="lowest_mae_then_earliest_step", windows_hash=window_id,
                targets_hash=target_id, scores=scores, selected_step=winner["step"])


def state_array(path, key):
    import tensorstore as ts
    store = dict(driver="ocdbt", base=(path / "train_state").resolve().as_uri() + "/")
    return ts.open(dict(driver="zarr", kvstore=store, path=key), open=True).result().read().result()


def inspect_weights(path):
    from openpi.models.model import restore_params
    from flax.traverse_util import flatten_dict
    params = flatten_dict(restore_params(path / "params", restore_type=np.ndarray))
    if not params or not all(np.isfinite(value).all() for value in params.values()):
        raise ValueError(f"Missing or nonfinite S1 weights at {path}")
    return digest(sorted(("/".join(map(str, k)), str(v.dtype), list(v.shape)) for k, v in params.items()))


def build_selection(directory):
    """Use the training environment on CPU, without running an optimizer or the simulator."""
    directory = Path(directory)
    final = read(directory / "receipt.json")
    steps = checkpoint_steps(final)
    if final["completed_steps"] != steps[-1] or final["recipe"]["protocol"] != "evoreflex_v4_2":
        raise ValueError("Expected the completed V4.2 training receipt")
    request = directory/"request.json"
    paired = request.exists() and read(request).get("config",{}).get("s1_selection")=="mae_and_loss_then_standalone800"
    result = score_windows(directory, final["manifest_hash"], nominee="mae" if paired else None, steps=steps)
    last = Path(final["checkpoint"]).resolve()
    if last.name != str(steps[-1] - 1) or not last.is_relative_to((directory / "checkpoints").resolve()):
        raise ValueError("Final S1 checkpoint outside the training run")
    shapes = None
    for row in result["scores"]:
        step = row["step"]
        path = last.parent / str(step - 1)
        if (path.is_symlink() or not read(path / "_CHECKPOINT_METADATA")["commit_timestamp_nsecs"]
                or int(state_array(path, "step")) != step):
            raise ValueError(f"Uncommitted or mismatched checkpoint at {step}")
        norms = {str(p.relative_to(path)): file_hash(p) for p in (path / "assets").rglob("norm_stats.json")}
        if not norms or norms != final["audit"]["normalization_hashes"]:
            raise ValueError(f"Changed normalization at {step}")
        signature = inspect_weights(path)
        if shapes is not None and signature != shapes:
            raise ValueError(f"Model structure changed at {step}")
        shapes = signature
        weights = {str(p.relative_to(path)): file_hash(p) for p in (path / "params").rglob("*") if p.is_file()}
        row.update(checkpoint=str(path), weights_hash=digest(weights))

    if paired:
        by_loss = min(result["scores"], key=lambda row: (row["loss"],row["step"]))
        other = dict(result,rule="lowest_loss_then_earliest_step",selected_step=by_loss["step"])
        export_nominee(directory, last, final, other, "loss_nominee.json")
        return export_nominee(directory, last, final, result, "mae_nominee.json")
    return export_nominee(directory, last, final, result, "checkpoint_selection.json")


def export_nominee(directory, last, final, result, filename):
    step = result["selected_step"]
    selected = last.parent / str(step - 1)
    updates = final.get("hgi", {}).get("head_updates", 0)
    if updates:
        from evoreflex.evolve.v4.autonomy import export_head
        expected = sum(i * final['completed_steps'] // updates < step for i in range(updates))
        head = {k: state_array(selected, "opt_state.head." + k) for k in ("w", "b")}
        state = SimpleNamespace(head=head, count=int(state_array(selected, "opt_state.count")))
        result["selected_head_hash"] = export_head(selected, state, expected)
        result["selected_head_updates"] = expected
    result.update(checkpoint=str(selected), training_receipt_hash=file_hash(directory / "receipt.json"))
    return freeze(directory / filename, result)


def bind_selection(directory, final, register, *, nominee=None):
    """Keep the full training history intact and bind the deployment to its own artifact."""
    directory = Path(directory)
    selection = read(directory / (f"{nominee}_nominee.json" if nominee else "checkpoint_selection.json"))
    if (final != read(directory / "receipt.json")
            or file_hash(directory / "receipt.json") != selection["training_receipt_hash"]):
        raise ValueError("Selection and final S1 receipt disagree")
    steps = checkpoint_steps(final)
    scores = score_windows(directory, final["manifest_hash"], nominee=nominee, steps=steps)
    if (any(selection[k] != v for k, v in scores.items() if k != "scores")
            or len(selection["scores"]) != len(steps)):
        raise ValueError("Changed S1 selection")
    parent = Path(final["checkpoint"]).resolve().parent
    for row, expected in zip(selection["scores"], scores["scores"], strict=True):
        if (any(row[k] != v for k, v in expected.items())
                or Path(row["checkpoint"]) != parent / str(row["step"] - 1)):
            raise ValueError("Changed S1 candidate")
    winner = next(row for row in selection["scores"] if row["step"] == selection["selected_step"])
    path = Path(winner["checkpoint"])
    if path != Path(selection["checkpoint"]) or path.resolve() != path:
        raise ValueError("Selected S1 checkpoint path mismatch")
    audit = dict(final["audit"], selection_hash=digest(selection), selected_step=winner["step"])
    policy = register(str(path), config_name="evoreflex_v3", load_audit=audit)
    return dict(final, checkpoint=str(path), policy=policy, audit=audit,
                final_checkpoint=final["checkpoint"], selection=selection)


def verify_selection(receipt, registry):
    steps = checkpoint_steps(receipt)
    selection = receipt["selection"]
    metric = "loss" if selection.get("rule") == "lowest_loss_then_earliest_step" else "mae"
    chosen = min(selection["scores"], key=lambda x: (x[metric], x["step"]))
    path = Path(receipt["checkpoint"])
    record = read(Path(registry) / "policies" / (receipt["policy"] + ".json"))
    weights = {k: v for k, v in record["files"].items() if Path(k).parts[0] == "params"}
    if (digest(record["files"]) != receipt["policy"] or record["load_audit"] != receipt["audit"]
            or receipt["audit"]["selection_hash"] != digest(selection)
            or [row["step"] for row in selection["scores"]] != list(steps)
            or chosen["step"] != receipt["audit"]["selected_step"]
            or path != Path(receipt["final_checkpoint"]).resolve().parent / str(chosen["step"] - 1)
            or chosen["step"] != selection["selected_step"] or chosen["checkpoint"] != str(path)
            or selection["checkpoint"] != str(path) or record["path"] != str(path)
            or chosen["weights_hash"] != digest(weights)):
        raise ValueError("Registered S1 differs from the selected checkpoint")
    updates = receipt.get("hgi", {}).get("head_updates", 0)
    if updates:
        count = sum(i * steps[-1] // updates < chosen["step"] for i in range(updates))
        head = read(path / "autonomy.json")
        if (selection["selected_head_updates"] != count or head["updates"] != count
                or head["head_hash"] != selection["selected_head_hash"]
                or selection["selected_head_hash"] != file_hash(path / "autonomy.npz")
                or record["files"]["autonomy.npz"] != selection["selected_head_hash"]):
            raise ValueError("Selected S1 and autonomy head disagree")


if __name__ == "__main__":
    import sys
    build_selection(sys.argv[1])
