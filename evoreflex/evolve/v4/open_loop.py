"""Fixed, out-of-replay LIBERO windows for V4 S1 diagnostics only."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np

from ..v3.contracts import digest, file_hash, freeze

INTERVAL = 1000
WINDOWS = 4
SEED = 7


def freeze_windows(directory, audit, manifest_hash, horizon):
    """The next ranked episode of each task is excluded from both Fisher and SGD."""
    tasks = {row["task_index"]: row["task"] for row in audit["per_task"]}
    train = {row["sha256"] for row in audit["episodes"]}
    episodes = []
    for row in audit["holdout"]:
        if row["sha256"] in train or row["frames"] < WINDOWS * horizon:
            raise ValueError("Overlapping or too short S1 open-loop episode")
        starts = np.linspace(0, row["frames"] - horizon, WINDOWS, dtype=int).tolist()
        episodes.append(dict(row, prompt=tasks[row["task_index"]], starts=starts))
    if sorted(row["task_index"] for row in episodes) != sorted(tasks) or not tasks:
        raise ValueError("S1 open-loop requires one held-out episode per task")
    plan = dict(schema="s1_open_loop_v1", manifest_hash=manifest_hash, episodes=episodes,
                horizon=horizon, noise_seed=SEED, interval=INTERVAL)
    return freeze(Path(directory) / "open_loop" / "windows.json", plan)


def load_windows(source, plan):
    """Only the first observation of a window is visible to the policy."""
    import pyarrow.parquet as pq
    from PIL import Image
    from scripts.build_consolidation_dataset import resize_pad

    for row in plan["episodes"]:
        path = Path(source) / row["path"]
        if file_hash(path) != row["sha256"]:
            raise ValueError("S1 open-loop episode changed")
        table = pq.read_table(path, columns=["image", "wrist_image", "state", "actions"])
        for start in row["starts"]:
            inputs = {"prompt": row["prompt"], "observation/state": np.asarray(table["state"][start].as_py(), np.float32)}
            for key in ("image", "wrist_image"):
                with Image.open(io.BytesIO(table[key][start].as_py()["bytes"])) as image:
                    inputs["observation/" + key] = resize_pad(np.asarray(image.convert("RGB")))
            actions = table["actions"].slice(start, plan["horizon"]).to_pylist()
            yield inputs, np.asarray(actions, np.float32)


def metrics(pred, target):
    """Score unnormalized 7-D LIBERO controls, excluding all model padding."""
    if pred.shape != target.shape or pred.ndim != 3 or pred.shape[-1] != 7 or not pred.size:
        raise ValueError("Expected matching [windows, horizon, 7] actions")
    if not np.isfinite(pred).all() or not np.isfinite(target).all():
        raise FloatingPointError("Nonfinite S1 open-loop action")
    error = np.abs(pred.astype(np.float64) - target)
    return dict(mae=float(error.mean()), mse=float(np.square(error).mean()),
                xyz_mae=float(error[..., :3].mean()), rotation_mae=float(error[..., 3:6].mean()),
                gripper_accuracy=float(((pred[..., 6] > 0) == (target[..., 6] > 0)).mean()),
                first_mae=float(error[:, 0].mean()), last_mae=float(error[:, -1].mean()))


class OpenLoop:
    """Compile once. Pass live parameters explicitly so later evaluations see updates."""

    def __init__(self, source, plan, config, model_def, param_sharding, data_sharding):
        import flax.nnx as nnx
        import jax
        import openpi.transforms as transforms
        from openpi.models.model import Observation

        data = config.data.create(config.assets_dirs, config.model)
        if data.norm_stats is None or config.model.action_horizon != plan["horizon"]:
            raise ValueError("Missing S1 normalization or inconsistent open-loop horizon")
        normalize = dict(use_quantiles=data.use_quantile_norm)
        prepare = transforms.compose([*data.data_transforms.inputs,
            transforms.Normalize(data.norm_stats, **normalize), *data.model_transforms.inputs])
        self.decode = transforms.compose([*data.model_transforms.outputs,
            transforms.Unnormalize(data.norm_stats, **normalize), *data.data_transforms.outputs])

        def predict(params, observation, noise):
            model = nnx.merge(model_def, params)
            model.eval()
            return model.sample_actions(jax.random.key(plan["noise_seed"]), observation, noise=noise)

        self.predict = jax.jit(predict, in_shardings=(param_sharding, data_sharding, data_sharding))
        inputs, targets = zip(*load_windows(source, plan))
        self.targets = np.stack(targets)
        self.plan = plan
        # Keep fixed inputs on the host. One window per device limits peak memory.
        batch = jax.device_count()
        rng = np.random.default_rng(plan["noise_seed"])
        noise = rng.standard_normal((len(inputs), plan["horizon"], config.model.action_dim), dtype=np.float32)
        self.batches = []
        for start in range(0, len(inputs), batch):
            idx = np.minimum(np.arange(start, start + batch), len(inputs) - 1)
            rows = [prepare(inputs[i].copy()) for i in idx]
            obs = Observation.from_dict(jax.tree.map(lambda *values: np.stack(values), *rows))
            self.batches.append((obs, noise[idx]))

    def __call__(self, params):
        predictions = []
        for obs, noise in self.batches:
            actions = np.asarray(self.predict(params, obs, noise))
            result = self.decode({"state": np.asarray(obs.state), "actions": actions})
            predictions.append(result["actions"])
        pred = np.concatenate(predictions)[:len(self.targets)]
        return dict(windows_hash=digest(self.plan), window_count=len(pred), metrics=metrics(pred, self.targets),
                    mae_by_horizon=np.abs(pred - self.targets).mean(axis=(0, 2)).tolist(),
                    predictions=pred.tolist(), targets=self.targets.tolist())
