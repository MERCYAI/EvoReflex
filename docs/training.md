# S1 consolidation with OpenPI

The round engine calls [`scripts/train_v3.py`](../scripts/train_v3.py) after it
freezes the training request and completes any handoff probes. V4.3 uses the
`evoreflex_v4_2` protocol schema, `fixed800` replay and the `v43_coverage_v1`
sampler. Keep the parent rounds and their replay plans in the experiment tree.

## Environment

Set `openpi_root` to a local [OpenPI](https://github.com/Physical-Intelligence/openpi)
checkout and `training_python` to its Linux Python executable. Install OpenPI,
its client, the matching LeRobot dependency, PyArrow and
`tensorboard>=2.16,<3` in this environment. The reference checkout declared
OpenPI 0.1.0, Python 3.11 or newer, Flax 0.10.2 and `jax[cuda12]` 0.5.3.
Its exact Git revision is unavailable. Check that the environment provides
`pi05_libero` and the LeRobot interface used by the dataset builder.

Run these checks from the EvoReflex root with `TRAINING_PYTHON` set to that
executable. Set `train_gpu` in the round configuration to two visible GPU IDs.
The trainer uses one process and a global batch of 32, split 16 per GPU.

```bash
"$TRAINING_PYTHON" -B -c 'from openpi.training.config import get_config
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import openpi_client, pyarrow, tensorboard
print(get_config("pi05_libero").name)'
"$TRAINING_PYTHON" -B scripts/train_v3.py --help
```

## Required inputs

- The parent checkpoint contains `params/` and
  `assets/physical-intelligence/libero/norm_stats.json`.
- `replay_root` contains 50 demonstrations for each of 40 original LIBERO
  tasks. Store one episode per `data/*/*.parquet` with `image`, `wrist_image`,
  `state`, `actions` and `task_index`. Map each task index to its instruction
  in `meta/tasks.jsonl` using the keys `task_index` and `task`.
- Each row of `meta/replay_sources.jsonl` records `path` relative to the replay
  root, `task_index`, `episode_index`, `instruction`, `length`, `sha256`,
  `original_hdf5`, `original_demo` and `source`. The catalog tracks 600 original
  demonstrations with `source` set to `existing_600`. Use `replay_catalog` to
  override the catalog path. The allocator chooses 20 demonstrations per task
  for training and reserves one more per task for open-loop diagnostics.
- `dataset_root` is a writable LeRobot cache. The frozen request references
  the round's event logs and trajectory arrays. When HGI is enabled, the
  trainer checks `hgi/summary.json` against those trajectories.

## Training and recovery

The policy uses a frozen vision encoder and LoRA ranks of 256 for the VLM and
512 for the action expert. It predicts 10 actions per window. The trainer
estimates the diagonal Fisher on 50 batches and uses an EWC coefficient of
50,000. V4.3 compacts the two camera views for training. With HGI enabled,
episodes executed entirely by Code receive a 0.5 imitation multiplier.

| Round | Updates | Training window draws | Final checkpoint directory |
| --- | ---: | ---: | --- |
| 4 | 7,000 | 224,000 | `checkpoints/evoreflex_v3/round_4/6999` |
| 5 | 9,000 | 288,000 | `checkpoints/evoreflex_v3/round_5/8999` |

For an interrupted run, set `TRAINING_DIR` to its existing training directory.
Once the original trainer has stopped, the same request can resume from the
last complete checkpoint. An existing `receipt.json` skips training.

```bash
"$TRAINING_PYTHON" -B scripts/train_v3.py --request "$TRAINING_DIR/request.json"
tensorboard --logdir "$TRAINING_DIR/tensorboard"
```

Inspect `replay_plan.json`, `dataset_manifest.json`, `frame_schedule.json` and
`parameter_audit.json` in that directory to check the realized run. Every
1,000 updates, the monitor scores four windows per held-out episode and writes
`open_loop/step_*.json`. These errors measure agreement with recorded actions.
Closed-loop task success requires a separate rollout evaluation.
The trainer reloads the final checkpoint and checks its normalization assets
before writing `receipt.json`.

The [training loop](../ops/openpi_train_v3.py) adapts OpenPI's
`scripts/train.py` under the [OpenPI license](../third_party/openpi/LICENSE).
