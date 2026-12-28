# EvoReflex

**Learning when a robot can act on its own**

EvoReflex pairs a fast vision-language-action policy (**S1**, π₀.₅) with a
vision-language agent (**S2**) that can inspect the scene, use robot skills
and return control to S1. Each round updates the policy and the **Harness**
that defines S2's skills and prompts. Task memory **M** learns when to start
with S1 alone, offer recovery support or use the hybrid controller.

[Framework (PDF)](docs/assets/framework.pdf) · [Results](#libero-pro-results) · [Offline example](#try-it-offline) · [Protocol](docs/protocol.md) · [Training](docs/training.md) · [Live deployment](docs/deployment.md)

[![EvoReflex recovery and learning. S2 helps S1 grasp a bowl. Balanced discovery informs policy training, Harness updates and task routing.](docs/assets/framework.png)](docs/assets/framework.pdf)

## LIBERO-PRO results

Each score counts successes across 800 development cases covering four
LIBERO suites and two perturbations. The reference workflow also uses
these cases to select checkpoints and inform task routing.

| Stage | π₀.₅ alone (S1) | Hybrid (S1 + S2) |
| --- | ---: | ---: |
| Initial | 206/800 (25.75%) | 509/800 (63.63%) |
| Round 1 | 250/800 (31.25%) | 542/800 (67.75%) |
| Round 2† | 299/800 (37.38%) | 562/800 (70.25%) |
| Round 3† | 344/800 (43.00%) | 594/800 (74.25%) |
| **Round 4** | **378/800 (47.25%)** | **596/800 (74.50%)** |

† Both scores in rounds 2 and 3 reflect post hoc selection by setting or task.

[Results by setting and aggregation details](docs/results.md) · [Evaluation protocol](docs/protocol.md#evaluation)

## Try it offline

From the repository root, run the example with Python 3.10 or later. It uses
the standard library and synthetic trajectories. No credentials, model
downloads or simulator setup are required.

```bash
python -m examples.preview --round 4
python -m examples.preview --round 5 --json
```

The example builds a balanced discovery plan with empty history, checks the
training schedule and shows how one safety event changes the route for a
task. The counts describe the synthetic inputs. They do not measure robot
success.

To inspect the reference configuration and run the tests in a virtual environment:

```bash
python -m pip install -e ".[test]"
python -m evoreflex plan
python -m pytest -q
```

The default command only prints a plan. Live runs require a Linux deployment
and an existing predecessor release. The [deployment guide](docs/deployment.md)
describes the required artifacts and separates preparation, training and reporting.

## What changes between rounds?

| Component | Decision | Implementation |
| --- | --- | --- |
| S1 policy | Which verified action windows to imitate and how much original LIBERO data to replay | [Coverage sampler](evoreflex/evolve/adaptation/sampling.py) · [Training loop](ops/openpi_train_v3.py) |
| Harness | Which proposed corrections survive paired retests and integration checks | [Proposal review](evoreflex/evolve/v42/review.py) · [Release](evoreflex/evolve/v42/release.py) |
| Task memory | Whether to start with S1 alone, S1 with recovery available, or the hybrid controller | [Evidence](evoreflex/evolve/adaptation/memory.py) · [Transitions](evoreflex/evolve/adaptation/inheritance.py) |

## Source layout

- [`evoreflex/harness`](evoreflex/harness) implements the controller, skill interface and handoff checks.
- [`evoreflex/envs`](evoreflex/envs) and [`evoreflex/logs`](evoreflex/logs) connect observations to episode records.
- [`evoreflex/evolve/adaptation`](evoreflex/evolve/adaptation) implements coverage sampling, imitation weights and task memory.
- [`configs`](configs) contains the reference collection profile, baseline Harness and an offline-by-default deployment template.

This source release excludes model weights, benchmark data, run histories,
service credentials and generated reports. The π₀.₅ training adapter builds on
[OpenPI](https://github.com/Physical-Intelligence/openpi). Its adapted portions
are covered by the [upstream Apache 2.0 license](third_party/openpi/LICENSE).
