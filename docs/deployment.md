# Continuing a V4.3 round

The live entry point continues one completed release on Linux. The
[offline example](../README.md#try-it-offline) works from a clean checkout.
Live execution additionally needs a trusted predecessor archive, a configured
simulator, model weights and access to the configured inference service.

## Required inputs

| Input | What the runner checks |
| --- | --- |
| Parent run | Release and completion records, replay plans, bridge receipts, learning events and the policy and Harness artifact registries |
| Memory | Round 4 expects round 3's `M_revised.json` and `route_next_revised.json`. Round 5 expects round 4's `M_next.json` and `route_next.json`. |
| LIBERO-PRO | Local checkout, simulator config and an [audited initial-state inventory](../evoreflex/evolve/init_inventory.py) covering the discovery and report indices |
| Policy and replay | Accessible checkpoint and normalization data, plus a catalog of 2,000 original LIBERO demonstrations. See [training](training.md). |
| Inference | An OpenAI-compatible endpoint accepting the configured multimodal requests, model identifiers and reasoning effort |

The [continuation checks](../evoreflex/evolve/v42/continuation.py) bind the
reference lineage, including the round 2 deployment receipt for the 3,000-step
policy with eight patches. Preserve the paths referenced by the predecessor
archive, including episode arrays and historical Harness files. A policy
checkpoint alone cannot reconstruct this history.

The round 3 prior can be reconstructed from complete matched records with
[`revision.build`](../evoreflex/evolve/v43/revision.py). Its inputs are the
round directory, the hybrid report directory, the paired S1 report directory
and the deployment receipt. Keep these retrospective decisions distinct from
the original report when comparing releases.

## Configure the deployment

1. Install the client package from this checkout with
   `python -m pip install -e ".[runtime]"`. Install the simulator dependencies
   for your LIBERO-PRO checkout and the matching OpenPI client into this
   environment. Prepare a separate [OpenPI environment](training.md) for
   serving and training.
2. Copy [`configs/v43.example.json`](../configs/v43.example.json) outside the
   repository. Replace the placeholder paths, interpreter paths in both
   policy commands and the audited benchmark identity. The preparation step
   resolves the actual initial checkpoint, policy config and Harness from the
   predecessor's release.
3. Choose a separate directory for each round. For a stage named
   `$STAGE`, use absolute paths `$STAGE/v43_live` for `experiment_root` and
   `$STAGE/v43_live/datasets` for `dataset_root`. Store the input config
   outside the experiment root. The example assigns GPUs 0 and 1 to training
   and GPUs 2 and 3 to two loopback policy services with 20 collector slots
   each. Verify that the assigned devices and ports are free.
4. Set `protocol.rounds` to the target round and `v43_train_steps` to its
   budget. Use 4 and 7000 for the round 3 parent, or 5 and 9000 for the round
   4 parent. The field `evoreflex_v4_2` identifies the shared wire schema.
   The `v43_sampling` switch activates the V4.3 training and memory path.
5. Supply `ASTRA_API_KEY` and `ASTRA_BASE_URL` through the process environment.
   The model names are deployment identifiers. Check availability and review
   the [local budget assumptions](../evoreflex/evolve/v42/budget.py) before
   enabling live execution. Local estimates can differ from provider billing.
   Live calls can transmit observations, task text and skill context to the
   configured service.

Set `CONFIG` to your JSON path and `PARENT_RUN` to the previous run directory
containing `round_3/` or `round_4/`. Run these commands from the repository
root in the client environment.

```bash
python -m evoreflex plan --config "$CONFIG"
```

After reviewing the plan, set `live_enabled` to `true` in your local config.
Preparation validates the parent and writes the seed, inherited memory,
discovery plan and frozen configuration under `$STAGE`. It starts no services.

```bash
python -m evoreflex prepare --config "$CONFIG" --parent-run "$PARENT_RUN"
```

The following commands start live workloads and can incur API charges.
Use the frozen configuration printed by the preparation step. Keep the
source checkout and input artifacts stable across restarts.

```bash
python -m evoreflex run --config "$STAGE/live.json"
python -m evoreflex report --config "$STAGE/live.json"
```

The run writes to `$STAGE/v43_live/run`. Inspect the target round's
`release.json` and `complete.json` before reporting. The report command
requires a completed round. See the [evaluation protocol](protocol.md#evaluation)
for the interpretation of the two arms.

## Optional retention measurements

For each previously completed round, compare distinct standalone policies
on exactly matched, independently held-out cases from original LIBERO. The
inputs can be JSONL files or directories containing `episodes.jsonl`.

```bash
python -m scripts.v43_retention --round 3 --independent \
  --reference "$REFERENCE" --current "$CURRENT" --output "$STAGE/retention-r3.json"
```

Include the resulting JSON objects in the input config's `v43_retention`
array in ascending round order before preparation. Leave the array empty if
there are no eligible measurements.
