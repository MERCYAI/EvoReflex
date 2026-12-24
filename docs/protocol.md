# EvoReflex protocol

[Overview](../README.md) · [Collection profile](../configs/collection.json) · [Training](training.md)

## Balanced discovery

The benchmark crosses four LIBERO suites (`spatial`, `object`, `goal` and
`10`) with two perturbations (`swap` and `task`) and ten tasks per setting.
For each of the 80 groups, the sampler selects four distinct initial states
from indices 0–9. The reference seed is 7.

| Selection purpose | S1-first | Hybrid |
| --- | ---: | ---: |
| Coverage | 1 | 1 |
| Difficulty | 1 | 1 |

This gives 160 S1-first and 160 hybrid discovery episodes. The two arms see
different initial states within a group. Their per-task counts provide a
routing signal. Paired retests serve a separate purpose, checking proposed
Harness changes on matched cases.

S1-first starts with the policy under the native task horizon. The controller
may then spend up to 400 additional steps on recovery. A recovered episode
does not count as autonomous S1 success. The memory code checks the native
outcome, S2 calls, executed actions, safety events and skill errors.

## Task memory

The previous release contributes one recommendation per task. Round 4 reads
the revised round 3 table. Round 5 reads round 4's released table. Discovery
supplies the evidence for the new statistics, with older rounds discounted by
0.7 per round. A different policy contributes a factor of 0.5. Controller and
relevant patch differences can each contribute another factor of 0.8.

| Route | Initial behavior | Example transition |
| --- | --- | --- |
| `hybrid` | S2 can inspect and coordinate execution from the start | Repeated autonomous wins can promote the task to S1-first. |
| `s1_first` | S1 gets the first attempt and can receive recovery support | Four autonomous wins over two rounds plus a sustained advantage can promote the task to S1-only. |
| `s1_only` | Run S1 without S2 | A missed native attempt restores S1-first support. |

The transition rule uses two consecutive rounds. A safety or skill veto in the
latest evidence selects hybrid directly. See [native success and weights](../evoreflex/evolve/adaptation/memory.py)
and [the complete transition conditions](../evoreflex/evolve/adaptation/inheritance.py).

## Policy consolidation

[Supervision](../evoreflex/evolve/v42/learning.py) checks successful trajectories
and identifies supported action prefixes. The working set keeps up to ten
trajectories per task. The trainer uses valid ten-action windows, with at least
15 steps in an admitted segment.

For a draw budget *D*, let *N* count available evolution windows and *F* count
current-round correction and development windows. The initial evolution
target is *N + F* clipped to 25–60% of *D*. A retention adjustment can shift
more draws to replay. Each selected trajectory gets coverage by update 1,000.
The sampler uses distinct windows first and allows at most two draws per
evolution window. Replay fills unused capacity.

Optional retention feedback uses matched, independently measured S1 results
on original LIBERO. A drop larger than three percentage points adds five
points of replay, up to 35. Other measurements reduce that adjustment by
five points toward zero. With no records the adjustment is zero.

Handoff probes cover up to 20 cases, four points per case and three
continuations per point. Training uses the resulting handoff signal and a
0.5 imitation multiplier for episodes executed entirely by code. See the
[training guide](training.md) for data formats and checkpoint diagnostics.

## Evaluation

Three different collections each have a count of 800.

| Collection | Construction | Use |
| --- | --- | --- |
| Replay | 40 original LIBERO tasks × 20 demonstrations | S1 training |
| Standalone selection | 80 LIBERO-PRO groups × 10 starts | Choose between the lowest-MAE and lowest-loss nominees |
| Per-arm report | The same 80 groups × 10 starts | Compare standalone and hybrid on fixed cases |

[Selection](../evoreflex/evolve/v42/selection800.py) evaluates each distinct
nominee once, ranks by standalone successes, then by lower MAE and earlier
step. [Reporting](../evoreflex/evolve/v42/release.py) uses initial states
10–19 and runs separately after release. Each arm has 800 cases.

The round 3 starting prior is retrospective. It compares two S1 runs with
the hybrid report at task level. The inherited table retains recommendations
while the new statistics come from discovery. Both this prior and the
checkpoint selection procedure matter when interpreting report scores. For
an independent test, reserve additional cases before selection or routing
calibration and keep their outcomes out of those decisions.
