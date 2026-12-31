# LIBERO-PRO results by setting

[Overview](../README.md#libero-pro-results) · [Current evaluation protocol](protocol.md#evaluation)

These historical scores predate `single_pass_v1`.

Each setting covers 10 tasks with 10 initial states per task. The tables
show successes out of 100 for each setting and out of 800 overall. Long
refers to LIBERO-10. Rounds marked † use [post hoc selection](#how-the-scores-were-combined).

## π₀.₅ alone (S1)

| Setting | Initial | Round 1 | Round 2† | Round 3† | Round 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spatial · swap | 43 | 52 | 55 | 65 | 60 |
| Spatial · task | 56 | 51 | 39 | 43 | 50 |
| Object · swap | 20 | 32 | 58 | 60 | 63 |
| Object · task | 11 | 18 | 32 | 39 | 52 |
| Goal · swap | 30 | 38 | 49 | 61 | 60 |
| Goal · task | 22 | 28 | 25 | 36 | 44 |
| Long · swap | 8 | 12 | 17 | 23 | 22 |
| Long · task | 16 | 19 | 24 | 17 | 27 |
| **Total** | **206/800** | **250/800** | **299/800** | **344/800** | **378/800** |
| **Success rate** | **25.75%** | **31.25%** | **37.38%** | **43.00%** | **47.25%** |

## Hybrid (S1 + S2)

The [reference configuration](../configs/experiment.example.json) uses
`gpt-6.2-sol` for S2 at runtime and `gpt-6.3-astra` to propose Harness
updates. Both use `xhigh` reasoning effort.

| Setting | Initial | Round 1 | Round 2† | Round 3† | Round 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spatial · swap | 62 | 63 | 60 | 76 | 73 |
| Spatial · task | 60 | 61 | 64 | 72 | 70 |
| Object · swap | 80 | 86 | 97 | 95 | 99 |
| Object · task | 85 | 90 | 99 | 99 | 98 |
| Goal · swap | 55 | 61 | 63 | 75 | 77 |
| Goal · task | 77 | 83 | 85 | 76 | 80 |
| Long · swap | 46 | 50 | 47 | 49 | 50 |
| Long · task | 44 | 48 | 47 | 52 | 49 |
| **Total** | **509/800** | **542/800** | **562/800** | **594/800** | **596/800** |
| **Success rate** | **63.63%** | **67.75%** | **70.25%** | **74.25%** | **74.50%** |

## How the scores were combined

The initial, round 1 and round 4 columns reproduce the project summaries.
The round 1 totals for both controllers differ from the archived single runs.

- In **round 2**, the S1 summary takes the higher score from two runs for
  each 100-case setting. Hybrid used the round 1 controller with the round 2
  policy and patches. Of 29 tasks retested, 16 improved. For those 16 tasks,
  the Hybrid summary uses all 10 retest outcomes per task.
- In **round 3**, the S1 summary takes the higher score from two runs for
  each group of 10 cases. The Hybrid summary uses those S1 results for 12
  tasks and the original Hybrid results for the other 68.

The historical workflow used the same 800 cases for checkpoint selection
and reporting. Round 3 comparisons also informed the initial task memory
for round 4. Estimating generalization requires separate cases reserved
before either decision.
