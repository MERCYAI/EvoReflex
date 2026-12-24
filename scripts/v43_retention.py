"""Compare two S1 policies on matched, held-out cases from original LIBERO."""

import argparse
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evoreflex.envs.libero_env import MAX_STEPS
from evoreflex.evolve.v3.contracts import digest, freeze


def collect(folder):
    """Read one JSONL file or a tree of episodes.jsonl files."""
    folder = Path(folder)
    cases = {}
    policies = set()
    allowed = {"libero_spatial", "libero_object", "libero_goal", "libero_10"}
    files = sorted(folder.rglob("episodes.jsonl")) if folder.is_dir() else [folder]
    for p in files:
        with p.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                key = (
                    r["task_suite"],
                    r["task_id"],
                    r["init_state_index"],
                    r["seed"],
                    r["task_instruction"],
                )
                if (
                    key in cases
                    or key[0] not in allowed
                    or type(key[2]) is not int
                    or key[2] < 0
                    or r["vlm_calls"]
                    or r["interventions"]
                    or r["harness_version"] != "none"
                    or type(r["success"]) is not bool
                    or r.get("perturbation")
                    or not r["policy_version"]
                    or r["exit_reason"] != ("task_done" if r["success"] else "step_budget")
                    or not 0 < r["num_steps"] <= MAX_STEPS[key[0]]
                    or (not r["success"] and r["num_steps"] != MAX_STEPS[key[0]])
                ):
                    raise ValueError(
                        "Expected unique, unassisted original LIBERO cases at native horizon"
                    )
                policies.add(r["policy_version"])
                cases[key] = r["success"]
    if not cases or len(policies) != 1:
        raise ValueError("Expected a single measured policy")
    return policies.pop(), cases


def compare(reference, current, number):
    """Produce one V4.3 retention record for a completed round."""
    ref, base = collect(reference)
    pol, results = collect(current)
    if ref == pol or base.keys() != results.keys():
        raise ValueError("Use distinct policy versions on exactly matched cases")
    return dict(
        round=number,
        arm="s1",
        benchmark="LIBERO",
        independent=True,
        reference_policy=ref,
        policy=pol,
        case_hash=digest(sorted(results)),
        reference_case_hash=digest(sorted(base)),
        n=len(results),
        successes=sum(results.values()),
        reference_successes=sum(base.values()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Reference JSONL file or directory of episodes.jsonl files.",
    )
    p.add_argument(
        "--current",
        type=Path,
        required=True,
        help="Current JSONL file or directory of episodes.jsonl files.",
    )
    p.add_argument("--round", type=int, choices=range(1, 5), required=True)
    p.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination JSON file. Existing records must match.",
    )
    p.add_argument(
        "--independent",
        action="store_true",
        required=True,
        help="Confirm the cases were held out from training, selection and proposals.",
    )
    args = p.parse_args()
    result = compare(args.reference, args.current, args.round)
    freeze(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
