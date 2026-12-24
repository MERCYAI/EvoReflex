"""Preview one EvoReflex round offline with synthetic trajectories and task statistics."""

import argparse
import json
from collections import Counter

from evoreflex.evolve.v3.sampling import build_plan
from evoreflex.evolve.v4.schedule import frame_plan
from evoreflex.evolve.v42 import Protocol
from evoreflex.evolve.adaptation import inheritance, integration, sampling


def coverage(number, seed, tasks):
    """Construct a toy window pool and check the resulting schedule."""
    config = {"coverage_sampling": True, "protocol": {"rounds": number}}
    sources, lengths, intervals = [], [], []
    # One segment per source and task, plus 20 replay episodes per replay task.
    for source, windows in (
        ("discovery", 300),
        ("correction", 130),
        ("development", 70),
    ):
        for task in range(tasks):
            sources.append(source)
            lengths.append(
                windows + 9
            )  # A 10-action window needs nine trailing actions.
            intervals.append(
                dict(
                    task=f"task-{task}",
                    trajectory_id=f"{source}/{task}",
                    origin_round=number,
                    independent=False,
                    retention_risk=False,
                    purpose="new",
                )
            )
    for episode in range(800):
        sources.append("replay")
        lengths.append(109)
        intervals.append(dict(task=f"replay-{episode // 20}", executor="replay"))

    _, plan = frame_plan(
        lengths,
        sources,
        sampling.round_steps(number) * sampling.BATCH,
        seed=seed,
        phases=sources,
        intervals=intervals,
        fractions=None,
        balanced=True,
        retention=True,
        hgi=True,
        coverage=sampling.policy(config, number),
    )
    integration.verify(plan, config)
    return plan


def task_example(number, unsafe):
    """Apply the transition rule to one synthetic task with an S1-first prior."""
    recent = [
        dict(round=number - 1, solo=2, hybrid=1, unsafe=0),
        dict(round=number, solo=2, hybrid=1, unsafe=int(unsafe)),
    ]
    mode, reason = inheritance.adjust(
        "s1_first", {"p_autonomous": 0.8}, {"p_success": 0.5}, recent
    )
    return dict(start=mode, reason=reason)


def preview(number):
    protocol = Protocol(rounds=number, r2_upgrade=True, s1_first_recovery_steps=400)
    # An empty history illustrates the split without importing earlier experiments.
    cases = build_plan(number, protocol, history=[])["cases"]
    tasks = len({tuple(c["key"][:2]) for c in cases})
    plan = coverage(number, protocol.seed, tasks)
    return dict(
        round=number,
        synthetic=True,
        tasks=tasks,
        discovery_cases=len(cases),
        starts=dict(Counter(c["start_mode"] for c in cases)),
        steps=sampling.round_steps(number),
        batch=sampling.BATCH,
        draws=plan["draws"],
        unique_evolution_windows=plan["distinct"],
        trajectories=plan["trajectories"],
        covered_by_first_checkpoint=plan["blocks"][0]["trajectories"],
        schedule_hash=plan["schedule_hash"],
        routing=dict(
            prior="s1_first",
            clean=task_example(number, False),
            safety_event=task_example(number, True),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--round", type=int, choices=sorted(sampling.ROUND_STEPS), default=4
    )
    parser.add_argument(
        "--json", action="store_true", help="Print a machine-readable summary"
    )
    args = parser.parse_args()
    data = preview(args.round)
    if args.json:
        print(json.dumps(data, indent=2))
        return

    print(f"EvoReflex  |  Round {args.round}  |  Synthetic offline preview")
    print(
        f"Discovery with empty history    {data['discovery_cases']} cases across {data['tasks']} tasks"
    )
    print(
        f"Initial controllers             {data['starts']['s1_first']} S1-first / {data['starts']['hybrid']} hybrid"
    )
    print(
        f"Training plan                   {data['steps']:,} steps x {data['batch']} windows"
    )
    print(f"\n{'Source':<20}{'Draws':>10}{'Share':>10}")
    for source, count in data["draws"].items():
        print(f"{source:<20}{count:>10,}{count / sum(data['draws'].values()):>10.1%}")
    print(f"\nDistinct evolution windows      {data['unique_evolution_windows']:,}")
    print(
        f"Trajectories by step {sampling.INTERVAL:,}      "
        f"{data['covered_by_first_checkpoint']}/{data['trajectories']}"
    )
    print("\nTask memory example  |  Two rounds of independent S1 wins")
    route = data["routing"]
    for label, key in (
        ("Clean history", "clean"),
        ("With a safety event", "safety_event"),
    ):
        print(f"{label:<23}{route['prior']} -> {route[key]['start']}")


if __name__ == "__main__":
    main()
