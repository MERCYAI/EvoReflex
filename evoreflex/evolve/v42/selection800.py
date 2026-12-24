"""Select the released S1 by complete paired standalone rollouts, without learning from report rows."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from ..v3.contracts import condition, digest, file_hash, freeze, read, validate_case, validate_outcome
from .release import report_cases
from .selection import bind_selection


RULE = "mae_and_loss_then_standalone800"


def verify_rows(rows, cases, policy, runtime):
    if (len(rows) != 800 or len(cases) != 800 or len({tuple(k) for k in cases}) != 800
            or len({r["event_id"] for r in rows}) != 800):
        raise ValueError("Incomplete or duplicate S1 selection arm")
    expected = dict(condition(policy, "none", runtime, mode="standalone"), start_mode="standalone")
    for row, case in zip(rows, cases, strict=True):
        validate_case(case, "report")
        validate_outcome(row, case, expected)
        if (row["source_split"] != "report" or row["costs"]["api_calls"] != 0
                or file_hash(row["episode_file"]) != row["source_hash"]):
            raise ValueError("Invalid standalone selection evidence")
    return sum(r["success"] for r in rows)


def choose(results):
    if not results or any(r["total"] != 800 or not 0 <= r["successes"] <= 800 for r in results):
        raise ValueError("Incomplete standalone selection")
    return min(results, key=lambda x: (-x["successes"], x["mae"], x["step"]))


def select(engine, directory, number, mae):
    b = engine.backend
    t = Path(directory)
    if b.split_active or b.config.get("s1_selection") != RULE:
        raise ValueError("Selection requires both released policy endpoints")
    root = t / "s1_selection800"
    same = read(t/"loss_nominee.json")["selected_step"] == mae["audit"]["selected_step"]
    loss = mae if same else bind_selection(t, read(t/"receipt.json"), b.register_policy, nominee="loss")
    b.verify_training(loss)
    arms = {c["audit"]["selected_step"]:c for c in (loss,mae)}
    cases = report_cases(engine.protocol.seed)
    case_hash = digest(cases)
    plan = dict(rule=RULE, round=number, independent_test=False, mode="standalone",
                seed=engine.protocol.seed, cases_hash=case_hash, total_per_arm=800,
                mae_step=mae["audit"]["selected_step"], loss_step=loss["audit"]["selected_step"],
                policies={str(i):c["policy"] for i,c in arms.items()},
                tie_break=["lowest_mae","earliest_step"], runtime=engine.runtime)
    freeze(root/"plan.json",plan)
    freeze(root/"cases.json",cases)
    results = []
    instructions = None
    try:
        for step, c in sorted(arms.items()):
            policy = c["policy"]
            folder = root/str(step)
            path = folder/"rows.json"
            if not path.exists():
                print(f"[S1 selection] {step} standalone, 800 fixed cases",flush=True)
                b.serve(policy)
                with ThreadPoolExecutor(max_workers=min(16,engine.protocol.max_concurrency)) as pool:
                    rows = engine.collect(f"r{number}/s1_selection_{step}", cases, policy,
                                          engine.initial_harness, "report", number,
                                          mode="standalone", executor=pool)
                verify_rows(rows, cases, policy, engine.runtime)
                freeze(path, rows)
            rows = read(path)
            wins = verify_rows(rows, cases, policy, engine.runtime)
            current = [r["instruction"] for r in rows]
            if instructions is not None and instructions != current:
                raise ValueError("Selection instructions disagree")
            instructions = current
            score = next(r for r in c["selection"]["scores"] if r["step"]==step)
            record = dict(step=step, policy=policy, mae=score["mae"], loss=score["loss"],
                          weights_hash=score["weights_hash"], total=800, successes=wins,
                          success_rate=wins/800, cases_hash=case_hash, rows_hash=digest(rows))
            freeze(folder/"result.json",record)
            results.append(record)
    finally:
        b.stop_services()
    best = choose(results)
    winner = arms[best["step"]]
    decision = dict(plan, arms=results, selected_step=best["step"], policy=winner["policy"],
                    checkpoint=winner["checkpoint"], executions=800*len(results))
    freeze(root/"decision.json",decision)
    freeze(t/"checkpoint_selection.json",dict(winner["selection"],rule=RULE,standalone=decision))
    print("[S1 selection] selected",best["step"],best["successes"],"/800",flush=True)
    return dict(winner,s1_selection800=decision)
