"""Attach coverage metadata to the frozen layout without changing action masks."""

from . import setting
from .sampling import ALLOCATION, BATCH, BLOCK, budget, policy, round_steps


def options(selected, replay, request):
    cfg = request["config"]
    settings = policy(cfg, request["round"])
    if not settings:
        if setting(cfg, "coverage_sampling"):
            raise ValueError(
                "Coverage is enabled only from round four or in the isolated comparison"
            )
        return {}
    rows = []
    for row in selected:
        for seg in row["segments"]:
            if seg["repeats"] != 1:
                raise ValueError("Source segments must be unique")
            rows.append(
                dict(
                    seg,
                    origin_round=row["round"],
                    trajectory_id=row["trajectory_id"],
                    independent=bool(row["evidence"].get("independent")),
                    retention_risk=bool(row.get("retention_risk")),
                )
            )
    rows.extend(dict(task=str(r["task"]), executor="replay") for r in replay)
    return dict(intervals=rows, coverage=settings)


def verify(plan, config):
    info = plan["settings"]
    if info != policy(config, info["round"]):
        raise ValueError("Incompatible round or forgetting evidence")
    if (
        setting(config, "coverage_sampling")
        and info["round"] != config["protocol"]["rounds"]
    ):
        raise ValueError("Coverage must match the configured live round")
    n = sum(plan["source_starts"].values()) - plan["source_starts"]["replay"]
    total = round_steps(info["round"]) * BATCH
    target = budget(n, plan["fresh_repairs"], info["replay_bonus_pp"], draws=total)
    evo = total - plan["draws"]["replay"]
    unique = sum(x["unique_used"] for k, x in plan["details"].items() if k != "replay")
    blocks = plan["blocks"]
    if (
        plan["source_allocation"] != ALLOCATION
        or sum(plan["draws"].values()) != total
        or plan["available"] != n
        or plan["requested"] != target
        or plan["evolution_budget"] != evo
        or plan["duplicate_draws"] != evo - unique
        or plan["distinct"] != unique
        or unique != min(evo, n)
        or evo > max(target, plan["trajectories"])
        or evo <= 0
        or plan["replay_backfill"] != max(0, target - evo)
        or plan["details"]["replay"]["unique_used"]
        != min(plan["draws"]["replay"], plan["source_starts"]["replay"])
        or plan["max_new_repeats"] > 2
        or plan["fresh_repairs_twice"] != min(evo - unique, plan["fresh_repairs"])
        or not plan["schedule_hash"]
        or len(blocks) != total // BLOCK
        or sum(x["draws"] for x in blocks) != evo
        or blocks[0]["trajectories"] != plan["trajectories"]
        or any(not 0 <= b["draws"] <= BLOCK for b in blocks)
    ):
        raise ValueError("Invalid coverage schedule receipt")


def retain(ranked, latest, cap):
    """The archive stays in learning/events. Rotate older examples in the per-task working set."""
    if latest < 4 or len(ranked) <= cap:
        return ranked[:cap]
    new = [r for r in ranked if r["round"] == latest]
    old = [r for r in ranked if r["round"] < latest]

    def key(r):
        return (
            r["split"] not in ("correction", "development"),
            not r.get("repair_link"),
        )

    new.sort(key=key)
    if len(new) >= cap:
        return new[:cap]
    open_slots = cap - len(new)
    # Preserve a repair, then rotate through stable IDs so old cases can return.
    old.sort(key=lambda r: (key(r), r["trajectory_id"]))
    keep = int(open_slots > 1 and key(old[0])[0] is False)
    pool = sorted(old[keep:], key=lambda r: r["trajectory_id"])
    pivot = (latest - 4) % len(pool)
    return new + old[:keep] + (pool[pivot:] + pool[:pivot])[: open_slots - keep]
