"""Bind exactly one previous M recommendation per task, never previous evaluation outcomes."""

from collections import Counter
from pathlib import Path
from ..v3.contracts import TASKS, digest, freeze, read
from ..v42.routing import key, checked_profile

MODES = ("hybrid", "s1_first", "s1_only")
ORIGIN = "R3_task10_revision"


def valid(prior, number, release=None):
    target = number - 1
    if (
        number < 4
        or prior["round"] != target
        or prior["origin"] != ORIGIN
        or prior["source"] != ("M_revised" if number == 4 else "M_next")
        or set(prior["tasks"]) != {key(t) for t in TASKS}
        or any(m not in MODES for m in prior["tasks"].values())
        or prior["counts"] != dict(Counter(prior["tasks"].values()))
        or prior["prior_id"]
        != digest({k: v for k, v in prior.items() if k != "prior_id"})
    ):
        raise ValueError("Invalid previous-round M recommendations")
    if release is not None and (
        prior["release_hash"] != digest(release)
        or any(prior[k] != release[k] for k in ("round", "policy", "harness"))
    ):
        raise ValueError("M belongs to a different predecessor")
    return prior


def extract(folder, number):
    """Read the R3 amendment once. Thereafter use only the immediately preceding release."""
    from . import memory, revision

    folder = Path(folder)
    release, done = read(folder / "release.json"), read(folder / "complete.json")
    if release["round"] != number - 1 or done["release_hash"] != digest(release):
        raise ValueError("Previous release changed or skipped")
    if number == 4:
        route = revision.load(folder, release["policy"], release["harness"])
        table = read(folder / "M_revised.json")
        if route["parent_profile"] != done["execution_profile"] or route[
            "memory_id"
        ] != digest(table):
            raise ValueError("Unexpected R3 revision")
        modes = {
            k: ("hybrid" if v["start"] == "s2_first" else v["start"])
            for k, v in route["tasks"].items()
        }
        if modes != {k: v["strategy"] for k, v in table["M_task"].items()}:
            raise ValueError("R3 task table and revision disagree")
    else:
        route = checked_profile(
            folder, "route_next.json", number - 1, release["policy"]
        )
        if route["profile_id"] != done["execution_profile"]:
            raise ValueError("Unexpected previous execution profile")
        memory.verify(folder, route, release, done)
        modes = {k: v["start"] for k, v in route["tasks"].items()}
    prior = dict(
        round=number - 1,
        policy=release["policy"],
        harness=release["harness"],
        release_hash=digest(release),
        origin=ORIGIN,
        source="M_revised" if number == 4 else "M_next",
        memory_id=route["memory_id"],
        profile_id=route["profile_id"],
        counts=dict(Counter(modes.values())),
        tasks=modes,
    )
    return valid(dict(prior, prior_id=digest(prior)), number, release)


def pin(folder, stage, number):
    prior = extract(folder, number)
    freeze(Path(stage) / "M_prior.json", prior)
    return prior


def for_run(config, root, number):
    prior = read(Path(config["experiment_root"]).parent / "M_prior.json")
    return valid(
        prior, number, read(Path(root) / f"round_{number - 1}" / "release.json")
    )


def adjust(previous, a, b, recent):
    """A single change per round, except for a safety/skill veto."""
    if (
        previous not in MODES
        or len(recent) != 2
        or recent[0]["round"] + 1 != recent[1]["round"]
    ):
        raise ValueError("Missing previous mode or nonconsecutive evidence")
    now = recent[-1]
    if now["unsafe"]:
        return "hybrid", "safety_or_skill_veto"
    can_raise = not recent[0]["unsafe"]
    own = sum(r["solo"] for r in recent)
    if previous == "s1_only":
        if now["solo"] < 2:
            return "s1_first", "native_miss_restore_support"
        return previous, "stable_independence"
    if previous == "s1_first":
        if now["solo"] == 0 or all(r["solo"] < r["hybrid"] for r in recent):
            return "hybrid", "native_failures_or_repeated_deficit"
        if (
            can_raise
            and own == 4
            and all(r["solo"] > r["hybrid"] for r in recent)
            and a["p_autonomous"] > b["p_success"]
        ):
            return "s1_only", "sustained_independent_lead"
    elif (
        can_raise
        and now["solo"] == 2
        and own >= 3
        and (
            now["solo"] > now["hybrid"]
            or (
                now["solo"] == now["hybrid"]
                and a["weighted_calls"] < b["weighted_calls"]
            )
        )
    ):
        return "s1_first", "repeatable_autonomy"
    return previous, "keep_prior"
