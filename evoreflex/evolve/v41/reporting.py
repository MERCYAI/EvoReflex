"""Post-training measurements. Never passed to proposal, HGI or the trainer."""

import time

from ..v3.contracts import freeze, read, validate_case
from .supervision import summary


def save(directory, discovery, standalone, hybrid, number, receipt):
    save_yield(directory, discovery, number, receipt)
    seal(directory, standalone, hybrid)
    elapsed(directory)


def save_yield(directory, discovery, number, receipt):
    modes = {}
    manifest = directory / "training/dataset_manifest.json"
    selected = read(manifest)["selected"] if manifest.exists() else []
    for mode in ("s1_first", "hybrid"):
        rows = [r for r in discovery if r["condition"]["start_mode"] == mode]
        ids = {r["event_id"] for r in rows}
        kept = [r for r in selected if r["round"] == number and r["event_id"] in ids]
        counts = {
            s: sum(seg["end"] - seg["start"] - 9 for r in kept for seg in r["segments"] if seg.get("source",r["split"]) == s)
            for s in ("discovery", "correction")
        }
        modes[mode] = dict(
            collected=len(rows),
            selected=len(kept),
            supervision=summary(kept),
            retention=len(kept) / len(rows),
            tasks=len({tuple(r["case"][:2]) for r in kept}),
            starts=counts,
            costs={
                k: sum(r.get("costs", {}).get(k, 0) for r in rows)
                for k in ("api_calls", "input_tokens", "output_tokens", "seconds")
            },
        )
    freeze(
        directory / "discovery_yield.json",
        dict(
            modes=modes,
            replay_backfill=receipt.get("frame_draws", {}).get("train", {}).get("replay_backfill"),
        ),
    )


def seal(directory, standalone, hybrid):
    def projection(rows):
        return [dict(case=r["case"], instruction=r["instruction"], success=r["success"]) for r in rows]

    freeze(directory / "sealed_reports.json", dict(s1=projection(standalone), hybrid=projection(hybrid)))


def elapsed(directory):
    if not (directory / "elapsed.json").exists():
        freeze(
            directory / "elapsed.json",
            dict(wall_including_interruptions=time.time() - read(directory / "start.json")["wall"]),
        )


def paired_report(left, right):
    def index(rows):
        result = {tuple(r["case"]): r for r in rows}
        if len(result) != len(rows) or len(rows) != 800 or len({key[:3] for key in result}) != 800:
            raise ValueError("Require all 800 distinct report layouts")
        for key in result:
            validate_case(key, "report")
        return result

    a, b = index(left), index(right)
    if set(a) != set(b) or any(a[k]["instruction"] != b[k]["instruction"] for k in a):
        raise ValueError("Different report keys or instructions")
    wins = [k for k in a if not a[k]["success"] and b[k]["success"]]
    losses = [k for k in a if a[k]["success"] and not b[k]["success"]]
    return dict(
        n=800,
        baseline=sum(r["success"] for r in left),
        candidate=sum(r["success"] for r in right),
        wins=wins,
        losses=losses,
        delta_pp=(len(wins) - len(losses)) / 8,
    )
