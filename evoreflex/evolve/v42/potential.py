"""V4.2-F only. Historical evidence changes what to try, never the new score."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from fractions import Fraction
from pathlib import Path

from ..v3.contracts import digest, file_hash, freeze, read
from ..v3.patches import V4_REQUIRED
from .review import reliable

SCHEMA = "v42_potential_v1"


def behavior(p):
    """Compare executable changes, ignoring explanations, citations and test metadata."""
    changes = {k: v for k, v in p["changes"].items() if v}
    if "guidance" in changes:
        changes["guidance"] = " ".join(changes["guidance"].split())
    if "skills_code" in changes:
        changes["skills_code"] = ast.dump(ast.parse(changes["skills_code"]))
    return digest(
        [
            p["capability_route"],
            p["layer"],
            p["trigger"],
            changes,
            sorted(p["replaces"]),
        ]
    )


def tasks(item):
    return set(map(tuple, item["scope"]))


def overlaps(item, group, route):
    return (
        item["mechanism"] == group["mechanism_key"]
        and item["route"] == route
        and bool(tasks(item) & tasks(group))
    )


def summarize(cases):
    # Never export reserve layouts, episode IDs or outcome sequences to the proposer.
    rows = [row for c in cases for row in c["observations"]]
    wins = [
        x for x in rows if x["win"] and not x["negative_control"] and not x["blocked"]
    ]
    net = sum(
        Fraction(
            sum(int(r["win"]) - int(r["loss"]) for r in c["observations"]),
            len(c["observations"]),
        )
        for c in cases
    ) / len(cases)
    disputed = sum(
        x["applied"]
        or any(
            d["adopted"] and d.get("key_match") and d["parent_same_sequence"]
            for d in x.get("decisions", [])
        )
        for x in wins
    )
    return dict(
        net=float(net),
        W=sum(x["win"] for x in rows),
        L=sum(x["loss"] for x in rows),
        R=sum(reliable(x) for x in wins),
        action_wins=disputed,
        affected=[
            list(t) for t in sorted({tuple(x["case"][:2]) for x in rows if x["loss"]})
        ],
    )


def classify(review, stats):
    if review["grade"] == "E":
        return "E"
    if review["grade"] != "D":
        raise ValueError("Only reviewed D/E versions enter historical pools")
    if stats["net"] < 0:
        return "D-"
    if (
        review["scope_verified"]
        and stats["net"] > 0
        and (stats["R"] or (stats["L"] == 0 and stats["action_wins"] >= 2))
    ):
        return "D+"
    return "D"


def entry(number, group, patch, record, trial):
    pid = patch["id"]
    if (
        patch["hash"] != trial["patch_hash"]
        or record["patch_hash"] != patch["hash"]
        or record["review"] != trial["review"]
        or group["id"] != patch["group_id"]
        or group["scope"] != patch["scope"]
        or record["patch_id"] != pid
        or patch["hash"] != digest({k: v for k, v in patch.items() if k != "hash"})
    ):
        raise ValueError("Inconsistent potential evidence for " + pid)
    cases = trial["cases"]
    if not cases or sorted(c["original"] for c in cases) != sorted(group["cases"]):
        raise ValueError("Missing original development evidence for " + pid)
    for case in cases:
        if not case["observations"] or any(
            x["case"][:3] != case["original"][:3] for x in case["observations"]
        ):
            raise ValueError("Unexpected development layout")
    stats = summarize(cases)
    review = record["review"]
    tier = classify(review, stats)
    row = dict(
        round=number,
        patch_id=pid,
        patch_hash=patch["hash"],
        tier=tier,
        mechanism=group["mechanism_key"],
        scope=patch["scope"],
        route=patch["capability_route"],
        reason=review["reason"],
        behavior=behavior(patch),
        stats=stats,
        policy=record["base_condition"]["policy"],
        parent=record["base_condition"]["harness"],
        progress_events=record["observable_progress_refs"],
        evidence_file=f"round_{number}/retests/{pid}.json",
        evidence_hash=digest(trial),
    )
    if tier in ("D-", "E"):
        # Keep a diagnostic sketch and a fingerprint. Never offer failed code for reuse.
        changes = patch["changes"]
        row["avoid"] = dict(
            layer=patch["layer"],
            trigger=patch["trigger"],
            stage=patch["failure_stage"],
            operations=patch.get("expected_behavior", []),
            edits=sorted(changes),
            guidance=" ".join(changes.get("guidance", "").split())[:280],
            parameters=changes.get("parameters", {}),
            control=changes.get("control", {}),
        )
    else:
        fields = V4_REQUIRED - {"evidence_refs"}
        if patch["layer"] == "task":
            fields = fields | {
                "expected_behavior",
                "optional_final_observation",
                "key_calls",
            }
        row["proposal"] = {k: patch[k] for k in sorted(fields)}
    return row


def rank(row, group):
    scope, current = tasks(row), tasks(group)
    return (
        -Fraction(len(scope & current), len(scope | current)),
        -row["stats"]["net"],
        -row["stats"]["R"],
        row["stats"]["L"],
        -row["round"],
        row["patch_id"],
    )


def forbidden(row, group, policy, parent):
    if row["reason"] == "technical_block":
        return (policy, parent) == (row["policy"], row["parent"])
    if row["tier"] == "D-":
        return bool(tasks(group) & set(map(tuple, row["stats"]["affected"])))
    return True


def key(row):
    return digest(
        [row["mechanism"], sorted(row["scope"]), row["route"], row["behavior"]]
    )


def build(number, directory, groups, patches, records, previous=(), replays=None):
    """Deduplicate executable behavior. Retire consumed D+ even after an aborted self-test."""
    indexed = {g["id"]: g for g in groups}
    replays = replays or {}
    consumed = set(replays.values())
    pool = {key(x): x for x in previous if x["patch_hash"] not in consumed}
    for pid, record in sorted(records.items()):
        p = patches[pid]
        group = indexed[p["group_id"]]
        if record["review"]["grade"] in ("A", "B", "C"):
            pool.pop(
                digest(
                    [
                        group["mechanism_key"],
                        sorted(p["scope"]),
                        p["capability_route"],
                        behavior(p),
                    ]
                ),
                None,
            )
            continue
        item = entry(
            number, group, p, record, read(directory / "retests" / (pid + ".json"))
        )
        if item["tier"] == "D+" and pid in replays:
            item["tier"] = "D"
            item["replayed"] = True
        pool[key(item)] = item
    return [pool[k] for k in sorted(pool)]


def split(rows):
    return dict(
        potential=[r for r in rows if r["tier"] in ("D+", "D")],
        avoidance=[r for r in rows if r["tier"] in ("D-", "E")],
    )


def snapshot(root, preview=False):
    """Read a single-round run without writing to it, including pre-change V4.2."""
    root = Path(root).resolve()
    protocol = read(root / "protocol.json")["protocol"]
    if protocol["schema"] != "evoreflex_v4_2" or protocol["rounds"] != 1:
        raise ValueError("Expected an isolated single V4.2 round")
    folder = root / "round_1"
    sealed = (folder / "retests/summary.json").is_file()
    if not sealed and not preview:
        raise ValueError(
            "Review still running, use --preview for a non-importable snapshot"
        )
    groups = read(folder / "groups.json")
    records = {
        p.stem: read(p) for p in sorted((folder / "contributions").glob("*.json"))
    }
    patches = {k: read(folder / "patches" / (k + ".json")) for k in records}
    if sealed and set(records) != {p.stem for p in (folder / "patches").glob("*.json")}:
        raise ValueError("Incomplete review receipts")
    summary = folder / "potential_summary.json"
    replays = (
        {pid: x["source"] for pid, x in read(summary)["replays"].items()}
        if summary.is_file()
        else {}
    )
    items = build(1, folder, groups, patches, records, replays=replays)
    if sealed and summary.is_file():
        # A seeded single-round run also carries forward unused entries from its predecessor.
        data = split(items)
        for bucket in data:
            previous = read(folder / (bucket + "_pool.json"))
            lookup = {key(x): x for x in previous}
            for row in data[bucket]:
                if digest(row) != digest(lookup.get(key(row))):
                    raise ValueError("Divergent sealed pool")
        items = read(folder / "potential_pool.json") + read(
            folder / "avoidance_pool.json"
        )
    return dict(
        schema=SCHEMA,
        run=str(root),
        experiment=read(root / "experiment_id.json"),
        sealed=sealed,
        reviews=len(records),
        **split(items),
    )


def verified_seed(seed):
    archive = read(Path(seed))
    source = Path(archive["run"]).resolve()
    if (
        archive.get("schema") != SCHEMA
        or not archive["sealed"]
        or not (source / "round_1/complete.json").is_file()
        or digest(archive) != digest(snapshot(source))
    ):
        raise ValueError("Expected a verified completed external V4.2 round")
    return archive


def previous_rows(root, number, seed):
    if number > 1:
        folder = root / f"round_{number - 1}"
        if not (folder / "complete.json").is_file():
            raise ValueError("Potential history requires a completed preceding round")
        return read(folder / "potential_pool.json") + read(
            folder / "avoidance_pool.json"
        )
    if not seed:
        return []
    archive = verified_seed(seed)
    source = Path(archive["run"]).resolve()
    if root.resolve() == source:
        raise ValueError("Seed must be external to the current run")
    freeze(
        root / "potential_source.json",
        dict(source=str(source), snapshot=digest(archive)),
    )
    return [
        dict(x, source_experiment=archive["experiment"]["uuid"], round=0)
        for x in archive["potential"] + archive["avoidance"]
    ]


class Potential:
    """Immutable lookups for concurrently scheduled groups, with one first proposal per group."""

    def __init__(self, root, number, seed, policy, parent):
        self.rows = previous_rows(root, number, seed)
        self.policy, self.parent = policy, parent
        self.plan = {}
        self.replays = {}
        self.rejected = {}

    def matches(self, group, route):
        found = [x for x in self.rows if overlaps(x, group, route)]
        negatives = sorted(
            (x for x in found if x["tier"] in ("D-", "E")), key=lambda x: rank(x, group)
        )
        blocked = {
            x["behavior"]
            for x in negatives
            if forbidden(x, group, self.policy, self.parent)
        }
        positives = sorted(
            (
                x
                for x in found
                if x["tier"] in ("D+", "D") and x["behavior"] not in blocked
            ),
            key=lambda x: (x["tier"] != "D+", rank(x, group)),
        )
        return positives, negatives, blocked

    def prepare(self, directory, groups):
        # Assign at most one group per source, before any new development results exist.
        options = []
        for group in groups:
            for route in ("code", "code_policy"):
                positives, _, _ = self.matches(group, route)
                for x in positives:
                    if x["tier"] == "D+" and tasks(group) <= tasks(x):
                        if (
                            x["proposal"]["layer"] == "control"
                            and len(group["scope"]) < 2
                        ):
                            continue
                        options.append(
                            (rank(x, group), group["id"], x["patch_hash"], x)
                        )
        chosen = set()
        for _, gid, identity, row in sorted(options, key=lambda t: t[:3]):
            if gid not in self.plan and identity not in chosen:
                self.plan[gid] = row
                chosen.add(identity)
        freeze(
            directory / "potential_plan.json",
            dict(
                schema=SCHEMA,
                history=digest(self.rows),
                scheduled={
                    gid: {
                        k: row[k] for k in ("round", "patch_id", "patch_hash", "route")
                    }
                    for gid, row in self.plan.items()
                },
            ),
        )

    def enrich(self, request):
        group, route = request["group"], request["route"]
        positives, negatives, _ = self.matches(group, route)
        if positives:
            request["potential_history"] = [
                {k: x[k] for k in ("tier", "scope", "round", "patch_id", "proposal")}
                for x in positives[:2]
            ]
        if negatives:
            request["avoid_history"] = [
                dict(
                    tier=x["tier"],
                    scope=x["scope"],
                    reason=x["reason"],
                    avoid=x["avoid"],
                    patch_id=x["patch_id"],
                    damaged_tasks=x["stats"]["affected"],
                )
                for x in negatives[:2]
            ]
        source = self.plan.get(group["id"])
        if source and request["version"] == 0 and source["route"] == route:
            pid = f"{group['id'][:12]}_{route}_0"
            self.replays[pid] = source["patch_hash"]
            request["replay_source"] = source["patch_hash"]
            # Revalidate the original contract with the current failure group's core evidence.
            return dict(source["proposal"], evidence_refs=list(group["evidence_refs"]))
        return None

    def reject(self, group, route, patch):
        _, negatives, blocked = self.matches(group, route)
        fingerprint = behavior(patch)
        if fingerprint in blocked:
            hits = [
                x["patch_id"]
                for x in negatives
                if x["behavior"] == fingerprint
                and forbidden(x, group, self.policy, self.parent)
            ]
            self.rejected[patch["id"]] = hits
            return hits
        return []

    def save(self, root, number, directory, groups, patches, records):
        items = build(
            number, directory, groups, patches, records, self.rows, self.replays
        )
        data = split(items)
        freeze(directory / "potential_pool.json", data["potential"])
        freeze(directory / "avoidance_pool.json", data["avoidance"])
        freeze(
            directory / "potential_summary.json",
            dict(
                schema=SCHEMA,
                tiers=dict(Counter(x["tier"] for x in items)),
                rejected=self.rejected,
                replays={
                    pid: dict(
                        source=h,
                        result=records[pid]["review"]["grade"]
                        if pid in records
                        else "not_reviewed",
                    )
                    for pid, h in self.replays.items()
                },
            ),
        )
        return len(data["potential"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.run.resolve().parent):
        parser.error("Use a separate directory outside the source experiment")
    archive = snapshot(args.run, args.preview)
    freeze(args.output, archive)
    print(
        "sealed",
        archive["sealed"],
        "reviews",
        archive["reviews"],
        "sha256",
        file_hash(args.output),
    )
    print(dict(Counter(x["tier"] for x in archive["potential"] + archive["avoidance"])))
    print("D+", [x["patch_id"] for x in archive["potential"] if x["tier"] == "D+"])


if __name__ == "__main__":
    main()
