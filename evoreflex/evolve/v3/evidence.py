"""One permitted event store; profiles and the Reader are derived host-side views.

Formal admission/report records have a different store and cannot be registered here.
No caller-supplied summary is accepted in place of underlying event references.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from .contracts import LEARNING_SPLITS, digest, freeze, read, validate_case, validate_outcome


def same_version(condition, target):
    if "start_mode" in target:
        return condition == target
    return {k: v for k, v in condition.items() if k != "start_mode"} == target


class EvidenceStore:
    def __init__(self, root):
        self.root = Path(root)

    def append(self, row, *, split, round_number, completed=False):
        if split not in LEARNING_SPLITS:
            raise ValueError("Formal outcomes must never enter learning evidence")
        validate_case(row["case"], split)
        validate_outcome(row, row["case"], row["condition"])
        event = {"row": row, "split": split, "round": round_number}
        # Source split is issued by the executor, and checked again at the boundary.
        if row.get("source_split") != split:
            raise ValueError("Cannot relabel a source as permitted development evidence")
        freeze(self.root / "events" / (row["event_id"] + ".json"), event)
        return row["event_id"]

    def complete(self, round_number, discovery, *, expected=320):
        if expected not in (320,640) or len(discovery) != expected or len({tuple(r["case"]) for r in discovery}) != expected:
            raise ValueError("Completed Discovery must contain the planned number of distinct valid cases")
        for row in discovery:
            path = self.root / "events" / (row["event_id"] + ".json")
            event = read(path)
            if event["split"] != "discovery" or event["round"] != round_number or event["row"] != row:
                raise ValueError("Completion must reference this round's exact Discovery")
        freeze(self.root / "complete" / f"{round_number}.json", sorted(r["event_id"] for r in discovery))

    def events(self):
        return [read(p) for p in sorted((self.root / "events").glob("*.json"))]

    def history(self, before_round):
        ids = set()
        for path in sorted((self.root / "complete").glob("*.json")):
            if int(path.stem) < before_round:
                ids.update(read(path))
        return [e for e in self.events() if e["row"]["event_id"] in ids and e["split"] == "discovery"
                and e["round"] < before_round]

    def _selected(self, role, round_number, target, cursor, limit, task):
        if role not in {"sampling", "integration"} or not 1 <= limit <= 100 or cursor < 0:
            raise ValueError("Unknown Reader role or invalid page budget")
        historical_ids = {e["row"]["event_id"] for e in self.history(round_number)}
        complete_rounds = {int(p.stem) for p in (self.root / "complete").glob("*.json")}
        selected = []
        for event in self.events():
            row = event["row"]
            if event["split"] not in LEARNING_SPLITS or event["round"] > round_number:
                continue
            if task is not None and tuple(row["case"][:2]) != tuple(task):
                continue
            if role == "sampling":
                if event["round"] >= round_number or event["round"] not in complete_rounds:
                    continue
                if event["split"] == "discovery" and row["event_id"] not in historical_ids:
                    continue
            status = "current_evidence" if same_version(row["condition"], target) else "historical_prior"
            selected.append({**event, "version_status": status})
        selected.sort(key=lambda e: (e["round"], e["row"]["event_id"]))
        return selected

    def reader(self, role, round_number, *, target, cursor=0, limit=16, task=None):
        selected = self._selected(role, round_number, target, cursor, limit, task)
        return self._page(selected, role, round_number, target, cursor, limit, task)

    @staticmethod
    def _page(selected, role, round_number, target, cursor, limit, task):
        counts = Counter()
        versions = Counter()
        for event in selected:
            counts["success" if event["row"]["success"] else "failure"] += 1
            versions[event["version_status"]] += 1
        # Aggregate all allowed facts BEFORE paging; explicit counterexamples cannot be hidden by top-k.
        unique = {tuple(e["row"]["case"]) for e in selected}
        query = dict(role=role, round=round_number, target=target, task=task, limit=limit)
        source_hash = digest(selected)
        page = selected[cursor:cursor + limit]
        return dict(query=query, query_hash=digest(query), source_hash=source_hash,
                    aggregate=dict(counts, total=len(selected), unique_cases=len(unique),
                                   repeats=len(selected) - len(unique), versions=dict(versions)),
                    examples=page,
                    counterexample_refs=[e["row"]["event_id"] for e in selected if not e["row"]["success"]][:limit],
                    counterexample_total=counts["failure"],
                    truncated=cursor + limit < len(selected),
                    next_cursor=cursor + limit if cursor + limit < len(selected) else None,
                    gaps=[] if selected else ["no_permitted_evidence"],
                    selection_mapping_complete=True)

    def detail(self, event_id, round_number, *, target, cursor=0, limit=8):
        """Integration only. Resolve a registered learning event, never a caller-supplied path."""
        import re
        from .contracts import file_hash
        from evoreflex.logs.schema import read_episodes
        unavailable = {"error": "unavailable development evidence"}
        if (not isinstance(event_id, str) or not re.fullmatch("[0-9a-f]{64}", event_id)
                or type(cursor) is not int or cursor < 0 or type(limit) is not int or not 1 <= limit <= 20):
            return unavailable
        path = self.root / "events" / (event_id + ".json")
        if not path.is_file():
            return unavailable
        event = read(path)
        row = event["row"]
        if (event["split"] not in LEARNING_SPLITS or event["round"] > round_number or
                row.get("source_split") != event["split"] or row["event_id"] != event_id or not row.get("episode_file")):
            return unavailable
        validate_case(row["case"], event["split"])
        source = Path(row["episode_file"])
        if source.name != "episodes.jsonl" or not source.is_file() or file_hash(source) != row["source_hash"]:
            return unavailable
        episodes = list(read_episodes(source.parent))
        if len(episodes) != 1:
            return unavailable
        ep = episodes[0]
        if (ep.stage != ("v4_" if "start_mode" in row["condition"] else "v3_") + event["split"] or ep.policy_version != row["condition"]["policy"] or
                [ep.task_suite, ep.task_id, ep.init_state_index, ep.seed] != row["case"] or ep.success != row["success"]):
            return unavailable
        trace = ep.agent_trace
        page = []
        for i in range(cursor, min(cursor + limit, len(trace))):
            e = trace[i]
            excerpt = {k: e[k] for k in ("kind", "status", "phase", "t_start", "t_end", "holding_before",
                                          "holding_after", "patch_id", "patch_ids", "applied_overrides", "action_hash") if k in e}
            for k in ("call", "result", "error"):
                if k in e:
                    excerpt[k] = str(e[k])[:400]
            page.append(dict(index=i, **excerpt))
        return dict(event_id=event_id, source_hash=row["source_hash"], entries=page,
                    version_status="current_evidence" if same_version(row["condition"], target) else "historical_prior",
                    next_cursor=cursor + limit if cursor + limit < len(trace) else None)

    def profile(self, role, round_number, target):
        # One immutable read for all counts. Re-reading all logs per page was quadratic.
        permitted = self._selected(role, round_number, target, 0, 16, None)
        view = self._page(permitted, role, round_number, target, 0, 16, None)
        profile = dict(schema="capability_profile_v3", role=role, cutoff_round=round_number,
                       target=target, source_hash=view["source_hash"], facts=view["aggregate"],
                       hypotheses=[], gaps=view["gaps"], direct_capability_counts={},
                       status="unknown")
        current = [e for e in permitted if same_version(e["row"]["condition"], target)]
        if current:
            profile["status"] = "current_evidence"
            grouped = defaultdict(list)
            for event in current:
                grouped[(tuple(event["row"]["case"][:2]), event["row"]["condition"]["route"],
                         event["row"]["condition"].get("start_mode"))].append(event["row"])
            if any(k[2] is not None for k in grouped):
                profile["schema"] = "capability_profile_v4"
            profile["direct_capability_counts"] = {
                digest(k): dict(task=list(k[0]), route=k[1], start_mode=k[2], successes=sum(r["success"] for r in rows),
                               n=len(rows), event_refs=[r["event_id"] for r in rows]) for k, rows in grouped.items()}
        elif view["aggregate"]["total"]:
            profile["status"] = "needs_recheck"
        profile["profile_id"] = digest(profile)
        return profile

    def selection_index(self, before_round):
        """Only completed Discovery and reviewed positive repair/standalone evidence affect Q."""
        history = self.history(before_round)
        complete = {e["round"] for e in history}
        by_case = defaultdict(list)
        for event in history:
            by_case[tuple(event["row"]["case"][:3])].append(event)
        repairs, mastered = {}, {}
        for event in self.events():
            if event["round"] not in complete or event["split"] != "absorption":
                continue
            if event["row"]["success"]:
                k = tuple(event["row"]["case"][:3])
                mastered[k] = max(mastered.get(k, 0), event["round"])
        for number in sorted(complete):
            path = self.root / "repairs" / f"{number}.json"
            if path.exists():
                for link in read(path):
                    repairs[tuple(link["case"][:3])] = (number, link["event_id"])
        def priority(task, remaining):
            chronic, latest, review, refs = [], [], [], {}
            for i in remaining:
                k = (*task, i)
                rows = sorted(by_case.get(k, []), key=lambda e: e["round"])
                if rows and not rows[-1]["row"]["success"]:
                    latest.append(i)
                    if len(rows) > 1 and not rows[-2]["row"]["success"]:
                        chronic.append(i)
                    refs[str(i)] = [e["row"]["event_id"] for e in rows[-2:]]
                if k in repairs and repairs[k][0] > mastered.get(k, 0):
                    review.append(i)
                    refs.setdefault(str(i), []).append(repairs[k][1])
            return {"persistent": chronic or latest, "recheck": review}, {"refs": refs, "hash": digest(refs)}
        return priority

    def priority_subset(self, round_number, task, remaining, target):
        return self.selection_index(round_number)(task, remaining)
