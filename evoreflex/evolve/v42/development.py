"""Frozen diagnosis, lazy parent controls, staged paired development."""

from collections import Counter

from ..v3.contracts import digest, freeze, paired, read
from ..v3.observations import blocked
from ..v3.patches import make_groups as original_groups
from ..v41.review import observation


def representatives(targets, successes):
    choices = sorted(targets)
    main = choices[0]
    others = sorted(choices[1:], key=lambda k: (k[:2] == main[:2], k[2] == main[2], k))
    protect = sorted(successes, key=lambda k: (k[:2] != main[:2], k))
    return [main] + others[:1] + protect[:1]


def make_groups(rows, cases_per_task, cap):
    groups = []
    by_id = {r["event_id"]: r for r in rows}
    for parent in original_groups(rows, cases_per_task=cases_per_task):
        for i in range(0, len(parent["scope"]), cap):
            scope = parent["scope"][i : i + cap]
            sources = [
                by_id[e]
                for e in parent["evidence_refs"]
                if by_id[e]["case"][:2] in scope
            ]
            targets = sorted(r["case"] for r in sources)
            ids = [r["event_id"] for r in sorted(sources, key=lambda r: r["case"])]
            cases = [k for k in parent["cases"] if k[:2] in scope]
            successes = [
                r["case"]
                for r in rows
                if r["case"] in cases and r["success"] and not blocked(r)
            ]
            reps = representatives(targets, successes)
            related = [k for k in cases if k not in targets and k not in successes]
            if related:
                reps = targets[:1] + sorted(related)[:1] + (sorted(successes)[:1] or targets[1:2])
            signature = by_id[ids[0]].get("failure_signature", {})
            mixed = (
                signature.get("skill") == "vla_act"
                or signature.get("mechanism") == "contact_lost_signal"
            )
            groups.append(
                dict(
                    id=digest([parent["mechanism_key"], ids]),
                    mechanism_key=parent["mechanism_key"],
                    scope=scope,
                    cases=cases,
                    signature=signature,
                    original_failures=targets,
                    evidence_refs=ids,
                    review_candidates=targets + related,
                    representatives=reps,
                    missing_success_control=not successes,
                    omitted_from_prompt=[k for k in cases if k not in reps],
                    first_route="code_policy" if mixed else "code",
                )
            )
    return sorted(groups, key=lambda g: g["id"])


def trigger_history(patch, rows):
    trigger = patch["trigger"]
    matches, incomplete, tested = [], [], 0
    for row in rows:
        for action in row.get("actions", []):
            if (
                "operations" in trigger
                and action.get("op") not in trigger["operations"]
            ):
                continue
            step = action.get("start")
            state = action.get("before") or {}
            if (
                step is None
                or ("holding" in trigger and "candidate_holding" not in state)
                or ("gripper" in trigger and "command" not in state)
            ):
                incomplete.append(row["event_id"])
                continue
            tested += 1
            if (
                trigger.get("min_step", 0)
                <= step
                <= trigger.get("max_step", float("inf"))
                and (
                    "holding" not in trigger
                    or state["candidate_holding"] == trigger["holding"]
                )
                and ("gripper" not in trigger or state["command"] == trigger["gripper"])
            ):
                matches.append(row["event_id"])
    # A candidate may generate a new action sequence. Missing coverage is not a negative.
    return dict(
        tested=tested, matching=sorted(set(matches)), missing=sorted(set(incomplete))
    )


def examples(rows, n, patch=None, reason=None):
    result = []
    for row in rows:
        if row.get("source_split") not in {"development", "discovery"} or blocked(row):
            continue
        kind = (
            "failure"
            if not row["success"]
            else (
                "recovery"
                if any(a.get("verified_recovery") for a in row.get("actions", []))
                else "success"
            )
        )
        result.append(
            dict(
                kind=kind,
                case=row["case"],
                round=n,
                source=row["event_id"],
                condition=row["condition"],
                signature=row.get("failure_signature"),
                operations=[a["op"] for a in row.get("actions", []) if a.get("op")][
                    -8:
                ],
                patch_hash=patch and patch["hash"],
                reason=reason,
                trigger=patch and patch["trigger"],
                diagnostic_only=True,
            )
        )
    return result


def totals(rows):
    costs = Counter()
    for r in rows:
        for k in ("api_calls", "input_tokens", "output_tokens", "seconds"):
            costs[k] += r.get("costs", {}).get(k, 0)
    return dict(
        episodes=len(rows),
        successes=sum(r["success"] for r in rows),
        local_attempts=sum(len(r.get("local_recoveries", [])) for r in rows),
        local_without_s2=sum(
            bool(r.get("local_recoveries")) and r.get("costs", {}).get("api_calls") == 0
            for r in rows
        ),
        **costs,
    )


class Scheduler:
    def __init__(self, engine, directory, number):
        self.protocol, self.directory, self.number = engine.protocol, directory, number
        self.probes = {}
        self.routing = None
        self.closed, self.decisions, self.screens, self.short, self.plain = (
            set(),
            {},
            {},
            {},
            {},
        )
        self.potential = None
        self.memory = []
        if self.protocol.active("F"):
            for n in range(number - 1, 0, -1):
                self.memory.extend(read(engine.root / f"round_{n}" / "experience.json"))

    def routes(self, group, wave, feedback, parent):
        gid = group["id"]
        if gid in self.closed:
            return ()
        planned = self.potential.plan.get(gid) if self.potential else None
        route = planned["route"] if planned else group["first_route"]
        if wave >= 2:
            route = "code_policy" if route == "code" else "code"
        if wave % 2 and (gid, route) not in feedback:
            return ()
        if route == "code" and gid not in self.plain:
            baseline = parent(group["original_failures"])
            solved = all(r["success"] and not blocked(r) for r in baseline)
            self.plain[gid] = dict(
                solved=solved,
                cases=[
                    dict(case=r["case"], success=r["success"], source=r["event_id"])
                    for r in baseline
                ],
            )
        if route == "code" and self.plain[gid]["solved"]:
            return ()
        self.decisions[gid, wave] = dict(
            group=gid, route=route, version=wave % 2, wave=wave
        )
        return (route,)

    def prepare(self, request):
        g = request["group"]
        if self.routing is not None:
            from .routing import scoped_summary
            request["capability_profile"] = scoped_summary(self.routing, g["scope"])
        if getattr(self.protocol,"r2_upgrade",False) and (g.get("signature") or len(g["scope"])>1):
            from .skills import design
            request["skill_design"]=design(g,request["group_episodes"])
        request["group_episodes"] = [
            r for r in request["group_episodes"] if r["case"] in g["representatives"]
        ]
        request["code_parent"] = self.plain.get(g["id"])
        if self.protocol.active("F"):
            scoped = [x for x in self.memory if x["case"][:2] in g["scope"]]
            request["experience"] = []
            for kind in ("failure", "recovery", "success"):
                matches = [x for x in scoped if x["kind"] == kind]
                skill = g["signature"].get("skill")
                matches.sort(
                    key=lambda x: (
                        not skill or skill not in x["operations"],
                        -x["round"],
                        x["source"],
                    )
                )
                request["experience"].extend(matches[:2])

    def finish_wave(self, batch):
        for group, _, _, record in batch.values():
            if record["tag"] in {"development_supported", "technical_blocked"}:
                self.closed.add(group["id"])

    def screen(self, group, patch, parent, execute, *, probe=None):
        pid = patch["id"]
        cases = group["cases"]
        targets = group["original_failures"]
        reps = (
            group["representatives"]
            if self.protocol.active("D") and len(cases) > 3
            and not (self.potential and pid in self.potential.replays)
            else cases
        )
        baseline = parent(reps)
        audit = dict(selected=reps, history=trigger_history(patch, baseline))
        freeze(self.directory / "screening" / f"{pid}.plan.json", audit)
        skill = patch["layer"]=="skill" and getattr(self.protocol,"r2_upgrade",False)
        diagnostic=None
        if skill and probe:
            from .skills import probe_spec, probe_result
            spec=probe_spec(patch)
            if spec and not any(blocked(x) for x in baseline):
                selected=next(x for x in baseline if x["case"]==reps[0])
                row=probe(reps[0],spec)
                diagnostic=probe_result(patch,selected,row)
                freeze(self.directory/"skill_probes"/f"{pid}.json",diagnostic)
                self.probes[pid]=row
        if diagnostic and diagnostic["blocked"]:
            self.closed.add(group["id"])
            self.screens[pid]=dict(audit,probe=diagnostic,result="technical_blocked",expanded=False,
                                   extra=[],remaining=cases,losses=[],events=[],costs=totals([]),patch_hash=patch.get("hash"))
            freeze(self.directory / "screening" / f"{pid}.json",self.screens[pid])
            self.short[pid]=patch,[]
            return None,[]
        rows = execute(reps)
        extra = []
        informative = False
        while True:
            keys = reps + extra
            old, new = paired(baseline, rows, keys)
            seen = [
                (
                    k,
                    observation(
                        pid, old[tuple(k)], new[tuple(k)], layer=patch["layer"]
                    ),
                )
                for k in keys
            ]
            unsafe = bool(diagnostic and diagnostic["blocked"]) or any(r["blocked"] or blocked(old[tuple(k)]) for k, r in seen)
            benefit = any(r["applied"] and (r["progress"] or r["direct"]) for _, r in seen)
            if unsafe or benefit or len(keys) == len(cases):
                break
            informative = any(
                r["applied"] and not old[tuple(k)]["success"]
                for k, r in seen
            )
            remaining = [k for k in group.get("review_candidates", targets) if k not in keys]
            if diagnostic or informative or extra or not remaining:
                break
            extra = remaining[:1]
            baseline += parent(extra)
            rows += execute(extra)
        rest = [k for k in cases if k not in keys]
        expand = not rest or (benefit and not unsafe)
        reason = (
            "technical_blocked"
            if unsafe
            else "complete"
            if not rest
            else "expand"
            if benefit
            else "no_progress"
            if informative
            else "insufficient_evidence"
        )
        audit.update(
            extra=extra,
            result=reason,
            expanded=expand,
            remaining=rest,
            losses=[k for k, r in seen if r["loss"]],
            costs=totals(rows),
            events=[r["event_id"] for r in rows],
        )
        if skill:
            from .skills import diagnostics
            audit["probe"]=diagnostic
            audit["skill_evaluation"]=diagnostics(patch,baseline,rows,seen,diagnostic)
        self.screens[pid] = dict(audit, patch_hash=patch.get("hash"))
        freeze(self.directory / "screening" / f"{pid}.json", self.screens[pid])
        if not expand:
            if unsafe:
                self.closed.add(group["id"])
            self.short[pid] = patch, rows
            return None, rows
        if rest:
            rows += execute(rest)
            baseline += parent(rest)
        if skill and rest:
            old,new=paired(baseline,rows,cases)
            final=[(k,observation(pid,old[tuple(k)],new[tuple(k)],layer="skill")) for k in cases]
            result=diagnostics(patch,baseline,rows,final,diagnostic)
            freeze(self.directory/"skill_probes"/f"{pid}.normal.json",result)
            self.screens[pid]=dict(self.screens[pid],skill_evaluation=result)
        return sorted(baseline, key=lambda r: r["case"]), sorted(
            rows, key=lambda r: r["case"]
        )

    def save(self, discovery, controls, patches, records, outcomes):
        if self.protocol.active("F"):
            memory = examples(discovery, self.number)
            for pid in sorted(self.screens):
                if pid in self.short:
                    patch, rows = self.short[pid]
                    reason = self.screens[pid]["result"]
                else:
                    patch, rows = patches[pid], outcomes[pid]
                    reason = records[pid]["review"]["reason"]
                memory.extend(examples(rows, self.number, patch, reason))
            freeze(self.directory / "experience.json", memory)
        details = dict(
            features=self.protocol.features(),
            code_parent=self.plain,
            proposals=[self.decisions[k] for k in sorted(self.decisions)],
            screens=self.screens,
            discovery=totals(discovery),
            controls=totals(
                [r for key in sorted(controls, key=str) for r in controls[key]]
            ),
            stopped=totals(
                [r for pid in sorted(self.short) for r in self.short[pid][1]]
            ),
            expanded=totals([r for pid in sorted(outcomes) for r in outcomes[pid]]),
            skipped_retests=sum(
                r["review"].get("skipped_executions", 0) for r in records.values()
            ),
        )
        if getattr(self.protocol,"r2_upgrade",False):
            details["skill_probes"]=totals([self.probes[k] for k in sorted(self.probes)])
        freeze(self.directory / "development_v42.json", details)
        return details["stopped"]["episodes"]
