"""Describe skill use per decision and episode; never feed reports into development."""
from collections import Counter, defaultdict


def timeline(trace, proofs, success):
    signals = Counter()
    skills = defaultdict(Counter)
    matches, shown, negative = {}, set(), set()
    for i, e in enumerate(trace):
        kind = e.get("kind")
        if kind == "patch_condition":
            if e["matched"]:
                matches[e["patch_id"]] = e["skills"]
            else:
                negative.add(e["patch_id"])
        elif kind == "patch_guidance":
            shown.add(e["patch_id"])
        elif kind == "agent_turn":
            signals["decisions"] += 1
            signals["invalid_first"] += bool(e.get("initial_parse_error"))
            signals["empty"] += not e.get("requested_calls")
            signals["handoff"] += bool(e.get("handoff"))
            signals["rejected_handoff"] += bool(e.get("handoff_rejected"))
            for pid, names in matches.items():
                for name in names:
                    funnel = skills[pid + "/" + name]
                    funnel["eligible"] += 1
                    funnel["shown"] += pid in shown
                    asked = any(call.get("op") == name for call in e.get("requested_calls", []) if isinstance(call, dict))
                    funnel["requested"] += asked or name in e.get("invalid_tools", [])
                    validated = asked and not e.get("parse_error") and name in e.get("allowed", [])
                    funnel["validated"] += validated
                    executed = any(t["call"]["op"] == name and pid in t.get("applied_overrides", {})
                                   and t["t_end"] > t["t_start"] for t in e["executed_calls"])
                    funnel["executed"] += executed
                    progress = executed and any(j > i and trace[j]["call"]["op"] == name
                        and pid in trace[j].get("applied_overrides", {}) and p["end"] <= e["t_end"]
                        for j, p in proofs.items())
                    funnel["progress"] += progress
                    funnel["completed"] += progress and success
            matches, shown = {}, set()
        elif kind == "format_repair":
            signals["format_repairs"] += 1
            signals["format_fixed"] += bool(e.get("valid"))
        elif kind in ("parent_retry", "zero_action", "deviation"):
            signals[kind] += 1
        elif kind == "tool" and e.get("policy_steps"):
            signals["policy_blocks"] += 1
    active = [e for e in trace if e.get("kind") == "tool" and e.get("t_end", 0) > e["t_start"]]
    signals["policy_first"] = int(bool(active) and bool(active[0].get("policy_steps")))
    signals["policy_interventions"] = sum(e.get("kind") == "deviation" and e.get("source") == "policy"
                                           and "t_fix_start" in e for e in trace)
    signals["successful_handback"] = int(bool(signals["handoff"] and success))
    signals["verified_recoveries"] = len({proof["deviation"]["t_detect"] for proof in proofs.values()
                                         if proof.get("deviation")})
    return dict(skill_funnel={key: dict(value) for key, value in skills.items()},
                controller=dict(signals), not_applicable=sorted(negative))


def metrics(rows):
    modes, calls, cases, skills, episodes = (defaultdict(Counter), Counter(), Counter(),
                                            defaultdict(Counter), defaultdict(Counter))
    for row in rows:
        group = modes[row["condition"]["start_mode"]]
        group["cases"] += 1
        group["successes"] += row["success"]
        group["stalled"] += row.get("agent_exit_reason") == "no_progress"
        signals = row.get("controller", {})
        calls.update(signals)
        cases.update(k for k, n in signals.items() if n)
        for skill, stages in row.get("skill_funnel", {}).items():
            skills[skill].update(stages)
            episodes[skill].update(k for k, n in stages.items() if n)
    costs = {name: sum(r.get("costs", {}).get(name, 0) for r in rows)
             for name in ("api_calls", "input_tokens", "output_tokens", "seconds")}
    return dict(starts=dict(modes), events=dict(calls), cases=dict(cases), costs=costs,
                skills={key: dict(decisions=dict(values), cases=dict(episodes[key])) for key, values in skills.items()})


def report(standalone, hybrid):
    def arm(rows):
        if len(rows) != 800 or any(r["source_split"] != "report" for r in rows):
            raise ValueError("Expected complete isolated report")
        settings, tasks = defaultdict(Counter), defaultdict(Counter)
        for row in rows:
            suite, task = row["case"][:2]
            for c in (settings[suite], tasks[f"{suite}/{task}"]):
                c["n"] += 1
                c["successes"] += row["success"]
        return dict(settings=dict(settings), tasks=dict(tasks), **metrics(rows))
    a, b = ({tuple(row["case"]): row for row in records} for records in (standalone, hybrid))
    if len(a) != 800 or set(a) != set(b) or any(a[k]["instruction"] != b[k]["instruction"] for k in a):
        raise ValueError("Report requires 800 matched cases and instructions")
    groups = defaultdict(list)
    for key in sorted(a):
        groups[key[:2]].append(int(b[key]["success"]) - int(a[key]["success"]))
    # Task clusters preserve within-task correlation. The estimate is descriptive only.
    import random
    rng = random.Random(7)
    means = [sum(values) / len(values) for values in groups.values()]
    estimates = sorted(100 * sum(rng.choices(means, k=len(means))) / len(means) for _ in range(2000))
    return dict(s1=arm(standalone), hybrid=arm(hybrid),
                pair_counts=dict(Counter(f"{int(a[k]['success'])}->{int(b[k]['success'])}" for k in a)),
                paired_hybrid_minus_s1_interval_pp=[estimates[49], estimates[1949]],
                method="task cluster bootstrap, seed 7, 2000 draws", diagnostic_only=True)
