"""Evidence from public tool feedback. Keep raw events on disk, never in model pages."""
from __future__ import annotations

from collections import Counter
from .contracts import digest
from evoreflex.harness.feedback import AUTO_PHASES, UNCERTAIN


def error_summary(errors):
    """Only an explicitly recovered transient perception miss is soft."""
    soft = sum(isinstance(e, dict) and e.get("recovered") is True and
               e.get("error_class") == "missing_depth" for e in errors)
    return {"recovered": soft, "blocking": len(errors) - soft}


def blocked(row):
    return bool(row.get("safety_events") or error_summary(row.get("skill_errors", []))["blocking"])


def summarize(trace, success, event_id):
    tools = [(i, e) for i, e in enumerate(trace) if e.get("kind") == "tool"]
    counts = Counter(e.get("call", {}).get("op", "unknown") for _, e in tools)
    turns = [t for t in trace if t.get("kind") == "agent_turn"]
    first = turns[0] if turns else {}
    first_calls = first.get("executed_calls", [])
    ops = [c["call"]["op"] for c in first_calls]
    active = [e for _, e in tools if e.get("t_end", 0) > e.get("t_start", 0)]
    last = active[-1] if active else {}
    finish = ("unobserved" if not success or not last else
              "automatic_recovery" if last.get("phase") in AUTO_PHASES else
              "policy" if last.get("policy_steps") or last.get("call", {}).get("op") == "vla_act" else "code")
    intervals = [(t["t_start"], t["t_end"]) for t in trace if t.get("kind") == "correction_segment"
                 and t.get("evidence", {}).get("verified") and t.get("phase") in {"completion", "pre", "recovery"}]
    v4 = any(e.get("kind") == "execution_protocol" and "start_mode" in e for e in trace)
    if v4:
        from ..v4.supervision import evidence
        proofs = evidence(trace, success)
    budget = next((t["action_budget"] for t in trace if t.get("kind") == "execution_protocol"), 0)
    policy_start = next((e["t_start"] for e in active if e.get("policy_steps") or e.get("call", {}).get("op") == "vla_act"), None)
    behavior = dict(first_input=first.get("input_sha256"), first_calls=digest([e["call"] for e in first_calls]),
                    first_requested=digest(first.get("requested_calls", [])),
                    first_parse_error=bool(first.get("parse_error")),
                    first_ops=ops, first_reasoning_tokens=first.get("response_metadata", {}).get("reasoning_tokens"),
                    first_grasp_place=ops[:2] == ["grasp", "place"],
                    reobservations=sum(t.get("barrier") == "reobserve_required" for t in turns),
                    effects=dict(Counter(e.get("effect", "unknown") for _, e in tools)),
                    finish_recoveries=sum(e.get("phase") == "finish_recovery" for _, e in tools),
                    policy_start=policy_start, action_budget=budget,
                    remaining_steps=max(0, budget - last.get("t_end", 0)))
    actions = []
    after_barrier = set()
    for i, e in tools:
        applied = e.get("applied_overrides", {})
        # A control barrier changes the NEXT plan, never the preceding motion.
        control = {p for p, used in applied.items() if isinstance(used, dict) and used.get("control")}
        used_patches = (set(applied) - control) | (after_barrier if e.get("phase") == "agent" else set())
        after_barrier = control
        if e.get("status") == "ok" and e.get("t_end", 0) > e.get("t_start", 0):
            eligible = (e.get("effect") not in UNCERTAIN and e.get("phase") == "agent"
                        and not e.get("policy_steps") and e.get("call", {}).get("op") != "vla_act"
                        and finish == "code"
                        and any(lo <= e["t_start"] < e["t_end"] <= hi for lo, hi in intervals))
            if v4:
                eligible = i in proofs and finish == "code"
            actions.append({"index": i, **({"progress_eligible": i in proofs,
                                           "verified_recovery": proofs.get(i, {}).get("phase") == "recovery"} if v4 else {}),
                            "op": e.get("call", {}).get("op"), "hash": e.get("action_hash") or digest(e.get("call", {})),
                            "credit_eligible": eligible, "effect": e.get("effect"),
                            "patches": sorted(used_patches), "start": e["t_start"], "end": e["t_end"]})
    excerpt = [dict(index=i, op=e.get("call", {}).get("op"), status=e.get("status"),
                    result=str(e.get("result", ""))[:200], phase=e.get("phase"), effect=e.get("effect"),
                    before=e.get("holding_before"), after=e.get("holding_after"))
               for i, e in tools[-3:]]
    result = dict(trace_excerpt=excerpt, actions=actions, operation_counts=dict(counts), finish_source=finish,
                  behavior=behavior,
                  guidance_patches=sorted({e["patch_id"] for e in trace if e.get("kind") == "patch_guidance"}),
                  recovery_calls=sum(e.get("phase") in AUTO_PHASES
                                     for _, e in tools))
    if v4:
        from ..v4.metrics import timeline
        result.update(timeline(trace, proofs, success))
        if any(e.get("v41") for e in trace):
            from ..v41.attribution import decisions, actual_sequences
            result["operation_sequence"]=actual_sequences(trace)
            result["task_decisions"],result["control_effects"]=decisions(trace)
            result["delayed_checks"]=[dict(index=j,check=e["delayed_check"]) for j,e in tools if "delayed_check" in e]
            for a in actions:
                a["verification_step"]=proofs.get(a["index"],{}).get("verification")
    if any(e.get("v42_grouping") for e in trace):
        for action in actions:
            action["before"] = trace[action["index"]].get("holding_before")
        result["local_recoveries"] = [e for e in trace if e.get("kind") == "local_recovery"]
        if any(e.get("perception") in {"shadow","advisory"} for e in trace):
            from ..v42.perception import assess, decisions as perception_decisions
            result["perception_checks"] = [dict(index=i, **assess(e)) for i,e in tools if e.get("status") == "ok"]
            result["perception_effects"] = perception_decisions(trace)
            result["perception_shown"] = sorted({e["patch_id"] for e in trace if e.get("kind") == "perception_prompt"})
    if success:
        return result
    # A timeout alone says nothing about the cause. Prefer specific observations.
    earliest = any(e.get("v42_grouping") for e in trace)
    incident = next((x for x in trace if x.get("kind") == "deviation" and x.get("reason")
                     in {"contact_lost","possible_empty_grasp","repeated_pose","stalled"}), None)
    for i, e in (tools if earliest else reversed(tools)):
        op = e["call"].get("op")
        before, after = e.get("holding_before") or {}, e.get("holding_after") or {}
        if (earliest and incident and op == "vla_act" and e.get("t_end") == incident.get("t_detect")):
            mechanism = observable = incident["reason"]
            stage = {"contact_lost":"transfer", "possible_empty_grasp":"grasp"}.get(mechanism, "recovery")
        elif e.get("error") == "ValueError: no depth at that pixel":
            mechanism, stage, observable = "depth_missing", "approach", "no_depth"
        elif op == "grasp" and after.get("candidate_holding") is False and after.get("command") == "close":
            mechanism, stage, observable = "empty_grasp_signal", "grasp", "closed_no_contact"
        elif op in {"move_rel", "move_to_pixel", "rotate"} and before.get("candidate_holding") and (
                after.get("command") == "close" and after.get("candidate_holding") is False):
            mechanism, stage, observable = "contact_lost_signal", "transfer", "closed_contact_lost"
        elif e.get("effect") in {"blocked", "unverified", "no_motion"}:
            mechanism, stage, observable = "tool_postcondition", "recovery", e["effect"]
        elif (op in {"grasp", "place", "push"} and counts[op] >= 2 and tools[-1][0] == i
              and tools[-2][1]["call"].get("op") == op and after.get("command")):
            mechanism, stage, observable = "repeated_terminal_action", (
                "approach" if op == "push" else op), [after["command"], after.get("candidate_holding")]
        else:
            continue
        result["failure_signature"] = dict(mechanism=mechanism, stage=stage, skill=op,
                                           observable_condition=observable, evidence_refs=[event_id],
                                           trace_index=i, diagnosis="observed_signal_not_cause")
        if earliest:
            result["failure_signature"].update(
                t_last_good=max((a["end"] for a in actions if a.get("progress_eligible")
                                 and a["end"] <= e.get("t_start", 0)), default=None),
                t_err=e.get("t_start"), t_detect=e.get("t_end"))
            if incident and op == "vla_act" and incident.get("t_detect") == e.get("t_end"):
                result["failure_signature"].update({k: incident[k] for k in ("t_err","t_detect","t_last_good") if k in incident})
            result["trace_excerpt"] = [
                dict(index=j, op=x.get("call", {}).get("op"), effect=x.get("effect"),
                     before=x.get("holding_before"), after=x.get("holding_after"))
                for j, x in tools if abs(j-i) <= 3]
        break
    return result


def behavior_changed(patch_id, old, new):
    """Compare executed calls/actions at activation, not just elapsed robot steps."""
    base = old.get("actions", [])
    return any(patch_id in action["patches"] and (i >= len(base) or action["hash"] != base[i]["hash"])
               for i, action in enumerate(new.get("actions", [])))


def credit_indices(patch_id, old, new):
    """Patch execution must overlap the successful chain, not just precede a rescue."""
    if new.get("finish_source") in {"automatic_recovery", "policy", "unobserved"}:
        return []
    base = old.get("actions", [])
    return [a.get("index", i) for i, a in enumerate(new.get("actions", []))
            if patch_id in a["patches"] and a.get("credit_eligible", "finish_source" not in new and "episode_file" not in new)
            and (i >= len(base) or a["hash"] != base[i]["hash"])]


def compact_row(row):
    return {key: row[key] for key in (
        "event_id", "case", "instruction", "success", "exit_reason", "source_split", "failure_signature",
        "trace_excerpt", "local_recoveries", "operation_counts", "recovery_calls", "guidance_patches", "triggered_patches",
        "costs", "safety_events", "finish_source", "agent_exit_reason", "controller", "skill_funnel") if key in row} | {"errors": error_summary(row.get("skill_errors", []))}
