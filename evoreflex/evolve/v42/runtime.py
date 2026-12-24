"""Explicitly enrolled, version-locked local recovery. Only public inputs."""

import re

from .perception import TOOLS, VERSION


def runtime_settings(protocol, config):
    flags = protocol.features()
    allowed = []
    if flags["perception"] == "advisory":
        for item in config.get("calibrated_tools", []):
            if (
                item.get("version") != VERSION
                or item.get("tool") not in TOOLS
                or not all(
                    type(item.get(k)) is int and item[k] > 0
                    for k in ("positives", "negatives")
                )
                or not re.fullmatch("[a-f0-9]{64}", str(item.get("evidence_hash")))
            ):
                raise ValueError(
                    "Advisory tools need versioned, independent positive/negative checks"
                )
            allowed.append(item["tool"])
        if not allowed:
            raise ValueError("Missing perception calibration record")
    rules = config.get("recovery_rules", []) if flags["local_recovery"] else []
    if flags["local_recovery"] and not rules:
        raise ValueError("Supply a version-locked released recovery rule")
    for rule in rules:
        if (
            set(rule) != {"released_hash", "signal", "op", "steps"}
            or not re.fullmatch("[a-f0-9]{64}", str(rule["released_hash"]))
            or rule["signal"]
            not in ("repeated_pose", "stalled", "possible_empty_grasp", "contact_lost")
            or not re.fullmatch("[a-zA-Z][a-zA-Z0-9_]*", str(rule["op"]))
            or type(rule["steps"]) is not int
            or not 1 <= rule["steps"] <= 80
        ):
            raise ValueError("Invalid local recovery rule")
    return dict(flags, calibrated=allowed, rules=rules)


def attempt_local(session, incident, trace, patches, rules, execute):
    """At most one attempt in this episode. Pending evidence always returns to S2."""
    from evoreflex.harness.patch_registry import applicable
    from evoreflex.harness.skill_sandbox import load_skills

    if (
        not incident
        or incident.get("kind") != "deviation"
        or session.route != "code_policy"
        or session.done
        or any(
            e.get("kind") in {"local_recovery", "safety_violation", "observation_error"}
            or e.get("status") == "error"
            for e in trace
        )
    ):
        return None
    candidates = []
    for rule in rules:
        if (
            rule["signal"] != incident["reason"]
            or session.task.max_steps - session.t < rule["steps"] + 10
        ):
            continue
        op = rule["op"]
        call = {"op": op}
        for patch in patches:
            if (
                patch.get("layer") != "skill"
                or patch["hash"] != rule["released_hash"]
                or patch["capability_route"] != "code"
                or op in session.disabled_skills
                or not applicable(patch, session, call)
                or op not in load_skills(patch["changes"].get("skills_code", ""))
            ):
                continue
            candidates.append((rule, patch, call))
    if len(candidates) != 1:
        return None
    rule, patch, call = candidates[0]
    state = session.holding_status()
    if type(state.get("candidate_holding")) is not bool or state.get("command") not in {
        "open",
        "close",
    }:
        return None
    if rule["signal"] in {"possible_empty_grasp", "contact_lost"} and (
        state["command"] != "close" or state["candidate_holding"] is not False
    ):
        return None
    note = dict(
        kind="local_recovery",
        patch_hash=patch["hash"],
        reason=incident["reason"],
        at=session.t,
    )
    trace.append(note)
    session.local_limit = session.t + rule["steps"]
    try:
        result = execute(call, "local_recovery")
    finally:
        session.local_limit = None
    note.update(
        end=session.t,
        status=result["status"],
        outcome="completed" if session.done else "needs_independent_check",
    )
    return note
