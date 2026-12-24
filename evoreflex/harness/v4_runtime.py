"""Public-observation controller for V4. No environment resets or oracle state."""
import json
import math

import numpy as np

from .feedback import UNCERTAIN
from .patch_registry import applicable
from .skill_sandbox import load_skills

# The chat endpoint only supplies text. The local runner interprets the plan.
PLAN_INSTRUCTION = (
    "This is a simulator. The Python simulation runner reads your JSON `calls` array as its action plan. "
    "You are only generating the plan as text. No native API function calls are involved."
)
EMPTY_PLAN_FEEDBACK = (
    "The last plan was empty, so the simulator did not advance. "
    "Use the current views to select a permitted operation for the next plan."
)
FORMAT = """
Return JSON only: {"hypothesis":"visible evidence","calls":[{"op":"move_rel","dz":0.02}],"next":"reobserve"}.
For reobserve, include a grounded operation in calls. The runner executes it before taking new images.
Use the documented argument types. Use next=finish only after inspecting the goal.
After a correction inspect both new views. Include "verification":{"outcome":"progress" or
"failed" or "unknown","evidence":"specific observed change in object or gripper"} about
the PREVIOUS action. Only after verified progress may you request "next":"handoff"
to return control to the original instruction. Use an empty list for a handoff.
A verification is never a substitute for new observations or environment completion."""
COORDINATED_FORMAT = FORMAT.replace(
    "For reobserve, include a grounded operation in calls. The runner executes it before taking new images.",
    "For reobserve, include a grounded operation in calls. Only after observing verified progress "
    "on a lift or repair, if the original policy is permitted and no more code is needed, you may "
    "leave calls empty for the runner to decide on a monitored return to the original goal. "
    "If the check is inconclusive, continue inspecting or correcting."
)
BUILTINS = {"move_rel", "move_to_pixel", "grasp", "place", "push", "rotate", "gripper", "vla_act"}


def state(session):
    images = session.task.agent_images(session.obs)
    return (session.eef.copy(), session.width,
            np.stack([np.asarray(images[k])[::8, ::8, :3] for k in ("agentview", "wrist")]).astype("float32"))


def measure(before, session):
    xyz, width, frames = state(session)
    delta = float(np.linalg.norm(xyz - before[0]))
    grip = abs(width - before[1])
    visual = [float(np.abs(a - b).mean()) for a, b in zip(frames, before[2])]
    return dict(displacement=delta, width_delta=grip, image_delta=visual,
                changed=bool(delta >= .003 or grip >= .003 or session.done),
                visual_change=max(visual) >= .3)


def signal(event):
    before, after = event["holding_before"], event["holding_after"]
    if after["command"] == "close" and not after["candidate_holding"]:
        if before["candidate_holding"]:
            return "contact_lost"
        return "possible_empty_grasp"
    if not event["progress"]["changed"] and not event["progress"]["visual_change"]:
        return "stalled"
    return None


def native_prefix(session, execute):
    """S1 owns the entire original horizon. A weak signal cannot spend S2 budget."""
    while session._budget():
        start = session.t
        event = execute({"op": "vla_act", "prompt": session.task.instruction,
                         "steps": min(10, session.task.max_steps - start)}, "s1_first")
        if event["status"] != "ok":
            return False
        if session.t <= start or session.t > session.task.max_steps:
            raise RuntimeError("Invalid S1 prefix progress")
    return not session.done and session.t == session.task.max_steps


def drive(session, execute, trace, *, routing=None, barrier=None):
    """Run one fresh block at a time. A weak signal is never a success label."""
    # Host control starts only outside the scoped patch context.
    if session.route != "code_policy":
        raise ValueError("Cannot enter S1 on a pure Code route")
    weak, last = 0, session.t
    start = last
    positions = [session.eef.copy()]
    while session._budget():
        if barrier is not None and barrier():
            trace.append(dict(kind="policy_check", source="policy", reason="controller_permission",
                              t_last_good=last, t_err=last, t_detect=session.t))
            return trace[-1]
        event = execute({"op": "vla_act", "steps": min(10, session.task.max_steps - session.t),
                         "prompt": session.task.instruction}, "s1_first")
        if event["status"] != "ok" or session.done or not session._budget():
            return None
        reason = signal(event)
        positions.append(session.eef.copy())
        if len(positions) >= 4 and np.linalg.norm(positions[-1] - positions[-3]) < .003:
            reason = reason or "repeated_pose"
        if routing:
            from evoreflex.evolve.v42.routing import early_review
            if reason and reason != "contact_lost" and early_review(
                    routing, session.task.instruction, session.task.max_steps-session.t,
                    session.t-start, event["holding_after"]["candidate_holding"], reason):
                trace.append(dict(kind="budget_review", t=session.t, reason=reason,
                                  remaining=session.task.max_steps-session.t))
                # Retain the actual weak signal and suspect interval in the audit.
                break
        elif session.task.max_steps - session.t <= 20 and session.t - start >= 20 and not reason:
            reason = "check_remaining_budget"
            break
        if not reason:
            last, weak = session.t, 0
            continue
        weak += 1
        if reason == "contact_lost" or weak == 2 or session.t <= event["t_start"]:
            break
    else:
        return None
    # Budget checks get observations, but alone cannot label a recovery.
    incident = dict(kind="policy_check" if reason == "check_remaining_budget" else "deviation", source="policy",
                    reason=reason, t_last_good=last, t_err=last, t_detect=session.t)
    trace.append(incident)
    return incident


def available(session, patches):
    available_ops = set(BUILTINS) | set(session.skills)
    if session.route == "code":
        available_ops.discard("vla_act")
    for patch in patches:
        if not applicable(patch, session):
            continue
        for name in load_skills(patch["changes"].get("skills_code", "")):
            if applicable(patch, session, {"op": name}):
                available_ops.add(name)
        if patch["capability_route"] == "code" and applicable(patch, session, {"op": "vla_act"}):
            available_ops.discard("vla_act")
    return sorted(available_ops)


def finite(v):
    return type(v) in (int, float) and -1e8 < v < 1e8 and math.isfinite(v)


def parse(raw, allowed, limit):
    try:
        d = json.loads(raw)
    except (ValueError, TypeError):
        return {}, "Return one JSON object without markdown."
    if not isinstance(d, dict) or not isinstance(d.get("calls"), list) or d.get("next") not in ("finish", "reobserve", "handoff"):
        return {}, "Require a calls list and next=finish, reobserve or handoff."
    if len(d["calls"]) > limit:
        return {}, f"At most {limit} calls allowed."
    if d["next"] == "handoff" and ("vla_act" not in allowed or d["calls"]):
        return {}, "Handoff requires policy permission and an empty calls list."
    if "verification" in d:
        v = d["verification"]
        if (not isinstance(v, dict) or v.get("outcome") not in ("progress", "unknown", "failed")
                or not isinstance(v.get("evidence"), str) or not v["evidence"].strip()):
            return {}, "Verification requires outcome and observed evidence."
    for c in d["calls"]:
        if not isinstance(c, dict) or c.get("op") not in allowed:
            return {}, "Unknown or unavailable tool."
        op = c["op"]
        if op not in BUILTINS:
            continue
        allowed_fields = {
            "move_rel": {"dx", "dy", "dz"}, "rotate": {"deg"}, "gripper": {"state"},
            "vla_act": {"steps", "prompt"}, "push": {"dx", "dy", "dz"},
            "grasp": {"depth", "lift", "center_u", "center_v"},
            "place": {"dz"}, "move_to_pixel": {"dz"}}[op]
        if op in ("grasp", "place", "push", "move_to_pixel"):
            allowed_fields.update({"camera", "u", "v"})
            if (not {"u", "v"} <= c.keys() or c.get("camera", "agentview") not in ("agentview", "wrist")
                    or ("center_u" in c) != ("center_v" in c)):
                return {}, "Pixel calls require a valid camera and coordinate pair."
        if set(c) - {"op"} - allowed_fields:
            return {}, f"Unexpected argument for {op}."
        for key, lo, hi in (("u", 0, 511), ("v", 0, 511), ("center_u", 0, 511), ("center_v", 0, 511),
                            ("dx", -.3, .3), ("dy", -.3, .3), ("dz", -.3, .3), ("depth", 0, .15),
                            ("lift", 0, .5), ("deg", -360, 360)):
            if key in c and (not finite(c[key]) or not lo <= c[key] <= hi):
                return {}, f"{key} must be a number in [{lo},{hi}]."
        if op == "gripper" and c.get("state") not in ("open", "close"):
            return {}, "Use state=open or close."
        if op == "rotate" and "deg" not in c:
            return {}, "Missing rotation deg."
        if op == "vla_act" and (type(c.get("steps", 1)) is not int or not 1 <= c.get("steps", 1) <= 200
                                or not isinstance(c.get("prompt", ""), str)):
            return {}, "Policy needs integer steps 1..200 and an optional string prompt."
    return d, None


def verify_previous(trace, verdict, t):
    previous = next((e for e in reversed(trace) if e.get("kind") == "tool"), None)
    if (not verdict or previous is None or previous["t_end"] != t or previous["phase"] != "agent"
            or previous.get("policy_steps") or previous.get("effect") in UNCERTAIN
            or previous.get("observation_rejected")):
        return False
    if verdict["outcome"] == "failed":
        previous["observation_rejected"] = True
        trace.append(dict(kind="deviation", source="skill", reason="observation_failed",
                          t_err=previous["t_start"], t_detect=t))
        return False
    p = previous["progress"]
    if verdict["outcome"] == "progress" and p["changed"] and p["visual_change"]:
        previous["visual_verification"] = verdict
        return True
    return False
