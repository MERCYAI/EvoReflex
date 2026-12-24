"""Conservative immediate-next-view verification. No simulator object poses."""

import math
import re

import numpy as np

PROMPT = (
    " Previous code skill awaits verification. Images 3 and 4 show front and wrist immediately BEFORE that action. Images 1 and 2 are current. If clearly visible, add verification.target "
    "(object name), verification.following (boolean: moved with the gripper), and verification.tracks "
    "as two [u_before,v_before,u_now,v_now] target texture tracks, front and wrist in 512px coordinates. "
    "Never guess a missing track. Use unknown when occluded."
)


def pending(e):
    return (
        e.get("effect") == "unverified"
        and e.get("phase") == "agent"
        and e.get("status") == "ok"
        and e["t_end"] > e["t_start"]
        and not e.get("policy_steps")
        and not e.get("invalid_motion")
        and e.get("call", {}).get("op") != "vla_act"
        and not e.get("error")
        and not re.search(
            r"blocked|failed|no[ _](?:contact|motion|close|candidate)|lost[ _]contact",
            str(e.get("result", "")),
            re.I,
        )
    )


def track_metrics(before, after, tracks):
    """Check claimed tracks on independently recorded downsampled RGB, never on text alone."""
    if not isinstance(tracks, list) or len(tracks) != 2:
        return []
    result = []
    for a, b, track in zip(before, after, tracks, strict=True):
        if (
            not isinstance(track, list)
            or len(track) != 4
            or any(type(x) != int or not 0 <= x < 512 for x in track)
        ):
            return []
        u, v, x, y = [i * n // 512 for i, n in zip(track, [a.shape[1], a.shape[0]] * 2)]
        if min(v, y, u, x) < 2 or max(v, y) >= a.shape[0] - 2 or max(u, x) >= a.shape[1] - 2:
            return []
        old = a[v - 2 : v + 3, u - 2 : u + 3].astype(float)
        new = b[y - 2 : y + 3, x - 2 : x + 3].astype(float)
        fixed = b[v - 2 : v + 3, u - 2 : u + 3].astype(float)
        result.append(
            dict(
                shift=math.hypot(u - x, v - y),
                texture=float(old.std(axis=(0, 1)).mean()),
                residual=float(np.abs(old - new).mean()),
                stationary=float(np.abs(old - fixed).mean()),
            )
        )
    return result


def reason(e, verdict, tracks):
    if not pending(e) or e.get("observation_rejected"):
        return "ineligible"
    if (
        not isinstance(verdict, dict)
        or verdict.get("outcome") != "progress"
        or not isinstance(verdict.get("evidence"), str)
        or not verdict["evidence"].strip()
        or not isinstance(verdict.get("target"), str)
        or not verdict["target"].strip()
    ):
        return "missing_target_evidence"
    p = e["progress"]
    deltas = p.get("image_delta", [])
    if not p.get("changed") or len(deltas) != 2 or not all(x >= 0.3 for x in deltas):
        return "missing_dual_view_change"
    before, after = e["holding_before"], e["holding_after"]
    if (before.get("candidate_holding") or after.get("command") == "close") and not after.get(
        "candidate_holding"
    ):
        return "empty_or_lost_contact"
    if len(tracks) != 2 or not all(x["texture"] >= 5 and x["residual"] <= 35 for x in tracks):
        return "unverified_target_track"
    front, wrist = tracks
    if front["shift"] < 1 or front["stationary"] <= front["residual"] + 2:
        return "target_motion_ambiguous"
    if after.get("command") == "close" or e["call"]["op"] == "grasp":
        if (
            not after.get("candidate_holding")
            or verdict.get("following") is not True
            or p.get("dz", 0) < 0.003
            or wrist["shift"] > 3
        ):
            return "unverified_lift"
    return "verified_progress"


def check(trace, index, turn):
    e = trace[index]
    later = trace[index + 1 : turn + 1]
    if (
        not later
        or later[-1].get("kind") != "agent_turn"
        or later[-1].get("t_start") != e["t_end"]
        or any(
            r.get("kind") in {"tool", "agent_turn", "observation_error", "deviation", "safety_violation"}
            for r in later[:-1]
        )
    ):
        return False
    c = e.get("delayed_check", {})
    return (
        c.get("turn_index") == turn
        and c.get("at") == e["t_end"]
        and c.get("action_hash") == e.get("action_hash")
        and bool(e.get("action_hash"))
        and c.get("reason") == "verified_progress"
        and c.get("verdict") == later[-1].get("delayed_verdict")
        and reason(e, c.get("verdict"), c.get("tracks", [])) == "verified_progress"
    )


def verify(trace, verdict, t, views):
    index = next((i for i in range(len(trace) - 1, -1, -1) if trace[i].get("kind") == "tool"), None)
    if index is None or not pending(trace[index]):
        return None
    e = trace[index]
    if "delayed_check" in e:
        return False
    turn = next((i for i in range(len(trace) - 1, index, -1) if trace[i].get("kind") == "agent_turn"), None)
    if turn is None:
        return False
    tracks = (
        track_metrics(*views, verdict.get("tracks"))
        if views is not None and isinstance(verdict, dict)
        else []
    )
    trace[turn]["delayed_verdict"] = verdict
    e["delayed_check"] = dict(
        reason=reason(e, verdict, tracks),
        turn_index=turn,
        at=t,
        tracks=tracks,
        verdict=verdict,
        action_hash=e.get("action_hash"),
    )
    if check(trace, index, turn):
        e["visual_verification"] = verdict
        e["verification_state"] = "verified_progress"
        return True
    if e["delayed_check"]["reason"] == "verified_progress":
        e["delayed_check"]["reason"] = "wrong_observation_boundary"
    e["observation_rejected"] = True
    e["verification_state"] = "rejected"
    return False
