"""Public sensor heuristics. No goal, object pose, split or init state inputs."""

import math

import numpy as np

VERSION = "public_rgb_v1"
TOOLS = (
    "detect_empty_grasp",
    "verify_grasp",
    "detect_contact_loss",
    "track_object",
    "verify_placement",
)
OPS = ("grasp", "gripper", "place", "move_to_pixel", "move_rel", "push", "rotate")


def track_object(before, after, call):
    """Small, bounded front-view RGB template search. Ambiguous matches abstain."""
    if call.get("camera", "agentview") != "agentview" or call.get("op") != "grasp":
        return None
    try:
        u, v = (float(call[k]) for k in ("u", "v"))
    except (KeyError, TypeError, ValueError):
        return None
    if not (0 <= u < 512 and 0 <= v < 512):
        return None
    a, b = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    if a.shape != b.shape or a.ndim != 3 or a.shape[-1] != 3:
        return None
    h, w = a.shape[:2]
    x, y = int(u * w / 512), int(v * h / 512)
    if not (2 <= x < w - 2 and 2 <= y < h - 2):
        return None
    template = a[y - 2 : y + 3, x - 2 : x + 3]
    if not np.isfinite(template).all() or template.std(axis=(0, 1)).mean() < 5:
        return None
    x0, y0 = max(0, x - 10), max(0, y - 10)
    region = b[y0 : y + 11, x0 : x + 11]
    windows = np.lib.stride_tricks.sliding_window_view(region, (5, 5), axis=(0, 1))
    cost = np.abs(windows - template.transpose(2, 0, 1)).mean(axis=(2, 3, 4))
    if cost.size < 2 or not np.isfinite(cost).all():
        return None
    low, second = np.partition(cost.ravel(), 1)[:2]
    if low > 25 or second < low + 3:
        return None
    j, i = np.unravel_index(cost.argmin(), cost.shape)
    return dict(
        shift=math.hypot(x0 + i + 2 - x, y0 + j + 2 - y),
        residual=float(low),
        pixel=[u, v],
    )


def detect_empty_grasp(before, after, track):
    if (
        not track
        or before.get("candidate_holding") is not False
        or after.get("command") != "close"
        or not isinstance(after.get("width_m"), (int, float))
    ):
        return None
    if (
        after["width_m"] <= 0.01
        and after.get("candidate_holding") is False
        and track["shift"] < 1
    ):
        return True
    if after.get("candidate_holding") is True and track["shift"] >= 2:
        return False
    return None


def verify_grasp(after, delayed):
    if after.get("command") != "close":
        return None
    if (
        after.get("candidate_holding") is True
        and delayed.get("reason") == "verified_progress"
        and (delayed.get("verdict") or {}).get("following") is True
    ):
        return True
    return None


def detect_contact_loss(before, after, progress):
    if before.get("candidate_holding") is not True or after.get("command") != "close":
        return None
    if after.get("candidate_holding") is True:
        return False
    d = progress.get("image_delta", [])
    if (
        after.get("candidate_holding") is False
        and len(d) == 2
        and min(d) >= 0.3
        and progress.get("width_delta", 0) >= 0.003
    ):
        return True
    return None


def verify_placement(after, evidence):
    if after.get("command") != "open" or evidence.get("stable") is not True:
        return None
    inside = evidence.get("inside_region_3d")
    return inside if type(inside) is bool else None


def assess(event):
    before, after = event.get("holding_before") or {}, event.get("holding_after") or {}
    track = event.get("v42_track")
    check = event.get("delayed_check") or {}
    results = dict(
        detect_empty_grasp=detect_empty_grasp(before, after, track),
        verify_grasp=verify_grasp(after, check),
        detect_contact_loss=detect_contact_loss(
            before, after, event.get("progress", {})
        ),
        track_object=True if track else None,
        verify_placement=verify_placement(after, event.get("placement_evidence", {})),
    )
    conflict = results["verify_grasp"] and (
        results["detect_empty_grasp"] or results["detect_contact_loss"]
    )
    if conflict:
        results = dict.fromkeys(TOOLS)
    return dict(
        version=VERSION,
        at=event.get("t_end"),
        op=event.get("call", {}).get("op"),
        track=track,
        results=results,
        conflict=bool(conflict),
        unknown=[k for k, v in results.items() if v is None],
    )


def validate_rule(changes, trigger, route):
    if (
        set(changes) != {"perception"}
        or route != "code_policy"
        or not trigger.get("operations")
    ):
        raise ValueError(
            "Perception only advises mixed execution after a named operation"
        )
    rule = changes["perception"]
    if (
        not isinstance(rule, dict)
        or set(rule) != {"tool", "expected", "next_op"}
        or rule["tool"] not in TOOLS
        or rule["next_op"] not in OPS
        or type(rule["expected"]) is not bool
    ):
        raise ValueError("Invalid bounded perception rule")


def advise(session, patches, trace, enabled):
    from evoreflex.harness.patch_registry import applicable

    last = next(
        (i for i in reversed(range(len(trace))) if trace[i]["kind"] == "tool"), None
    )
    if last is None:
        return ""
    event = trace[last]
    if (
        event.get("t_end") != session.t
        or event.get("status") != "ok"
        or any(
            r.get("kind") in {"agent_turn", "safety_violation", "observation_error"}
            for r in trace[last + 1 :]
        )
    ):
        return ""
    result = assess(event)
    prompts = []
    for patch in patches:
        if patch.get("layer") != "perception" or not applicable(
            patch, session, event["call"]
        ):
            continue
        rule = patch["changes"]["perception"]
        tool = rule["tool"]
        if tool not in enabled or result["results"][tool] is not rule["expected"]:
            continue
        trace.append(
            dict(
                kind="perception_prompt",
                patch_id=patch["id"],
                source=last,
                t=session.t,
                next_op=rule["next_op"],
                observation=result,
            )
        )
        prompts.append(
            f"Local check {tool} suggests {rule['expected']}. Independently inspect both views "
            f"before considering {rule['next_op']}. This cannot verify progress or completion."
        )
    return "\n".join(prompts)


def decisions(trace):
    """Only an immediate, actually executed next operation is a possible witness."""
    pending, active, results = {}, {}, {}
    for i, event in enumerate(trace):
        kind = event.get("kind")
        if kind == "perception_prompt":
            pending[event["patch_id"]] = event
        elif kind == "agent_turn":
            active, pending = pending, {}
        elif kind == "tool":
            for pid, rule in active.items():
                if (
                    event.get("phase") == "agent"
                    and event.get("status") == "ok"
                    and event["t_end"] > event["t_start"] == rule["t"]
                    and event["call"]["op"] == rule["next_op"]
                ):
                    results.setdefault(pid, []).append(i)
            active, pending = {}, {}
    return results
