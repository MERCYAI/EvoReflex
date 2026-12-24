"""Derive positive intervals from the actual tool timeline, independently of publication."""
from __future__ import annotations

from collections import Counter
import hashlib

from evoreflex.harness.feedback import UNCERTAIN


def evidence(trace, success):
    """Return validated action witnesses. Motion, model claims and gripper width alone never qualify."""
    good, pending, deviation = {}, [], None
    for i, event in enumerate(trace):
        if event.get("kind") == "deviation":
            deviation = event
            pending.clear()
            continue
        if event.get("kind") != "tool":
            continue
        start, end = event["t_start"], event["t_end"]
        delayed=False
        if "delayed_check" in event:
            from ..v41.delayed import check
            t=event["delayed_check"].get("turn_index",-1)
            delayed=type(t) is int and i<t<len(trace) and check(trace,i,t)
        if ((event.get("effect") in UNCERTAIN and not delayed) or event.get("status") != "ok" or
                end <= start or event.get("invalid_motion")):
            if not event.get("policy_steps"):
                deviation = dict(t_err=start, t_detect=end, source="skill")
            pending.clear()
            continue
        if event.get("policy_steps") or event["call"]["op"] == "vla_act" or event["phase"] != "agent":
            pending.clear()
            continue
        op = event["call"]["op"]
        signal = event.get("progress", {})
        if not signal.get("changed"):
            pending.clear()
            continue
        terminal = success and event["effect"] == "task_done"
        previous = pending[-1] if pending else None
        if previous is not None and trace[previous]["t_end"] != start:
            pending.clear()
        if op == "grasp" and pending and trace[pending[-1]]["call"]["op"] == "grasp":
            pending.clear()
        pending.append(i)
        # Release with a real displacement after sustained contact, or a fresh visual
        # verification corroborated by physical state change. Never use future actions as inputs.
        visual = event.get("visual_verification")
        verified = terminal or delayed or (visual and signal.get("visual_change") and
                                visual.get("outcome") == "progress" and visual.get("evidence"))
        if not verified:
            if op in {"place", "gripper", "push"} or event.get("observation_rejected"):
                pending.clear()
            continue
        chain = [i]
        carrying = event.get("holding_before", {}).get("candidate_holding")
        grounded = op in {"grasp", "move_to_pixel", "push"}
        for j in reversed(pending[:-1]):
            prior = trace[j]
            action = prior["call"]["op"]
            if carrying and prior["holding_after"]["candidate_holding"] and action in {
                    "grasp", "move_rel", "rotate", "move_to_pixel"}:
                carrying = prior["holding_before"]["candidate_holding"]
                grounded = action == "grasp"
            elif grounded and action in {"move_rel", "move_to_pixel", "rotate"} and prior.get("progress", {}).get("visual_change"):
                pass
            else:
                break
            chain.append(j)
        for j in reversed(chain):
            tool = trace[j]
            if j in good or tool.get("observation_rejected"):
                continue
            core = deviation is not None and tool["t_start"] >= deviation["t_detect"]
            good[j] = dict(start=tool["t_start"], end=tool["t_end"], verification=end,
                           verified_by="environment" if terminal else "delayed_dual_view" if delayed else "visual_and_motion",
                           operation=tool["call"]["op"], executor="code",
                           phase="recovery" if core else "completion" if j == i and terminal else "pre",
                           deviation=deviation if core else None)
        deviation = None
        pending.clear()
    return good


def segments(ep, arrays, *, required=()):
    import numpy as np
    n = ep.num_steps
    if (any(len(arrays[k]) != n for k in ("state", "action", "image", "wrist_image", "code"))
            or not np.isfinite(arrays["action"]).all() or not np.isfinite(arrays["state"]).all()):
        raise ValueError("Invalid synchronized V4 arrays")
    positive = evidence(ep.agent_trace, ep.success)
    blocks = []
    for i, item in sorted(positive.items()):
        start, end = item["start"], item["end"]
        recorded_hash = ep.agent_trace[i].get("action_hash")
        if recorded_hash and hashlib.sha256(np.asarray(arrays["action"][start:end], dtype="<f4").tobytes()).hexdigest() != recorded_hash:
            raise ValueError("Tool and array evidence differ")
        if not 0 <= start < end <= n or not np.all(arrays["code"][start:end]):
            raise ValueError("Correction includes unobserved or autonomous policy actions")
        if blocks and blocks[-1]["end"] > start:
            raise ValueError("Overlapping action intervals")
        if not blocks or blocks[-1]["end"] != start:
            blocks.append(dict(start=start, end=end, executor="code", repeats=1, core=[],
                               task=f"{ep.task_suite}/{ep.task_id}", tools=[], phases=[]))
        block = blocks[-1]
        block["end"] = end
        block["tools"].append(i)
        block["phases"].append(item["operation"])
        if item["phase"] == "recovery":
            block["core"].append([start - block["start"], end - block["start"]])
    result = []
    for block in blocks:
        length = block["end"] - block["start"]
        if length < 15:
            continue
        block.update(phase="recovery" if block["core"] else block["phases"][-1],
                     realized_frames=length)
        result.append(block)
    valid = {i for block in result for i in block["tools"]}
    if required and not valid.intersection(required):
        result, valid = [], set()
    corrected = any((positive[i].get("deviation") or {}).get("source") == "policy" for i in valid)
    return result, dict(witnesses={str(i): positive[i] for i in sorted(valid)}, corrected=corrected,
                        masked=n - sum(b["realized_frames"] for b in result),
                        operations=dict(Counter(positive[i]["operation"] for i in valid)))
