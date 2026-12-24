"""Public-observation support rules and conservative training segment evidence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROUTES = {"code", "code_policy", "code_icl"}


def support_context(harness, task, policy_version):
    """Return current-task guidance and disabled custom skill names, without grader inputs."""
    guidance, disabled, events, ids = [], set(), [], set()
    if not getattr(harness, "support_rules", []):
        return guidance, disabled, events
    task_key = f"{task.suite_name}:{task.task_id}"
    for rule in getattr(harness, "support_rules", []):
        if not isinstance(rule, dict) or not isinstance(rule.get("id"), str) or not rule["id"] or rule["id"] in ids:
            raise ValueError("support rules require unique nonempty ids")
        ids.add(rule["id"])
        if rule.get("kind") not in {"guidance", "skill"} or type(rule.get("enabled", True)) is not bool:
            raise ValueError("unsupported support rule kind or enabled flag")
        tasks = rule.get("tasks", [])
        if not isinstance(tasks, list) or any(not isinstance(t, str) for t in tasks):
            raise ValueError("support rule tasks must be explicit strings")
        if tasks and task_key not in tasks:
            continue
        if rule.get("policy_version") and rule["policy_version"] != policy_version:
            continue
        enabled = rule.get("enabled", True)
        if rule["kind"] == "skill":
            skill = rule.get("skill")
            if not isinstance(skill, str) or not skill:
                raise ValueError("skill support requires a custom skill name")
            if not enabled:
                disabled.add(skill)
        elif enabled:
            text = rule.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("guidance support requires text")
            guidance.append(f"[{rule['id']}] {text}")
        events.append({"kind": "support_rule_activated", "rule_id": rule["id"], "enabled": enabled,
                       "support_kind": rule["kind"], "task": task_key})
    return guidance, disabled, events


def public_fingerprint(images, state):
    digest = hashlib.sha256()
    for key in sorted(images):
        arr = np.ascontiguousarray(images[key])
        digest.update(key.encode())
        digest.update(str((arr.shape, str(arr.dtype))).encode())
        digest.update(arr.tobytes())
    digest.update(np.asarray(state, dtype=np.float64).tobytes())
    return digest.hexdigest()


def training_demo(path, instruction, task=None):
    """Load an explicitly admitted training demonstration, never an evaluation trajectory."""
    if not path:
        raise ValueError("code_icl requires an explicit training demonstration")
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if data.get("split") != "train" or data.get("authorized") is not True or data.get("instruction") != instruction:
        raise ValueError("demonstration must be authorized training data with the exact task instruction")
    if task is not None and (data.get("task_suite"), data.get("task_id")) != (task.suite_name, task.task_id):
        raise ValueError("demonstration task identity mismatch")
    if "path" in data:
        from evoreflex.logs.schema import decode_arrays
        source = (p.parent / data["path"]).resolve()
        if hashlib.sha256(source.read_bytes()).hexdigest() != data.get("sha256"):
            raise ValueError("demonstration source hash mismatch")
        with np.load(source, allow_pickle=False) as archive:
            arrays = decode_arrays(dict(archive))
        frames = []
        for key in ("image", "wrist_image"):
            images = arrays.get(key, [])
            if len(images):
                frames.extend(images[i] for i in np.linspace(0, len(images) - 1, min(3, len(images)), dtype=int))
        if not frames:
            raise ValueError("demonstration contains no aligned camera images")
        return str(data.get("guidance", "Transfer task structure, never old scene coordinates.")), frames
    from PIL import Image
    frames = []
    for name in data.get("frames", [])[:6]:
        image_path = (p.parent / name).resolve()
        if not image_path.is_relative_to(p.parent.resolve()):
            raise ValueError("demonstration image escapes its artifact directory")
        with Image.open(image_path) as im:
            frames.append(np.asarray(im.convert("RGB")))
    if not frames:
        raise ValueError("demonstration requires actual training frames")
    return str(data.get("guidance", "Transfer task structure, never old scene coordinates.")), frames


def append_completion_evidence(trace, success, final_step, reflex_t=0):
    """Label only the last successful control continuation, not imagined recovery phases."""
    if not success:
        return
    starts = [(i, e["t_start"]) for i, e in enumerate(trace)
              if e.get("kind") == "tool" and e.get("status") == "ok"
              and e.get("phase") != "reflex" and e.get("t_end", 0) == final_step
              and e.get("t_start", final_step) < final_step]
    if not starts:
        return
    i, start = starts[-1]
    evidence_indices = [i]
    # A decision can contain several dependent successful calls. Keep that entire
    # final decision only when no tool error occurred within it.
    turns = [(j, e) for j, e in enumerate(trace[:i]) if e.get("kind") == "agent_turn"
             and e.get("t_end") == final_step and e.get("t_start", final_step) <= start]
    if turns:
        j, turn = turns[-1]
        if not any(e.get("kind") == "tool" and e.get("status") == "error" for e in trace[j:i + 1]):
            start = turn["t_start"]
            evidence_indices.append(j)
    start = max(int(start), int(reflex_t))
    if start < final_step:
        trace.append({"kind": "correction_segment", "phase": "completion", "t_start": start, "t_end": final_step,
                      "evidence": {"verified": True, "source": "environment_success",
                                   "reason": "final successful continuation after last decision boundary",
                                   "trace_indices": evidence_indices}})
