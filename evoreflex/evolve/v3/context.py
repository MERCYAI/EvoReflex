"""Deterministic model views. Never slice serialized JSON or drop a losing case."""
from __future__ import annotations

import difflib
import json

from .contracts import digest
from .observations import compact_row


def code_delta(patch, parent):
    from .patches import function_sources
    skills = function_sources(patch["changes"].get("skills_code", ""))
    original = function_sources(parent["parent_skills"])
    params = patch["changes"].get("parameters", {})
    from evoreflex.harness.code_agent import SKILL_DEFAULTS
    base = {**SKILL_DEFAULTS, **parent["parent_params"]}
    code = "\n".join(line for name, text in skills.items() for line in difflib.unified_diff(
        original.get(name, "").splitlines(), text.splitlines(), n=1, lineterm=""))
    guidance = patch["changes"].get("guidance", "")
    return dict(parameters={k: [base.get(k), v] for k, v in params.items()},
                code_diff=code[:700], guidance=guidance[:240], truncated=len(code) > 700 or len(guidance) > 240)


def project(value):
    if isinstance(value, list):
        return [project(item) for item in value]
    if not isinstance(value, dict):
        return value
    if {"event_id", "condition", "case", "success"} <= set(value):
        row = compact_row(value)
        row["condition"] = value["condition"]
        return row
    return {k: project(v) for k, v in value.items()}


def fit_context(request, limit):
    """Lose optional detail in a documented order. Required evidence must survive."""
    def encoded():
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    payload = project(request)
    if len(encoded()) <= limit:
        return payload
    payload["compression"] = dict(source=digest(request), omitted=[])
    omitted = payload["compression"]["omitted"]
    evidence = payload.get("evidence", {})
    if "examples" in evidence:
        omitted.append("general_examples")
        evidence.update(examples=[], truncated=True, next_cursor=0)
    if len(encoded()) <= limit:
        return payload
    for entry in payload.get("profile", {}).get("direct_capability_counts", {}).values():
        entry.pop("event_refs", None)
    for part in (payload, payload.get("feedback") or {}):
        for name in ("episodes", "group_episodes"):
            for row in part.get(name, []):
                row["trace_excerpt"] = row.get("trace_excerpt", [])[-1:]
                row.pop("costs", None)
                row.pop("operation_counts", None)
    omitted.append("redundant_refs_and_earlier_tool_feedback")
    if len(encoded()) <= limit:
        return payload
    for p in payload.get("patches", []):
        p["delta"] = {"parameters": p["delta"]["parameters"], "truncated": True}
        for key in ("hypothesis", "prediction"):
            p[key] = p[key][:100]
    for p in payload.get("parent_implementation", {}).get("parent_patches", []):
        for key in ("selftests", "selftest_receipt", "cases", "evidence_refs"):
            p.pop(key, None)
    omitted.append("long_patch_diffs_and_parent_selftests")
    if len(encoded()) <= limit:
        return payload
    # A single oversized group must not stop the rest of a round. This is a
    # bounded abstention (invalid proposal/merge), never a fabricated score.
    return None
