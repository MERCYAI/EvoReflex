"""Condition-scoped v3 patches. Triggers inspect public runtime state only.

The executor restores parent parameters/skills/routes after every call. A Code
patch cannot reach policy through nested SkillAPI.vla calls. Guidance injection
is logged separately from actual code/parameter activation; neither proves causality.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy

from evoreflex.evolve.v3.contracts import digest
from evoreflex.evolve.v3.patches import overlap, TRIGGER_FIELDS
from .skill_sandbox import load_skills


def validate_registry(patches):
    ids = set()
    for patch in patches:
        if patch["id"] in ids or patch["hash"] != digest({k: v for k, v in patch.items() if k != "hash"}):
            raise ValueError("Duplicate or modified v3 patch")
        ids.add(patch["id"])
        # Allow only the explicitly scoped post-release restrictions.
        if "start_mode" in patch["trigger"]:
            mode = patch["trigger"]["start_mode"]
            hybrid = (mode == "hybrid" and patch.get("layer") == "task"
                      and patch["capability_route"] == "code_policy"
                      and set(patch["changes"]) == {"guidance"})
            code = (mode == "code" and patch.get("layer") == "skill"
                    and patch["capability_route"] == "code"
                    and patch["scope"] == [["libero_spatial_task", 4]]
                    and patch["id"] == "dbafd2c92c2a_code_0"
                    and set(patch["changes"]) == {"guidance", "skills_code"})
            if not (hybrid or code):
                raise ValueError("Invalid deployment start restriction")
        if set(patch["trigger"]) - (TRIGGER_FIELDS | {"start_mode"}) or patch["capability_route"] not in {"code", "code_policy"}:
            raise ValueError("Unauthorized v3 condition or capability")
        load_skills(patch["changes"].get("skills_code", ""))
    for i, a in enumerate(patches):
        for b in patches[i + 1:]:
            if overlap(a, b) and set(a["write_set"]) & set(b["write_set"]):
                raise ValueError("Conflicting same-condition writes need an explicit selected alternative")


def start_matches(patch, session):
    if "start_mode" not in patch["trigger"]:
        return True
    if patch["trigger"]["start_mode"] == "code":
        return (getattr(session, "effective_start_mode", None) == "code"
                and getattr(session, "route", None) == "code"
                and [session.task.suite_name, session.task.task_id] in patch["scope"])
    return (patch["trigger"]["start_mode"] == "hybrid"
            and getattr(session, "effective_start_mode", None) == "hybrid"
            and getattr(session, "route", None) == "code_policy")


def applicable(patch, session, call=None):
    if not start_matches(patch, session):
        return False
    if [session.task.suite_name, session.task.task_id] not in patch["scope"]:
        return False
    trigger = patch["trigger"]
    state = session.holding_status()
    if "holding" in trigger and trigger["holding"] != state["candidate_holding"]:
        return False
    if "gripper" in trigger and trigger["gripper"] != state["command"]:
        return False
    if session.t < trigger.get("min_step", 0) or session.t > trigger.get("max_step", float("inf")):
        return False
    if call is not None and "operations" in trigger and call.get("op") not in trigger["operations"]:
        return False
    return True


def guidance(patches, session, trace, *, v4=False):
    pieces = []
    for patch in patches:
        if patch.get("layer") == "perception":
            continue
        match = applicable(patch, session)
        if v4:
            names = sorted(load_skills(patch["changes"].get("skills_code", "")))
            trace.append(dict(kind="patch_condition", patch_id=patch["id"], matched=match, t=session.t,
                              skills=names, layer=patch.get("layer", "task")))
        if match:
            # Keep the tested prompt byte-identical. Routing is internal.
            public_trigger = {k: v for k, v in patch["trigger"].items() if k != "start_mode"}
            pieces.append(f"[{patch['id']}] route={patch['capability_route']}; condition={public_trigger}\n"
                          + patch["changes"].get("guidance", "") + "\nCompletion: " + patch["completion_check"]
                          + "\nFallback: " + patch["fallback"])
            if v4:
                pieces[-1] += ("\nPreconditions: " + patch.get("preconditions", "see trigger") +
                               "\nProgress: " + patch.get("progress_check", patch["completion_check"]))
                if len("\n".join(pieces).encode()) > 18000:
                    pieces.pop()
                    trace.append(dict(kind="guidance_truncated", patch_id=patch["id"], t=session.t))
                    continue
            trace.append(dict(kind="patch_guidance", patch_id=patch["id"], t=session.t,
                              patch_hash=patch["hash"], causal_claim=False,
                              **(dict(layer=patch["layer"],expected_behavior=patch["expected_behavior"])
                                 if "expected_behavior" in patch else {})))
    result = "\n".join(pieces)
    if len(result.encode()) > 18000:
        raise ValueError("Applicable v3 guidance exceeds the frozen context byte budget")
    return result


class _ObservedMap(dict):
    """Expose identical values, recording the overrides actually read by the executor."""
    def __init__(self, values):
        super().__init__(values)
        self.reads = set()

    def __getitem__(self, key):
        self.reads.add(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.reads.add(key)
        return super().get(key, default)


@contextmanager
def activate(patches, session, call, trace, usage=None):
    saved = session.P, session.skills, session.route
    session.P, session.skills = copy.deepcopy(session.P), dict(session.skills)
    active = []
    try:
        for patch in patches:
            if patch.get("layer") != "perception" and applicable(patch, session, call):
                session.P.update(patch["changes"].get("parameters", {}))
                session.skills.update(load_skills(patch["changes"].get("skills_code", "")))
                if patch["capability_route"] == "code":
                    session.route = "code"  # The most restrictive active capability wins.
                active.append(patch["id"])
                trace.append(dict(kind="patch_activation", patch_id=patch["id"], patch_hash=patch["hash"],
                                  t=session.t, operation=call.get("op"), route=session.route,
                                  changed_parameters=sorted(patch["changes"].get("parameters", {})),
                                  changed_skills=sorted(load_skills(patch["changes"].get("skills_code", ""))),
                                  causal_claim=False))
        if usage is not None:
            params, skills = _ObservedMap(session.P), _ObservedMap(session.skills)
            session.P, session.skills = params, skills
        try:
            yield active
        finally:
            if usage is not None:
                for patch in patches:
                    if patch["id"] not in active:
                        continue
                    used = [name for name, value in patch["changes"].get("parameters", {}).items()
                            if name in params.reads and value != saved[0].get(name)]
                    used_skills = skills.reads.intersection(load_skills(patch["changes"].get("skills_code", "")))
                    if used or used_skills:
                        usage[patch["id"]] = dict(parameters=sorted(used), skills=sorted(used_skills))
    finally:
        session.P, session.skills, session.route = saved
