"""Atomic patches, frozen repair groups and observed contribution accounting."""
from __future__ import annotations

import ast
from collections import defaultdict

from .contracts import ROUTES, digest, paired
from .observations import behavior_changed, blocked, credit_indices

STAGES = {"approach", "grasp", "transfer", "place", "completion", "recovery", "unknown"}
REQUIRED = {"failure_stage", "evidence_refs", "hypothesis", "edit_route", "capability_route",
            "prediction", "trigger", "changes", "selftests", "read_set", "dependencies",
            "completion_check", "fallback", "rollback", "replaces"}
V4_REQUIRED = REQUIRED | {"layer", "preconditions", "progress_check"}
TRIGGER_FIELDS = {"holding", "gripper", "operations", "min_step", "max_step"}


def make_groups(discovery, *, cases_per_task=4):
    """Only observed identical mechanism/skill/condition tags permit cross-task sharing.

    Missing diagnostics use conservative task grouping, not an invented common cause.
    Each failed original has one principal group; route revisions share that budget.
    """
    buckets = defaultdict(list)
    for row in discovery:
        if row["success"]:
            continue
        diagnostic = row.get("failure_signature", {})
        if all(diagnostic.get(k) for k in ("mechanism", "stage", "skill", "observable_condition")) and diagnostic.get("evidence_refs"):
            key = [diagnostic[k] for k in ("mechanism", "stage", "skill", "observable_condition")]
        else:
            key = [*row["case"][:2], "unknown", row.get("exit_reason", "unknown")]
        buckets[digest(key)].append(row)
    result = []
    for group_id, failures in sorted(buckets.items()):
        scope = sorted({tuple(r["case"][:2]) for r in failures})
        cases = sorted(r["case"] for r in discovery if tuple(r["case"][:2]) in scope)
        if cases_per_task not in (4, 8) or len(cases) != cases_per_task * len(scope):
            raise ValueError("Frozen group must include all Discovery cases per task")
        result.append(dict(id=digest([group_id, sorted(r["event_id"] for r in failures)]), mechanism_key=group_id,
                           scope=[list(t) for t in scope], cases=cases,
                           original_failures=[r["case"] for r in failures],
                           evidence_refs=[r["event_id"] for r in failures],
                           signature=failures[0].get("failure_signature", {})))
    return result


def function_sources(code):
    return {node.name: ast.get_source_segment(code, node) for node in ast.parse(code or "").body
            if isinstance(node, ast.FunctionDef)}


def validate_patch(proposal, group, route, version, *, parent_skills="", parent_params=None, parent_patches=(), v4=False, perception=False):
    from evoreflex.harness.skill_sandbox import load_skills
    from evoreflex.evolve.skill_checks import check_skills
    if not isinstance(proposal, dict) or set(proposal) != (V4_REQUIRED if v4 else REQUIRED) or proposal["capability_route"] != route or route not in ROUTES:
        raise ValueError("Proposal schema/route mismatch")
    if proposal["failure_stage"] not in STAGES or proposal["edit_route"] not in {"parameters", "skills", "rules"}:
        raise ValueError("Invalid diagnosis or edit route")
    if not proposal["evidence_refs"] or not set(proposal["evidence_refs"]) <= set(group["evidence_refs"]):
        raise ValueError("Diagnosis references must resolve to frozen group evidence")
    for field in ("hypothesis", "prediction", "completion_check", "fallback", "rollback"):
        if not isinstance(proposal[field], str) or not proposal[field].strip():
            raise ValueError(f"Missing executable contract description: {field}")
    trigger = proposal["trigger"]
    if not isinstance(trigger, dict) or set(trigger) - TRIGGER_FIELDS:
        raise ValueError("Triggers may only inspect public observations/actions; no init IDs or hidden success")
    inherited = {p["id"]: p for p in parent_patches}
    replacements = proposal["replaces"]
    if not isinstance(replacements, list) or len(replacements) != len(set(replacements)) or not set(replacements) <= set(inherited):
        raise ValueError("Replacements must name inherited patches")
    for key in replacements:
        if inherited[key]["scope"] != group["scope"] or inherited[key]["trigger"] != trigger:
            raise ValueError("A replacement must preserve the complete inherited scope and condition")
    if "holding" in trigger and type(trigger["holding"]) is not bool:
        raise ValueError("holding trigger must be boolean")
    if "gripper" in trigger and trigger["gripper"] not in {"open", "close"}:
        raise ValueError("Unknown observable gripper state")
    if "operations" in trigger and (not trigger["operations"] or any(not isinstance(x, str) for x in trigger["operations"])):
        raise ValueError("operations trigger requires operation names")
    for key in ("min_step", "max_step"):
        if key in trigger and (type(trigger[key]) is not int or trigger[key] < 0):
            raise ValueError("Invalid observable step condition")
    changes = proposal["changes"]
    allowed = {"parameters", "skills_code", "guidance"}
    if v4:
        allowed.add("control")
        layers = ("control", "skill", "task") + (("perception",) if perception else ())
        if not isinstance(changes, dict) or proposal["layer"] not in layers:
            raise ValueError("V4 requires a registered layer")
        if not all(isinstance(proposal[x], str) and proposal[x].strip() for x in ("progress_check", "preconditions")):
            raise ValueError("Missing observable V4 progress contract")
        if not isinstance(trigger.get("operations", []), list) or trigger.get("min_step", 0) > trigger.get("max_step", 10**9):
            raise ValueError("Invalid trigger operation or time range")
        if proposal["layer"] == "perception":
            from ..v42.perception import validate_rule
            validate_rule(changes, trigger, route)
            allowed.add("perception")
        if "control" in changes:
            ctrl = changes["control"]
            if not isinstance(ctrl, dict) or not ctrl or set(ctrl) - {"observe_after", "policy_chunk_limit"}:
                raise ValueError("Unapproved control action")
            if "observe_after" in ctrl and (not isinstance(ctrl["observe_after"], list) or not ctrl["observe_after"]
                    or not set(ctrl["observe_after"]) <= {"grasp", "move_to_pixel", "place", "push", "move_rel", "gripper"}):
                raise ValueError("Unapproved control action")
            if "policy_chunk_limit" in ctrl and (route != "code_policy" or type(ctrl["policy_chunk_limit"]) is not int
                                                or not 5 <= ctrl["policy_chunk_limit"] <= 20):
                raise ValueError("Only mixed control may shorten policy calls to 5..20 steps")
        if proposal["layer"] == "control":
            if len(group["scope"]) < 2 or not changes.get("control") or changes.get("skills_code") or changes.get("parameters"):
                raise ValueError("A control patch needs at least two tasks and only approved control rules")
        elif "control" in changes:
            raise ValueError("Control changes require the control layer")
        if proposal["layer"] == "skill" and not (changes.get("skills_code") or changes.get("parameters")):
            raise ValueError("An operation skill must change executable behavior")
    if not isinstance(changes, dict) or set(changes) - allowed:
        raise ValueError("Patches cannot change simulator, grader, policy weights or global executor")
    if not any(changes.values()):
        raise ValueError("Empty patch")
    params = changes.get("parameters", {})
    from evoreflex.harness.code_agent import SKILL_DEFAULTS
    import math
    limits = {"approach_height": (.005, .5), "grasp_depth": (0, .15), "grasp_lift": (0, .5),
              "place_dz": (0, .5), "close_steps": (1, 30), "open_steps": (1, 30),
              "move_gain": (.05, 5), "vla_default_steps": (1, 200)}
    for key, value in params.items():
        if key not in SKILL_DEFAULTS or type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Unrecognized/nonfinite skill parameter")
        if key in limits and not limits[key][0] <= value <= limits[key][1]:
            raise ValueError("Skill parameter outside bounded executor contract")
    code = changes.get("skills_code", "")
    skills = load_skills(code)
    if route == "code" and any(isinstance(node, ast.Attribute) and node.attr == "vla" for node in ast.walk(ast.parse(code))):
        raise ValueError("Code route cannot call policy, including through custom skills")
    reserved = {"grasp", "place", "push", "move_to_pixel", "move_rel", "rotate", "gripper", "vla_act"}
    if set(skills) & reserved:
        raise ValueError("Custom skills may not shadow fixed executor operations")
    functions = function_sources(parent_skills)
    functions.update(function_sources(code))
    combined = "\n\n".join(functions.values())
    checks = check_skills(combined, parent_skills, proposal["selftests"],
                          {**SKILL_DEFAULTS, **(parent_params or {}), **params})
    if not checks["ok"]:
        raise ValueError(f"Skill selftest failed: {checks}")
    guidance = changes.get("guidance", "")
    if not isinstance(guidance, str) or len(guidance.encode()) > 6000:
        raise ValueError("Patch guidance exceeds the finite injection budget")
    if any(name not in guidance for name in skills):
        raise ValueError("Each added/changed skill needs public call documentation")
    if not isinstance(proposal["dependencies"], dict) or not isinstance(proposal["read_set"], list):
        raise ValueError("Dependencies/read set must be explicit")
    for name, expected in proposal["dependencies"].items():
        if name not in function_sources(parent_skills) or digest(function_sources(parent_skills)[name]) != expected:
            raise ValueError("Declared actual skill dependency does not match parent")
    patch = dict(proposal, id=f"{group['id'][:12]}_{route}_{version}", version=version,
                 group_id=group["id"], scope=group["scope"], cases=group["cases"],
                 write_set=["parameter:" + x for x in sorted(params)] + ["skill:" + x for x in sorted(skills)],
                 selftest_receipt=checks)
    if perception and changes.get("perception"):
        patch["write_set"].append("perception:" + changes["perception"]["tool"])
    if v4 and changes.get("control"):
        patch["write_set"].extend("control:" + op for op in changes["control"].get("observe_after", []))
        if "policy_chunk_limit" in changes["control"]:
            patch["write_set"].append("control:policy_chunk_limit")
    patch["hash"] = digest(patch)
    return patch


def contribution(patch, group, parent, candidate):
    old, new = paired(parent, candidate, group["cases"])
    wins = sorted(k for k in old if not old[k]["success"] and new[k]["success"])
    losses = sorted(k for k in old if old[k]["success"] and not new[k]["success"])
    targets = set(map(tuple, group["original_failures"]))
    raw_repaired = sorted(targets.intersection(wins))
    triggered = {k for k in old if patch["id"] in new[k].get("triggered_patches", [])}
    changed = {k for k in triggered if behavior_changed(patch["id"], old[k], new[k])}
    guided = {k for k in old if patch["id"] in new[k].get("guidance_patches", [])}
    credits = {k: credit_indices(patch["id"], old[k], new[k]) for k in changed.intersection(wins)}
    supported = sorted(k for k, refs in credits.items() if refs)
    potential = sorted((guided | triggered).intersection(wins) - set(supported))
    incidental = sorted(set(wins) - triggered - guided)
    repaired = sorted(targets.intersection(supported))
    valid = not any(blocked(r) for r in candidate)
    progress = [r["event_id"] for r in candidate if r.get("observable_progress_refs")]
    local = {}
    if "layer" in patch:
        for k in sorted(changed.intersection(targets) - set(repaired)):
            base = old[k].get("actions", [])
            refs = [a["index"] for j, a in enumerate(new[k].get("actions", []))
                    if patch["id"] in a["patches"] and a.get("progress_eligible")
                    and (j >= len(base) or a["hash"] != base[j]["hash"])]
            if refs:
                local[k] = refs
        progress = [new[k]["event_id"] for k in local]
    gain = len(wins) - len(losses)
    # Never let an unrelated rerun win decide a promotion. Keep the raw paired delta for audit.
    evidence_gain = len(supported) - len(losses)
    tag = ("technical_blocked" if not valid else
           "development_supported" if evidence_gain > 0 or (evidence_gain == 0 and repaired) else
           "diagnosis_pending" if repaired or potential or progress else "archived")
    if patch.get("layer") == "control":
        nontrigger = any(patch["id"] in row.get("not_applicable", []) for row in candidate)
        if len({k[:2] for k in set(supported) | set(local)}) < 2 or not nontrigger:
            tag = "scope_unverified" if valid else "technical_blocked"
    partial_links = [dict(case=list(k), original_id=group["evidence_refs"][group["original_failures"].index(list(k))],
                          control_id=old[k]["event_id"], event_id=new[k]["event_id"], kind="progress",
                          patch_hash=patch["hash"], patch_id=patch["id"], tool_indices=refs,
                          instruction=new[k]["instruction"], policy=new[k]["condition"]["policy"])
                     for k, refs in local.items() if valid and new[k]["success"]]
    return dict(patch_id=patch["id"], patch_hash=patch["hash"], base_condition=parent[0]["condition"],
                candidate_condition=candidate[0]["condition"], n=len(old), wins=wins, losses=losses,
                observed_repaired=raw_repaired, supported_wins=supported, potential_wins=potential,
                recovery_wins=[k for k in wins if new[k].get("finish_source") == "automatic_recovery"],
                policy_wins=[k for k in wins if new[k].get("finish_source") == "policy"],
                changed_without_credit=sorted(set(credits) - set(supported)),
                untriggered_wins=incidental, active_losses=sorted((guided | triggered).intersection(losses)),
                evidence_gain=evidence_gain, repaired=repaired, gain=gain, tag=tag,
                state="evaluated" if tag != "archived" else "archived",
                trigger_refs=[new[k]["event_id"] for k in sorted(triggered)],
                guidance_refs=[new[k]["event_id"] for k in sorted(guided)],
                behavior_change_refs=[new[k]["event_id"] for k in sorted(changed)],
                repair_links=[dict(case=list(k), original_id=group["evidence_refs"][group["original_failures"].index(list(k))],
                                   control_id=old[k]["event_id"], event_id=new[k]["event_id"],
                                   patch_hash=patch["hash"], patch_id=patch["id"], tool_indices=credits[k],
                                   instruction=new[k].get("instruction"), policy=new[k]["condition"]["policy"])
                              for k in repaired if valid and old[k].get("instruction") == new[k].get("instruction")],
                parent_refs=[r["event_id"] for r in parent], candidate_refs=[r["event_id"] for r in candidate],
                observable_progress_refs=progress, causal_claim=False,
                **({"progress_links": partial_links, "layer": patch["layer"],
                    "starts": {mode: dict(n=sum(r["condition"]["start_mode"] == mode for r in candidate),
                             wins=sum(new[k]["condition"]["start_mode"] == mode for k in wins),
                             losses=sum(new[k]["condition"]["start_mode"] == mode for k in losses))
                        for mode in sorted({r["condition"]["start_mode"] for r in candidate})}}
                    if "layer" in patch else {}),
                costs={key: sum(r.get("costs", {}).get(key, 0) for r in candidate)
                       for key in ("api_calls", "input_tokens", "output_tokens", "seconds")},
                missing_cases=[], invalid_cases=[], uncertainty="observed paired outcomes; stochastic and selection effects remain")


def overlap(a, b):
    if not set(map(tuple, a["scope"])) & set(map(tuple, b["scope"])):
        return False
    for field in ("holding", "gripper"):
        if field in a["trigger"] and field in b["trigger"] and a["trigger"][field] != b["trigger"][field]:
            return False
    if "operations" in a["trigger"] and "operations" in b["trigger"]:
        if not set(a["trigger"]["operations"]) & set(b["trigger"]["operations"]):
            return False
    return True


def interaction_risks(patches, records=()):
    """Enumerate metadata conflicts, not an all-pairs simulation schedule."""
    losses = {tuple(sorted(r["patches"])) for r in records if r.get("lost_repairs")}
    risks = []
    for i, a in enumerate(patches):
        for b in patches[i + 1:]:
            if not overlap(a, b):
                continue
            pair = tuple(sorted((a["id"], b["id"])))
            writes = set(a["write_set"]) & set(b["write_set"])
            handoff = (set(a["read_set"]) & set(b["write_set"]) or set(b["read_set"]) & set(a["write_set"]) or
                       a["capability_route"] != b["capability_route"] or
                       (a["changes"].get("guidance") and b["changes"].get("guidance") and a["failure_stage"] == b["failure_stage"]))
            rank = 0 if pair in losses else 1 if writes else 2 if handoff else None
            if rank is not None:
                risks.append(dict(patches=list(pair), rank=rank, technical_conflict=bool(writes),
                                  reason="observed_loss" if rank == 0 else "shared_write" if rank == 1 else "handoff"))
    return sorted(risks, key=lambda r: (r["rank"], r["patches"]))


def interaction_record(a, b, baseline, alone_a, alone_b, joint, keys):
    if len({rows[0]["condition"]["route"] for rows in (baseline, alone_a, alone_b, joint)}) != 1:
        raise ValueError("Interaction arms need the same execution route; recheck changed Code/Policy handoffs")
    old, arows = paired(baseline, alone_a, keys)
    _, brows = paired(baseline, alone_b, keys)
    _, combined = paired(baseline, joint, keys)
    standalone = sum(r["success"] for r in brows.values()) - sum(r["success"] for r in old.values())
    marginal = sum(r["success"] for r in combined.values()) - sum(r["success"] for r in arows.values())
    repaired = {k for k in old if not old[k]["success"] and (arows[k]["success"] or brows[k]["success"])}
    supported = {k for k in repaired if any(
        rows[k]["success"] and credit_indices(p["id"], old[k], rows[k])
        for p, rows in ((a, arows), (b, brows)))}
    preserved = [k for k in supported if combined[k]["success"] and any(
        rows[k]["success"] and credit_indices(p["id"], old[k], rows[k])
        and credit_indices(p["id"], old[k], combined[k])
        for p, rows in ((a, arows), (b, brows)))]
    lost = sorted(k for k in repaired if not combined[k]["success"])
    prior = {k for k in old if old[k]["success"]}
    coactive = [k for k in old if {a["id"], b["id"]} <= set(combined[k].get("triggered_patches", []))]
    label = "interference_signal" if lost or marginal < standalone else "complementarity" if marginal > standalone else "no_observed_link"
    return dict(patches=[a["id"], b["id"]], order=[a["id"], b["id"]], cases=[list(k) for k in sorted(old)],
                condition=joint[0]["condition"], n=len(old), standalone_gain=standalone, marginal_gain=marginal,
                retained_repairs=sorted(repaired - set(lost)), lost_repairs=lost,
                individual_repairs=len(repaired), coactive_cases=sorted(coactive),
                supported_repairs=sorted(supported), retained_supported_repairs=sorted(preserved),
                supported_retention_rate=len(preserved) / len(supported) if supported else None,
                technical_issues=[combined[k]["event_id"] for k in sorted(old) if blocked(combined[k])],
                retention_rate=(len(repaired) - len(lost)) / len(repaired) if repaired else None,
                regression_rate=sum(not combined[k]["success"] for k in prior) / len(prior) if prior else None,
                combination_only_wins=sorted(k for k in old if not old[k]["success"] and k not in repaired and combined[k]["success"]),
                lost_parent_successes=sorted(k for k in old if old[k]["success"] and not combined[k]["success"]),
                new_successes=sorted(k for k in old if not arows[k]["success"] and combined[k]["success"]),
                event_refs=[r["event_id"] for rows in (baseline, alone_a, alone_b, joint) for r in rows],
                relationship=label, causal_claim=False, higher_order_interactions="unknown")
