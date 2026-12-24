"""Budget-aware V4.2 controller. No access to report records or simulator labels."""
from collections import defaultdict
from math import ceil, sqrt
from ..v3.contracts import digest, read

# Frozen profile format stays compatible with the migrated R1 audit.
# The controller version is recorded separately by Protocol.features().
VERSION = "execution_v1"
# P75 of agent calls on successful R1 discovery trajectories. Prior, not a deadline.
PRIOR = dict(grasp=61, place=60, move_to_pixel=30, push=49, move_rel=10,
             gripper=10, vla_act=85)
MODES = ("s1_first", "hybrid")


def key(case):
    return f"{case[0]}/{case[1]}"


def family(instruction):
    s = instruction.lower()
    if "drawer" in s or "microwave" in s:
        return "articulated"
    if "turn " in s or "push " in s:
        return "contact"
    if "both " in s or s.count("put ") > 1:
        return "multi_object"
    return "pick_place"


def q75(samples, default):
    return sorted(samples)[ceil(len(samples)*.75)-1] if samples else default


def profile(events, number, policy):
    """Older policies are priors only. Pure S1 is observed only on zero-call success."""
    data = defaultdict(list)
    group = defaultdict(list)
    costs = defaultdict(list)
    ids, seen = [], set()
    for e in sorted(events, key=lambda e: (e["round"], e["row"]["event_id"])):
        r = e["row"]
        if e["split"] != "discovery":
            continue
        c, k = r["condition"], r["case"]
        if (e["round"] > number or r["source_split"] != "discovery" or
                k[2] not in range(10) or c["start_mode"] not in MODES):
            raise ValueError("Non-development or future evidence in routing profile")
        ident = (e["round"], tuple(k))
        if ident in seen:
            raise ValueError("Duplicate discovery")
        seen.add(ident)
        if not r["valid"] or r["safety_events"] or r["skill_errors"]:
            continue
        ids.append(r["event_id"])
        # Report routing has no extra allowance. Score that horizon only.
        native = r.get("s1_first_result")
        success = int(native["native_success"] if native else r["success"])
        calls = r["costs"]["api_calls"]
        weight = (.7 ** (number-e["round"])) * (1 if c["policy"] == policy else .5)
        item = (c["start_mode"], success, calls, native["prefix_steps"] if native else r["env_steps"],
                native["native_budget"] if native else r["behavior"]["action_budget"], weight, family(r["instruction"]))
        data[key(k)].append(item)
        group[item[-1]].append(item)
        if success:
            agents = set(r.get("agent_indices", [t["index"] for t in r.get("trace_excerpt", []) if t.get("phase")=="agent"]))
            for t in r.get("actions", []):
                if t.get("index") in agents and t.get("end",0) > t.get("start",0):
                    costs[t["op"]].append(t["end"]-t["start"])
    tasks = {}
    for task, rows in sorted(data.items()):
        scores = {}
        for mode in MODES:
            peer = [x for x in group[rows[-1][-1]] if x[0]==mode]
            local = [x for x in rows if x[0]==mode]
            mass = sum(x[5] for x in local)
            prior = (1 + sum(x[1]*x[5] for x in peer))/(2 + sum(x[5] for x in peer))
            p = (2*prior + sum(x[1]*x[5] for x in local))/(2+mass)
            uncertainty = sqrt(p*(1-p)/(3+mass))
            cost = sum(x[2]*x[5] for x in local)/(mass or 1)
            effort = sum(x[3]/x[4]*x[5] for x in local)/(mass or 1)
            scores[mode] = dict(n=len(local), success=sum(x[1] for x in local),
                success_mean=p, uncertainty=uncertainty, calls=cost, time_fraction=effort,
                utility=p-.06*min(1,cost/10)-.04*effort-.25*uncertainty)
        own = [x[3] for x in rows if x[0]=="s1_first" and x[1] and not x[2]]
        a, b = [scores[m] for m in MODES]
        # Never grant initial control on a single lucky outcome, or infer standalone
        # capability from a success after S2 intervened.
        start = "hybrid"
        if min(a["n"],b["n"]) >= 2:
            if len(own) >= 2 and a["utility"] > b["utility"]+.04:
                start = "s1_first"
            elif b["utility"] > a["utility"]+.08:
                start = "s2_first"
        tasks[task] = dict(scores=scores, start=start, autonomous=len(own),
                           standalone_steps=q75(own,None), family=rows[-1][-1])
    estimates = {op:q75(costs[op],prior) if len(costs[op])>=8 else prior for op,prior in PRIOR.items()}
    result = dict(version=VERSION, policy=policy, round=number, count=len(ids),
                  sources=digest(ids), tasks=tasks, costs=estimates)
    return dict(result, profile_id=digest(result))


def checked_profile(folder, name, number, policy=None):
    obj = read(folder / name)
    if (obj["version"] != VERSION or obj["round"] != number or
            obj["profile_id"] != digest({k:v for k,v in obj.items() if k!="profile_id"})):
        raise ValueError("Invalid frozen execution profile")
    if policy is not None and obj["policy"] != policy:
        raise ValueError("Wrong policy for frozen execution profile")
    return obj


def refresh(folder, number, policy, harness, plan, history, discovery):
    """Publish only after the assigned Discovery batch has completed. No early learning seal."""
    from ..v3.contracts import freeze
    expected = {tuple(x["key"]): x["start_mode"] for x in plan["cases"]}
    actual = {tuple(r["case"]): r["condition"]["start_mode"] for r in discovery}
    if (plan["round"] != number or not expected or len(discovery) != len(expected)
            or len(plan["cases"]) != len(expected) or actual != expected
            or len({r["event_id"] for r in discovery}) != len(expected)
            or any(e["round"] >= number or e["split"] != "discovery" for e in history)
            or any(r["source_split"] != "discovery" or not r["valid"]
                   or r["condition"]["policy"] != policy or r["condition"]["harness"] != harness
                   for r in discovery)):
        raise ValueError("Incomplete or mismatched Discovery batch")
    prior = checked_profile(folder, "route_prior.json", number, policy)
    if any(r.get("route_id", prior["profile_id"]) != prior["profile_id"] for r in discovery):
        raise ValueError("Discovery was executed under a different routing profile")
    events = list(history) + [dict(round=number, split="discovery", row=r) for r in discovery]
    current = profile(events, number, policy)
    current.pop("profile_id")
    # Reused Discovery controls saw the original budget hints. Keep those hints on both
    # arms. If a task's parent already evaluated an automatic return, use the same
    # eligibility on its matching screening cases. Fresh retest pairs use the full update.
    locks = sorted({key(r["case"]) for r in discovery if r.get("handoff_reviewed", True)})
    current.update(discovery_count=len(discovery), plan_hash=plan["plan_hash"],
                   paired=dict(prior_id=prior["profile_id"], costs=prior["costs"],
                               return_allowed={k: supports_return(prior["tasks"].get(k, {})) for k in locks}))
    current["profile_id"] = digest(current)
    freeze(folder / "route_development.json", current)
    return current


def supports_return(task):
    return bool(task.get("autonomous") and task.get("start") != "s2_first")


def scoped_summary(obj, scope):
    return dict(profile_id=obj["profile_id"], costs=obj["costs"],
                tasks={key(k):obj["tasks"].get(key(k), {}) for k in scope})


def load_route(root, request):
    split, number = request["split"], request["round"]
    folder = root / ("round_%s" % number)
    name = {"discovery":"route_prior.json", "report":"route_next.json"}.get(split, "route_development.json")
    # Bridge uses new weights before promotion. Its only available evidence is the
    # completed Discovery of its parent. No bridge or report outcome enters the update.
    policy = None if split == "bridge" else request["condition"]["policy"]
    decision = request.get("memory")
    if decision and number == 3:
        from ..adaptation.revision import VERSION as revised_version
        if split != "report" or decision.get("version") != revised_version:
            raise ValueError("Unexpected R3 memory revision")
        name = "route_next_revised.json"
    obj = checked_profile(folder, name, number, policy)
    task_id = key(request["case"])
    if decision and (split != "report" or decision["profile_id"] != obj["profile_id"]
                     or decision["memory_id"] != obj["memory_id"]
                     or decision["harness"] != obj["harness"]
                     or decision["proposed"] != obj["tasks"][task_id]["start"]
                     or decision["strategy"] == "s1_only"):
        raise ValueError("M route differs from the authorized system worker")
    if split == "report" and obj.get("memory_version") and not decision:
        raise ValueError("A system report bound to M requires explicit dispatch")
    value = obj["tasks"].get(task_id, {})
    paired = (split in {"development", "interaction", "control"} and
              request["condition"].get("route") == "code_policy" and not request.get("skill_probe"))
    limits = obj["paired"] if paired else {}
    allowed = limits.get("return_allowed", {}).get(task_id, supports_return(value))
    return dict(version=VERSION, profile_id=obj["profile_id"], costs=limits.get("costs", obj["costs"]),
                adaptive=split=="report", task=value, return_allowed=allowed,
                paired_prior=limits.get("prior_id"))


def plan(config, instruction, remaining, holding=False):
    costs = config.get("costs", PRIOR)
    target = family(instruction)
    ops = (["push"] if target=="contact" else
           ["place"] if holding else ["grasp","place"])
    need = sum(costs[x] for x in ops)
    return dict(remaining=remaining, estimate=need, margin=remaining-need,
                reserve=min(need, costs[ops[0]]), ops=ops)


def hint(config, instruction, remaining, holding=False):
    budget = plan(config,instruction,remaining,holding)
    text = ("Local step estimate for %s: %s. Remaining %s, margin %s. "
            "Preserve the original instruction for continued policy execution. "
            "Use short subgoals only for a specific local correction." %
            (" + ".join(budget["ops"]),budget["estimate"],remaining,budget["margin"]))
    if budget["margin"]<=10:
        text += " Budget tight. Avoid repeated speculative moves. Replan now or hand back after verified progress."
    return text


def early_review(config, instruction, remaining, elapsed, holding, weak):
    # No timer-only interruption of healthy control. Review a weak signal early
    # enough for one useful operation. A budget notification is not a deviation.
    if not weak or elapsed<20:
        return False
    reserve=plan(config,instruction,remaining,holding)["reserve"]
    return remaining<=reserve+10 and remaining>=min(10,reserve)


def wants_full_task(config, task, call):
    """Only a delegation of the original goal can become a monitored run."""
    if not config or config.get("probe") or call.get("op") != "vla_act" or call.get("steps", 10) < 10:
        return False
    if config["adaptive"] and not supports_return(config["task"]):
        return False
    prompt = (call.get("prompt") or task.instruction).lower().strip(" .")
    return prompt == task.instruction.lower().strip(" .")


def should_continue(config, task, call, event, first, protected):
    if protected or not first or not wants_full_task(config, task, call):
        return False
    progress = event.get("progress", {})
    return bool(event.get("status") == "ok" and event.get("effect") == "policy_executed"
                and not event.get("invalid_motion") and not event.get("observation_rejected")
                and progress.get("changed") and progress.get("visual_change")
                and event.get("policy_steps", 0) > 0)


def handoff_reason(config, previous, correction, decision, t, remaining):
    """After an immediate visual check, return the original goal only at a safe boundary.

    Never discard a queued subgoal, infer target identity from contact, or use
    the simulator's private state. The caller checks live controller permissions.
    """
    if (not config or config.get("probe") or remaining < 10 or not previous
            or decision.get("next") != "reobserve" or decision.get("calls") != []
            or previous.get("phase") != "agent" or previous.get("policy_steps")
            or previous.get("t_end") != t or previous.get("t_start", t) >= t
            or previous.get("status") != "ok" or previous.get("invalid_motion")
            or previous.get("control_barrier") or previous.get("observation_rejected")
            or previous.get("effect") not in {"executed", "contact_candidate", "unverified"}
            or (previous.get("effect") == "unverified" and
                previous.get("verification_state") != "verified_progress")):
        return None
    verdict = previous.get("visual_verification") or {}
    motion = previous.get("progress", {})
    if (verdict != decision.get("verification") or verdict.get("outcome") != "progress"
            or not str(verdict.get("evidence", "")).strip()
            or not motion.get("changed") or not motion.get("visual_change")
            or not (motion.get("displacement", 0) >= .003)):
        return None
    before = previous.get("holding_before", {})
    after = previous.get("holding_after", {})
    if after.get("command") == "close" and after.get("candidate_holding") is True:
        # A width reading is insufficient. Require a checked lift or continuous
        # transport with corroborated progress on both sides of the last action.
        if verdict.get("following") is False:
            return None
        if motion.get("dz", 0) >= .025 or before.get("candidate_holding") is True:
            return "verified_carry"
        return None
    if (after.get("command") != "open" or after.get("candidate_holding") is not False
            or before.get("candidate_holding") is not False
            or previous.get("call", {}).get("op") in {"place", "grasp", "gripper", "vla_act"}):
        return None
    if (correction and correction.get("source") == "policy" and correction.get("kind") == "deviation"
            and correction.get("t_verified") == t and correction.get("t_fix_start") is not None
            and correction["t_fix_start"] <= previous["t_start"]
            and config.get("return_allowed", supports_return(config["task"]))):
        return "verified_reposition"
    return None
