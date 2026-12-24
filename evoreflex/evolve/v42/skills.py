"""Scoped skill templates. Activated only via the existing reviewed patch registry."""
from collections import Counter
from ..v3.contracts import digest
from ..v3.observations import blocked

# Coordinates always come from the current observation. All routines return to
# the controller for observation; no routine certifies its own success.
TEMPLATES = {
"precision_grasp": """def skill_precision_grasp(s, c):
    if s.holding() or s.steps_left < 45:
        return "reobserve: holding or short budget"
    p = s.point(c["camera"], c["u"], c["v"])
    if c["camera"] == "agentview":
        s.move_to(p + [0,0,.10], max_steps=35)
        return "reobserve wrist and localize again"
    if c["camera"] != "wrist" or s.steps_left < 75:
        return "reobserve: fresh wrist coordinates required"
    if s.move_to(p - [0,0,.02], max_steps=35) > .012:
        return "reobserve: approach residual"
    s.gripper("close", steps=10)
    if s.holding():
        s.move_rel(dz=.12, max_steps=30)
    return "reobserve: verify target lift"
""",
"verify_and_regrasp": """def skill_verify_and_regrasp(s, c):
    if s.holding() or s.steps_left < 35 or not c["empty_verified"]:
        return "reobserve: avoid releasing an uncertain grasp"
    s.gripper("open", steps=10)
    s.move_rel(dz=.06, max_steps=25)
    return "reobserve: use fresh wrist grasp coordinates"
""",
"safe_handoff": """def skill_safe_handoff(s, c):
    if s.holding() or s.steps_left < 35 or not c["path_clear"]:
        return "reobserve: inspect contact before handoff"
    s.move_rel(dz=.04, max_steps=20)
    return "reobserve: verify clearance before handoff"
""",
"drawer_manipulation": """def skill_drawer_manipulation(s, c):
    if not s.holding() or not c["handle_verified"] or s.steps_left < 35:
        return "reobserve: inspect handle contact"
    s.move_rel(dx=max(-.06,min(.06,float(c["dx"]))),dy=max(-.06,min(.06,float(c["dy"]))),max_steps=25)
    return "reobserve: verify drawer displacement and clearance"
""",
"verified_place": """def skill_verified_place(s, c):
    if not s.holding() or s.steps_left < 55:
        return "reobserve: inspect payload and budget"
    p = s.point(c["camera"],c["u"],c["v"])
    s.move_to(p + [0,0,.09], max_steps=40)
    return "reobserve: verify alignment before standard place and inspect release"
"""
}


def design(group, rows):
    """A mechanism may be shared; missing signatures never create shared scope."""
    sig=group.get("signature",{})
    mechanism=sig.get("mechanism","unknown")
    skill=sig.get("skill","")
    text=" ".join(r["instruction"].lower() for r in rows if r["case"] in group["original_failures"])
    if "drawer" in text:
        name="drawer_manipulation"
    elif "empty" in mechanism:
        name="verify_and_regrasp"
    elif skill=="place" or sig.get("stage")=="place":
        name="verified_place"
    elif skill=="vla_act" or "contact_lost" in mechanism:
        name="safe_handoff"
    else:
        name="precision_grasp"
    return dict(name=name,mechanism=mechanism,stage=sig.get("stage","unknown"),
                shared=len(group["scope"])>1,template=TEMPLATES[name],
                boundaries=["approach","contact","lift","retention","release","task_done"])


def probe_spec(patch):
    if patch.get("layer")!="skill":
        return None
    from evoreflex.harness.skill_sandbox import load_skills
    code=patch["changes"].get("skills_code","")
    names=sorted(load_skills(code))
    if not names:
        return None
    return dict(pid=patch["id"],names=names,implementation=digest(code),
                nominal={t["skill"]:sorted(t["call"]) for t in patch["selftests"]
                         if t.get("scenario")=="nominal" and t.get("skill") in names})


def prompt(probe, patches, session):
    from evoreflex.harness.patch_registry import applicable
    patch=next(p for p in patches if p["id"]==probe["pid"])
    if probe!=probe_spec(patch):
        raise ValueError("Changed skill probe")
    if not applicable(patch,session):
        return ""
    return (" Controlled skill check: explicitly call one listed skill ONCE when its "
            "public preconditions and normal task goal permit. Use current views to ground "
            "all arguments, then reobserve. If inapplicable do not invoke it. Names and fields: "
            + str(probe["nominal"]))


def substitute(probe, patches, session, call):
    """Automatic probes only for exact, known-compatible template interfaces."""
    from evoreflex.harness.patch_registry import applicable
    if not probe or call.get("op") not in {"grasp","place"}:
        return call
    name="precision_grasp" if call["op"]=="grasp" else "verified_place"
    patch=next(p for p in patches if p["id"]==probe["pid"])
    if (name not in probe["names"] or patch["changes"]["skills_code"].strip()!=TEMPLATES[name].strip()
            or probe!=probe_spec(patch) or session.task.max_steps-session.t<75
            or call.get("camera") not in {"agentview","wrist"}
            or any(type(call.get(k))!=int or not 0<=call[k]<512 for k in ("u","v"))
            or bool(session.holding_status()["candidate_holding"])!=(name=="verified_place")):
        return call
    candidate=dict(op=name,**{k:call[k] for k in ("camera","u","v")})
    return candidate if applicable(patch,session,candidate) else call


def stages(trace,pid):
    """Contact/motion are weak diagnostics. Only host witnesses count as verified."""
    tools=[(i,t) for i,t in enumerate(trace) if t["kind"]=="tool"]
    witnesses={t["evidence"]["tool_index"] for t in trace if t["kind"]=="correction_segment"
               and t.get("evidence",{}).get("verified")}
    tally=Counter()
    for j,(i,t) in enumerate(tools):
        if pid and pid not in t.get("applied_overrides",{}):
            continue
        if t.get("status")!="ok" or t["t_end"]<=t["t_start"]:
            continue
        tally["calls"]+=1
        change=t.get("progress",{})
        before=t.get("holding_before",{}).get("candidate_holding",False)
        after=t.get("holding_after",{}).get("candidate_holding",False)
        tally["moved"]+=int(bool(change.get("changed")))
        tally["contact_candidate"]+=int(after and not before)
        tally["lift_signal"]+=int(after and change.get("dz",0)>.025)
        tally["release_signal"]+=int(before and t.get("holding_after",{}).get("command")=="open")
        if j+1<len(tools):
            tally["retention_signal"]+=int(after and tools[j+1][1].get("holding_after",{}).get("candidate_holding",False))
        tally["verified"]+=int(i in witnesses)
    return dict(tally)


def diagnostics(patch,base,rows,observations,probe=None):
    pid=patch["id"]
    active=[o for _,o in observations if o["applied"]]
    wins=sum(o["win"] for o in active)
    losses=sum(o["loss"] for _,o in observations)
    verified=[k for k,o in observations if o["applied"] and o["progress"]]
    task_count=len({tuple(k[:2]) for k in verified})
    cost=sum(r["costs"].get("api_calls",0) for r in rows)-sum(r["costs"].get("api_calls",0) for r in base)
    stage=Counter()
    for row in rows:
        stage.update(row.get("skill_evidence",{}).get(pid,{}))
    if not active:
        status="routing_gap" if probe and probe["verified"] else "no_exposure"
    elif not verified:
        status="implementation_gap"
    elif not wins:
        status="downstream_gap"
    else:
        status="cross_task_progress" if task_count>=2 else "local_progress"
    def aggregate(group):
        return dict(sum((Counter(r.get("execution_stages",{})) for r in group),Counter()))
    return dict(status=status,normal_stages=dict(stage),applied=len(active),
                full_parent=aggregate(base),full_candidate=aggregate(rows),
                progress=len(verified),tasks=task_count,losses=losses,active_wins=wins,api_delta=cost,
                diagnostic_only=True, score=(wins+.5*len(verified)+.25*max(0,task_count-1)
                    -losses-.02*max(0,cost))/max(1,len(rows)))


def probe_result(patch, parent, child):
    from ..v41.review import observation
    o=observation(patch["id"],parent,child,layer="skill")
    return dict(parent=parent["event_id"],candidate=child["event_id"],
                applied=o["applied"],verified=o["progress"],blocked=blocked(child),
                stages=child.get("skill_evidence",{}).get(patch["id"],{}),
                success=child["success"],parent_success=parent["success"],diagnostic_only=True,
                parent_stages=parent.get("execution_stages",{}),candidate_stages=child.get("execution_stages",{}))
