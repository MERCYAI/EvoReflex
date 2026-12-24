"""Evidence requirements for successful trajectories and capped, stratified replay."""
import math
from collections import Counter, defaultdict

RULE = "verified_prefix_v2"
ALLOCATION = "balanced_retention_v2"
SHARES = {"new":50, "history":30, "retention":20}
CAP = 4


def enabled(config):
    fields = (config or {}).get("protocol", {})
    return fields.get("schema") == "evoreflex_v4_2" and fields.get("r2_upgrade") is True


def validated_prefix(ep, raw_handoff, own):
    """Return the end of a supported prefix. Never rely on an S2 narrative."""
    if not ep.success or ep.skill_errors or ep.collision_or_safety_violation:
        return 0
    # A completed rescue does not validate the failed full-horizon prefix.
    if any(t.get("kind") == "execution_protocol" and t.get("recovery_started") for t in ep.agent_trace):
        return 0
    tools = [t for t in ep.agent_trace if t["kind"]=="tool"]
    deviations = [t["t_err"] for t in ep.agent_trace if t["kind"]=="deviation"]
    boundary = min([ep.num_steps if own else raw_handoff] + deviations)
    if own and (deviations or ep.vlm_calls or ep.interventions):
        return 0
    end = stable = confirmed = 0
    for t in tools:
        if t["t_end"] > boundary:
            break
        if (t["t_start"] != end or t["phase"]!="s1_first" or
                t["call"].get("op")!="vla_act" or t["call"].get("prompt")!=ep.task_instruction or
                t["t_end"]-end!=t.get("policy_steps") or t["status"]!="ok" or
                t.get("invalid_motion") or t.get("observation_rejected") or not t.get("action_hash") or
                t.get("effect") in ("error","no_motion","blocked","unverified")):
            break
        before,after=t.get("holding_before",{}),t.get("holding_after",{})
        progress=t.get("progress",{})
        holding=after.get("candidate_holding") and after.get("command")=="close"
        if not (progress.get("changed") or progress.get("visual_change")):
            break
        if not holding and (before.get("candidate_holding") or after.get("command")=="close"):
            if not own:
                break
        end=t["t_end"]
        stable = stable+1 if holding else 0
        # Two consecutive physical contact observations and motion in the
        # wrist/front stream. Motion by itself cannot validate an approach.
        if (stable>=2 and before.get("candidate_holding") and progress.get("visual_change")
                and progress.get("displacement",0)>=.003):
            confirmed=end
    if own:
        return end if (end==ep.num_steps and tools and tools[-1].get("effect")=="task_done"
                       and all(t["phase"]=="s1_first" for t in tools)) else 0
    return confirmed if confirmed>=15 else 0


def mark(selected, events):
    """Use completed Discovery history only. Keep prior successes on declining groups."""
    latest = max(e["round"] for e in events if e["split"]=="discovery")
    rates = defaultdict(lambda: defaultdict(list))
    for e in events:
        r=e["row"]
        if (e["split"]!="discovery" or r["case"][2] not in range(10) or
                not r.get("valid") or r.get("safety_events") or r.get("skill_errors")):
            continue
        group=tuple(r["case"][:2])
        rates[group][e["round"]].append(int(r["success"]))
    at_risk=set()
    for group, rounds in rates.items():
        if latest not in rounds or len(rounds)<2:
            continue
        before=rounds[max(n for n in rounds if n<latest)]
        now=rounds[latest]
        if min(len(before),len(now))>=2 and sum(now)/len(now)<sum(before)/len(before):
            at_risk.add(group)
    for row in selected:
        decline=tuple(row["case"][:2]) in at_risk
        autonomous=row["evidence"].get("independent", False)
        purpose = ("retention" if autonomous or (decline and row["round"]<latest)
                   else "history" if row["round"]<latest else "new")
        for seg in row["segments"]:
            seg["purpose"]=purpose
            if autonomous:
                seg["imitation_scale"]=.5
            # Never count the initial S1 prefix as a correction.
            seg["source"]=("discovery" if seg.get("valid_prefix") else row["split"])
        row["retention_risk"]=decline


def quotas(draws, sizes):
    from ..v4.schedule import allocate
    # Reconcile an equal target with capacity per source, never oversample a
    # scarce source or borrow another bucket's allocation.
    budget=min(draws-1,round(draws*.33))
    targets=allocate(budget,{s:1 for s in ("discovery","correction","development")})
    result={s:min(n,sizes[s]*CAP) for s,n in targets.items()}
    gap=budget-sum(result.values())
    result["replay"]=draws-budget+gap
    return result,budget,gap


def inner_counts(size, total):
    from ..v4.schedule import allocate
    counts={p:0 for p in SHARES}
    left=total
    while left:
        available={p:w for p,w in SHARES.items() if counts[p]<CAP*size.get(p,0)}
        if not available:
            raise ValueError("No capacity for retention draws")
        for p,n in allocate(left,available).items():
            add=min(n,CAP*size[p]-counts[p])
            counts[p]+=add
            left-=add
    return counts


def schedule(meta, purposes, draws, sizes, rng):
    from ..v4.schedule import balanced_indices
    target,budget,gap=quotas(draws,sizes)
    lookup = {}
    grouped=Counter()
    for i, (s,*rest) in meta.items():
        if s=="replay":
            lookup[i]=(s,*rest)
        else:
            purpose=purposes[i]
            if purpose not in SHARES:
                raise ValueError("Unclassified evolution window")
            name=s+"/"+purpose
            lookup[i]=(name,*rest)
            grouped[name]+=1
    plans={"replay":target["replay"]}
    details={}
    for s,q in target.items():
        if s=="replay":
            continue
        size={p:grouped[s+"/"+p] for p in SHARES}
        amounts=inner_counts(size,q)
        plans.update({s+"/"+p:n for p,n in amounts.items()})
        details[s]=dict(starts=size,draws=amounts)
    indices=balanced_indices(lookup,plans,rng)
    if len(indices)!=draws:
        raise ValueError("Incomplete draw schedule")
    return indices,target,gap,dict(sampling="uniform_without_replacement",sampling_scope="purpose_epoch",
        source_allocation=ALLOCATION,evolution_budget=budget,max_new_frame_draws=CAP,
        purpose=details,shares=SHARES)


def verify(plan,draws,recipe):
    sizes=plan["source_starts"]
    expected,budget,gap=quotas(draws,sizes)
    if (recipe.get("supervision")!=RULE or plan["draws"]!=expected or
            plan["sampling_scope"]!="purpose_epoch" or plan["sampling"]!=recipe["sampling"]
            or plan["shares"]!=SHARES or plan["evolution_budget"]!=budget
            or plan["replay_backfill"]!=gap or plan["max_new_frame_draws"]!=CAP or
            plan["details"]["replay"]["unique_used"]!=min(sizes["replay"],expected["replay"])):
        raise ValueError("Invalid retention schedule")
    high=0
    for s in expected.keys()-{"replay"}:
        detail=plan["purpose"][s]
        n=detail["starts"]
        if (set(n)!=set(SHARES) or any(type(x)!=int or x<0 for x in n.values())
                or sum(n.values())!=sizes[s] or inner_counts(n,expected[s])!=detail["draws"]):
            raise ValueError("Changed purpose quotas")
        used=0
        for p,k in n.items():
            if k:
                high=max(high,math.ceil(detail["draws"][p]/k))
                used+=min(k,detail["draws"][p])
        if used!=plan["details"][s]["unique_used"]:
            raise ValueError("Changed purpose coverage")
    if high!=plan["max_new_repeats"] or high>CAP:
        raise ValueError("Repeated evolution window exceeded limit")
