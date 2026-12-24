"""V4.1 success demonstrations and independent evidence for HGI and patch credit."""
from __future__ import annotations

import hashlib
from collections import Counter

from ..v3.contracts import validate_case
from ..v4.supervision import segments as verified_segments


RULE = "success_masked_v1"


def discovery_index(events):
    index = {}
    for event in events:
        if event["split"] != "discovery":
            continue
        row = event["row"]
        validate_case(row["case"], "discovery")
        key = (event["round"], tuple(row["case"]))
        if key in index:
            raise ValueError("Duplicate Discovery case in a round")
        index[key] = row
    return index


def original_failure(index, event):
    """A successful rerun can teach an action without proving a patch helped."""
    row = event["row"]
    base = index.get((event["round"], tuple(row["case"])))
    if not base or base["success"] or not base.get("valid", True):
        return None
    a, b = base["condition"], row["condition"]
    if (base["instruction"] != row["instruction"] or a["policy"] != b["policy"]
            or a["runtime"] != b["runtime"] or b["route"] not in {"code", "code_policy"}
            or (b["route"] == "code_policy" and a["start_mode"] != b["start_mode"])
            or (b["route"] == "code" and b["start_mode"] != "code")):
        raise ValueError("Development demonstration differs from the original task or policy")
    return base["event_id"]


def _ranges(mask):
    import numpy as np

    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


def _mask(ep, arrays, mode, *, own=False):
    """Return the trainable timeline in original action coordinates."""
    import numpy as np

    n = ep.num_steps
    scripted = np.asarray(arrays["scripted"])
    code = np.asarray(arrays["code"])
    reflex = np.asarray(arrays["reflex_t"])
    if (scripted.shape != (n,) or code.shape != (n,) or reflex.size != 1
            or not np.issubdtype(reflex.dtype, np.integer)
            or not np.isin(scripted, [0, 1]).all() or not np.isin(code, [0, 1]).all()):
        raise ValueError("Invalid V4.1 action masks")
    handoff = int(reflex.item())
    if own and handoff==0:
        handoff=n  # Earlier successful autonomous runs recorded no handback.
    if (mode not in {"s1_first", "hybrid", "code"} or not 0 <= handoff <= n
            or (mode == "s1_first") != (handoff > 0) or code[:handoff].any()):
        raise ValueError("Invalid S1 handoff boundary")
    keep = ~scripted.astype(bool)
    keep[:handoff] = False
    for item in ep.agent_trace:
        kind = item.get("kind")
        if kind not in {"deviation", "tool"}:
            continue
        lo, hi = ((item["t_err"], item["t_detect"]) if kind == "deviation"
                  else (item["t_start"], item["t_end"]))
        if type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi <= n:
            raise ValueError("Invalid action interval in training evidence")
        if kind == "tool":
            recorded = item.get("action_hash")
            if recorded:
                buf = np.asarray(arrays["action"][lo:hi], dtype="<f4").tobytes()
                if hashlib.sha256(buf).hexdigest() != recorded:
                    raise ValueError("Tool and array evidence differ")
            if (item.get("status") == "ok" and not item.get("invalid_motion")
                    and not item.get("observation_rejected")
                    and item.get("effect") not in {"error", "blocked", "no_motion"}):
                continue
        keep[lo:hi] = False
    return keep, handoff


def segments(ep, arrays, *, mode, discovery, required=(), adaptive=False):
    """Only Discovery expands to the masked success. Development retains verified code."""
    own = adaptive and discovery and mode=="s1_first" and not ep.interventions and not ep.vlm_calls
    if not ep.success or (not ep.interventions and not own) or ep.skill_errors or ep.collision_or_safety_violation:
        return [], {}
    _, audit = verified_segments(ep, arrays, required=required)
    keep, handoff = _mask(ep, arrays, mode, own=own)
    prefix=0
    if adaptive and discovery and mode=="s1_first":
        from ..v42.learning import validated_prefix
        prefix=validated_prefix(ep, handoff, own)
        if own and (prefix!=ep.num_steps or handoff!=ep.num_steps):
            return [], {}
        if prefix and not arrays["scripted"][:prefix].any():
            keep[:prefix]=True
        else:
            prefix=0
            if own:
                return [], {}
    # Preserve the V4 witness standard even where the demonstration is longer.
    witnesses = audit["witnesses"]
    if not discovery:
        # A partially masked tool cannot be used as a witness or as a repair.
        import numpy as np
        verified_mask = np.zeros_like(keep)
        for item in witnesses.values():
            a, b = item["start"], item["end"]
            if keep[a:b].all():
                verified_mask[a:b] = True
        keep &= verified_mask
    result = []
    ranges = _ranges(keep)
    if prefix and ranges and ranges[0][0]==0 and ranges[0][1]>prefix:
        ranges=[(0,prefix),(prefix,ranges[0][1])] + ranges[1:]
    for a, b in ranges:
        if b - a < 15:
            continue
        tools = sorted(int(i) for i, item in witnesses.items() if a <= item["start"] < item["end"] <= b)
        items = [witnesses[str(i)] for i in tools]
        core = [[w["start"] - a, w["end"] - a] for w in items if w["phase"] == "recovery"]
        phases = [w["operation"] for w in items]
        code = arrays["code"][a:b]
        executor = "code" if code.all() else "mixed" if code.any() else "policy"
        result.append(dict(start=a, end=b, executor=executor, repeats=1, core=core, tools=tools,
                           task=f"{ep.task_suite}/{ep.task_id}", phases=phases,
                           phase="recovery" if core else "demonstration" if discovery else phases[-1],
                           realized_frames=b-a))
        if adaptive and b<=prefix:
            result[-1]["valid_prefix"]=True
    used = {i for block in result for i in block["tools"]}
    if required and not used.intersection(required):
        return [], {}
    kept = {str(i): witnesses[str(i)] for i in sorted(used)}
    return result, dict(witnesses=kept, corrected=any(
        (w["deviation"] or {}).get("source") == "policy" for w in kept.values()),
        operations=dict(Counter(w["operation"] for w in kept.values())),
        masked=ep.num_steps - sum(s["realized_frames"] for s in result),
        handoff=handoff, excluded_intervals=_ranges(~keep),
        **(dict(independent=own, verified_prefix=prefix) if adaptive else {}))


def rank(row):
    """Within a round prefer linked repairs, then complete or initial demonstrations."""
    intervals = row["segments"]
    first = intervals[0]["start"] == 0
    full = first and len(intervals) == 1 and intervals[0]["end"] == row["steps"]
    windows = sum(s["realized_frames"] - 9 for s in intervals)
    return (-row["round"], row["repair_link"] is None, not full, not first, -windows, row["event_id"])


def summary(rows):
    """Count realized demonstrations after every filter and task cap."""
    starts = [r for r in rows if r["segments"][0]["start"] == 0]
    return dict(trajectories=len(rows), tasks=len({tuple(r["case"][:2]) for r in rows}),
                complete=sum(len(r["segments"]) == 1 and r["segments"][0]["end"] == r["steps"]
                             for r in starts),
                with_start=len(starts), tasks_with_start=len({tuple(r["case"][:2]) for r in starts}),
                frames=sum(s["realized_frames"] for r in rows for s in r["segments"]),
                windows=sum(s["realized_frames"] - 9 for r in rows for s in r["segments"]))
