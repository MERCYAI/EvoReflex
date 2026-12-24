"""Layer-specific public execution witnesses, kept separate from paired performance."""

from ..v3.contracts import digest


def attach(patch, audit):
    patch["supporting_evidence"] = audit["supporting_evidence"]
    patch["expected_behavior"] = audit["expected_behavior"]
    patch["hash"] = digest({k: v for k, v in patch.items() if k != "hash"})


def decisions(trace, *, contracts=None, completed=False):
    """Only a prompt visible BEFORE a turn can be adopted. Match actual calls in order."""
    shown = {}
    result = {}
    tokens = []
    turn = None
    controls = {}
    for index, e in enumerate(trace):
        kind = e.get("kind")
        if kind == "patch_guidance" and e.get("layer") == "task":
            shown[e["patch_id"]] = e
        if kind == "agent_turn":
            turn = e.get("query")
            if tokens:
                tokens.append(("reobserve", None, None, turn))
            for pid, item in shown.items():
                result.setdefault(pid, []).append(
                    dict(
                        turn=turn,
                        offset=len(tokens),
                        expected=item["expected_behavior"],
                        requested=e.get("requested_calls", []),
                        hash=item["patch_hash"],
                        handoff=bool(e.get("handoff")),
                        adopted=False,
                    )
                )
            shown = {}
        if (
            kind == "tool"
            and e.get("status") == "ok"
            and e.get("phase") == "agent"
            and e["t_end"] > e["t_start"]
        ):
            tokens.append((e["call"]["op"], index, e["call"], turn))
            for pid, override in e.get("applied_overrides", {}).items():
                if override.get("control") and e.get("control_barrier"):
                    controls.setdefault(pid, []).append(
                        dict(index=index, turn=turn, rule=override["control"], end=e["t_end"], call=e["call"])
                    )
    for rows in result.values():
        for item in rows:
            expect = item["expected"]
            start = item.pop("offset")
            actual = tokens[start : start + len(expect)]
            tools = [t for t in actual if t[1] is not None]
            item["executed"] = [t[2] for t in tools]
            item["adopted"] = bool(
                tools and actual[0][3] == item["turn"] and [a[0] for a in actual] == expect
            )
            if contracts is not None:
                from ..v42.attribution import check_execution
                check_execution(item, contracts.get(pid), actual, tools, start + len(actual) == len(tokens),
                                completed)
            item["indices"] = [t[1] for t in tools] if item["adopted"] else []
    return result, controls


def actual_sequences(trace):
    sequence = []
    for e in trace:
        if e.get("kind") == "agent_turn" and sequence:
            sequence.append("reobserve")
        if (
            e.get("kind") == "tool"
            and e.get("phase") == "agent"
            and e.get("status") == "ok"
            and e["t_end"] > e["t_start"]
        ):
            sequence.append(e["call"]["op"])
    return sequence


def already_present(row, expected):
    ops = row.get("operation_sequence", [])
    return any(ops[i : i + len(expected)] == expected for i in range(len(ops)))


def applied_ids(row, pid, layer):
    if layer == "perception":
        return row.get("perception_effects", {}).get(pid, [])
    if layer == "task":
        return [i for e in row.get("task_decisions", {}).get(pid, []) if e["adopted"] for i in e["indices"]]
    if layer == "control":
        return [e["index"] for e in row.get("control_effects", {}).get(pid, [])]
    return [a["index"] for a in row.get("actions", []) if pid in a["patches"]]


def evidence_indices(row, pid):
    return applied_ids(row, pid, "task")


def bridge_ok(patch, rows):
    touched = {
        tuple(r["case"][:2])
        for r in rows
        if list(r["case"][:2]) in patch["scope"] and applied_ids(r, patch["id"], patch["layer"])
    }
    return len(touched) >= (2 if patch["layer"] == "control" else 1)


def add_task_links(patch, group, parent, current, record):
    if patch["layer"] != "task" or record["tag"] == "technical_blocked":
        return
    pid = patch["id"]
    old = {tuple(r["case"]): r for r in parent}
    targets = dict(zip(map(tuple, group["original_failures"]), group["evidence_refs"], strict=True))
    for row in current:
        k = tuple(row["case"])
        base = old[k]
        if (
            k not in targets
            or not row["success"]
            or base["success"]
            or pid not in row["triggered_patches"]
            or row.get("finish_source") == "automatic_recovery"
        ):
            continue
        if already_present(base, patch["expected_behavior"]):
            continue
        refs = {i for e in row.get("task_decisions", {}).get(pid, [])
                if e["adopted"] and e.get("full_match", True) for i in e["indices"]}
        before = base.get("actions", [])
        verified = [
            a["index"]
            for j, a in enumerate(row["actions"])
            if a["index"] in refs
            and a.get("progress_eligible")
            and (j >= len(before) or a["hash"] != before[j]["hash"])
        ]
        if verified and not any(
            x["event_id"] == row["event_id"] for x in record["repair_links"] + record["progress_links"]
        ):
            record["progress_links"].append(
                dict(
                    case=list(k),
                    original_id=targets[k],
                    control_id=base["event_id"],
                    event_id=row["event_id"],
                    kind="progress",
                    patch_hash=patch["hash"],
                    patch_id=pid,
                    tool_indices=verified,
                    instruction=row["instruction"],
                    policy=row["condition"]["policy"],
                    witness="prompt_adoption",
                )
            )
