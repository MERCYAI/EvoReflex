"""Task evidence is frozen before simulation and checked on executed calls."""

from ..v3.observations import blocked
from ..v41.attribution import decisions


def task_contract(proposal):
    clean = dict(proposal)
    optional = clean.pop("optional_final_observation", False)
    keys = clean.pop("key_calls", None)
    sequence = clean.get("expected_behavior", [])
    if type(optional) is not bool or (
        optional
        and (
            not sequence
            or sequence[-1] != "reobserve"
            or sequence[-2:-1] == ["reobserve"]
        )
    ):
        raise ValueError("Only the final observation can be optional on success")
    if clean.get("layer") != "task":
        if optional or keys is not None:
            raise ValueError("Task-only evidence fields")
        return clean, {}
    if keys is not None and (
        not isinstance(keys, list)
        or len(keys) != sum(op != "reobserve" for op in sequence)
        or any(not isinstance(key, dict) or "op" in key for key in keys)
    ):
        raise ValueError("Expected one argument subset per actual tool")
    return clean, dict(optional_final_observation=optional, key_calls=keys)


def check_execution(item, patch, actual, tools, at_end, completed):
    expected = item["expected"]
    full = item["adopted"]
    optional = bool(
        patch
        and patch.get("optional_final_observation")
        and expected[-1:] == ["reobserve"]
    )
    required = expected[:-1] if optional else expected
    terminal = bool(
        optional
        and completed
        and at_end
        and tools
        and actual[0][3] == item["turn"]
        and [a[0] for a in actual] == required
    )
    valid = bool(
        patch
        and patch["hash"] == item["hash"]
        and patch["expected_behavior"] == expected
    )
    constraints = patch.get("key_calls") if patch else None
    args_match = constraints is None or (
        len(constraints) == len(tools)
        and all(
            all(k in tool[2] and tool[2][k] == v for k, v in spec.items())
            for tool, spec in zip(tools, constraints)
        )
    )
    item.update(
        full_match=full,
        success_termination=terminal,
        required_sequence=required,
        key_match=bool(valid and args_match and (full or terminal)),
    )
    item["adopted"] = item["key_match"]


def annotate(row, trace, patches):
    contracts = {p["id"]: p for p in patches if p["layer"] == "task"}
    completed = bool(
        row["success"]
        and row["exit_reason"] == "task_done"
        and row["finish_source"] == "code"
        and not blocked(row)
        and not row.get("skill_errors")
    )
    row["task_decisions"], row["control_effects"] = decisions(
        trace, contracts=contracts, completed=completed
    )
