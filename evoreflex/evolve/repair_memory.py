"""Retrieve validated guidance matching only public observation fields."""
import json
from pathlib import Path


def require_development(value):
    """Reject held-out data wherever an explicit stage/split marker occurs."""
    if isinstance(value, dict):
        for key, child in value.items():
            if key in {"stage", "split", "data_split"} and isinstance(child, str):
                if any(token in child.lower() for token in ("confirmation", "holdout", "heldout", "eval")):
                    raise ValueError("only training/development evidence may reach repair development")
            require_development(child)
    elif isinstance(value, list):
        for child in value:
            require_development(child)


def retrieve_runtime(path, *, task_suite, task_id, policy_version, skill_sha256,
                     failure_type=None, public_start_sha256=None, limit=6, allow_candidate=False):
    """Read a promoted export; no diagnosis or held-out outcomes reach runtime.

    The optional exact-public-start program is a conservative compatibility
    hook. New exports contain guidance only.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    scopes = {"validated_train_dev_guidance"}
    if allow_candidate:
        scopes.add("candidate_train_dev_guidance")
    if data.get("schema_version") != 1 or data.get("scope") not in scopes:
        raise ValueError("runtime requires a promoted repair-memory export")
    require_development(data)
    matches = [row for row in data.get("entries", []) if
               (row.get("task_suite"), row.get("task_id"), row.get("policy_version"), row.get("skill_sha256")) ==
               (task_suite, task_id, policy_version, skill_sha256)
               and (failure_type is None or row.get("failure_type") == failure_type)][-limit:]
    program = None
    for row in reversed(matches):
        candidate = row.get("frozen_program")
        if (public_start_sha256 and isinstance(candidate, dict)
                and candidate.get("source") == "verified_matched_reset"
                and candidate.get("public_start_sha256") == public_start_sha256
                and candidate.get("evidence") and isinstance(candidate.get("calls"), list)
                and all(isinstance(call, dict) and isinstance(call.get("op"), str) for call in candidate["calls"])):
            program = candidate
            break
    return {"guidance": matches, "program": program}
