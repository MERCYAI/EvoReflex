"""Core and auxiliary citations are a frozen, task-local Discovery allowlist."""

from ..v3.contracts import validate_case


def menu(group, rows):
    cases = {tuple(c) for c in group["cases"]}
    targets = dict(zip(group["evidence_refs"], group["original_failures"], strict=True))
    if not targets or len(targets) != len(group["evidence_refs"]):
        raise ValueError("Invalid frozen core IDs")
    core, support, seen = {}, {}, set()
    scope = {tuple(t) for t in group["scope"]}
    for row in sorted(rows, key=lambda r: r["case"]):
        key, uid = tuple(row["case"]), row["event_id"]
        validate_case(key, "discovery")
        if (
            row.get("source_split") != "discovery"
            or key not in cases
            or key[:2] not in scope
            or uid in seen
            or not isinstance(uid, str)
            or not uid
        ):
            raise ValueError("Outside frozen Discovery group")
        seen.add(uid)
        cases.remove(key)
        if uid in targets:
            if tuple(targets[uid]) != key or row["success"]:
                raise ValueError("Core ID is not the designated failure")
            core[f"C{len(core) + 1}"] = uid
        else:
            support[f"S{len(support) + 1}"] = uid
    if cases or set(core.values()) != set(targets):
        raise ValueError("Missing frozen group evidence")
    return dict(core=core, support=support, tasks={r["event_id"]: list(r["case"][:2]) for r in rows})


def normalize(proposal, allowed):
    if not isinstance(proposal, dict):
        raise ValueError("Expected one proposal object")
    aliases = {**allowed["core"], **allowed["support"]}
    valid, core = set(aliases.values()), set(allowed["core"].values())

    def fail(msg):
        raise ValueError(f"{msg}. Allowed evidence: {allowed}")

    def resolve(key):
        raw = proposal.get(key, [])
        if type(raw) is not list or not all(isinstance(t, str) for t in raw):
            fail("Expected a list of evidence IDs")
        ids = [aliases.get(t, t) for t in raw]
        if not set(ids) <= valid:
            fail("Unknown, cross-task or non-Discovery ID")
        return ids

    supplied, extra = resolve("evidence_refs"), resolve("supporting_evidence")
    if len(set(supplied + extra)) != len(supplied + extra):
        fail("Duplicate citation")
    if core.intersection(extra):
        fail("Supporting citations may only reference contrasts")
    refs = [i for i in supplied if i in core]
    if not refs:
        fail("Missing explicit diagnostic evidence")
    moved = [i for i in supplied if i not in core]
    if "tasks" in allowed:
        cited = {tuple(allowed["tasks"][i]) for i in refs}
        if any(tuple(allowed["tasks"][i]) not in cited for i in extra + moved):
            fail("Contrast does not belong to a cited task")
    clean = dict(proposal, evidence_refs=refs)
    clean.pop("supporting_evidence", None)
    expected = clean.pop("expected_behavior", [])
    if (
        not isinstance(expected, list)
        or len(expected) > 8
        or any(not isinstance(x, str) or not x.isidentifier() or len(x) > 64 for x in expected)
        or (expected and clean.get("layer") != "task")
    ):
        fail("Invalid expected_behavior")
    audit = dict(
        allowed=allowed,
        original=proposal,
        expected_behavior=expected,
        normalized=clean,
        moved=moved,
        supporting_evidence=extra + moved,
        revision_spent=False,
        reason="known_contrasts_reclassified" if moved else "validated",
    )
    return clean, audit
