"""Freeze one compatible subset. Every real interaction and handoff spends K."""

from ..v3.contracts import digest, freeze
from ..v3.patches import interaction_record, interaction_risks, overlap
from ..v3.observations import blocked


def bridge_keys(patch, records):
    # Include reviewed regressions (including reserve layouts), never report cases.
    losses = records[patch["id"]]["review"].get("losses", [])
    return set(map(tuple, patch["cases"])) | set(map(tuple, losses))


def conflict(a, b):
    if set(a["replaces"]) & set(b["replaces"]):
        return "same_replacement"
    if overlap(a, b):
        for reader, writer in ((a, b), (b, a)):
            if any(
                "skill:" + key in writer["write_set"] for key in reader["dependencies"]
            ):
                return "dependency_changed"
        if set(a["write_set"]) & set(b["write_set"]):
            return "shared_write"
    return None


def priority(patch, records):
    review = records[patch["id"]]["review"]
    return (
        review["grade"],
        -review.get("utility", review.get("net_rate", 0)),
        len(review["losses"]),
        patch["id"],
    )


def integrate(
    engine, number, folder, plan, selected, records, outcomes, discovery, policy, parent
):

    def original_order(items):
        return [p for p in selected if p in items]

    limit = engine.protocol.interaction_budget
    accepted, rejected, interactions, reserved = [], {}, [], set()
    used, draft = 0, parent
    for candidate in sorted(selected, key=lambda p: priority(p, records)):
        pid = candidate["id"]
        trial = original_order(accepted + [candidate])
        needed = reserved | bridge_keys(candidate, records)
        if not candidate["cases"] or len(needed) + used > limit:
            rejected[pid] = dict(reason="bridge_budget_or_missing_cases")
            continue
        blockers = {
            p["id"]: reason for p in accepted if (reason := conflict(p, candidate))
        }
        if blockers:
            rejected[pid] = dict(reason="conflict", with_patches=blockers)
            continue

        for other in accepted:
            risks = interaction_risks([other, candidate])
            if not risks:
                continue
            a, b = original_order([other, candidate])
            pair = [a["id"], b["id"]]
            common = set(map(tuple, a["cases"])) & set(map(tuple, b["cases"]))
            keys = sorted(common)

            def subset(rows):
                return [r for r in rows if tuple(r["case"]) in common]

            single = {key: subset(outcomes[key]) for key in pair}
            rerun = [
                p
                for p in (a, b)
                if any(
                    r["condition"]["route"] != "code_policy" for r in single[p["id"]]
                )
            ]
            cost = len(keys) * (1 + len(rerun))
            if not keys or used + cost + len(needed) > limit:
                rejected[pid] = dict(reason="unverified_interaction", pair=pair)
                break
            path = digest(pair)
            freeze(
                folder / "interaction_plans" / (path + ".json"),
                dict(
                    patches=pair,
                    cases=keys,
                    cost=cost,
                    route_rechecks=[p["id"] for p in rerun],
                ),
            )
            try:
                joint = engine.backend.materialize(parent, [a, b], folder / "harnesses")
            except ValueError as exc:
                rejected[pid] = dict(
                    reason="incompatible_pair", pair=pair, error=str(exc)
                )
                break
            name = f"r{number}/interaction/{path}"
            for patch in rerun:
                arm = engine.backend.materialize(parent, [patch], folder / "harnesses")
                single[patch["id"]] = engine.collect(
                    name + "/" + patch["id"], keys, policy, arm, "interaction", number
                )
            rows = engine.collect(name, keys, policy, joint, "interaction", number)
            used += cost
            fact = interaction_record(
                a, b, subset(discovery), single[a["id"]], single[b["id"]], rows, keys
            )
            fact["arm_technical_issues"] = [
                r["event_id"] for arm in single.values() for r in arm if blocked(r)
            ]
            freeze(folder / "interactions" / (path + ".json"), fact)
            interactions.append(fact)
            # Only an additional regression caused by combining the arms is a new veto.
            joint_loss = set(map(tuple, fact["lost_parent_successes"]))
            for arm in single.values():
                joint_loss -= {tuple(r["case"]) for r in arm if not r["success"]}
            if (
                fact["technical_issues"]
                or fact["arm_technical_issues"]
                or fact["lost_repairs"]
                or joint_loss
            ):
                rejected[pid] = dict(
                    reason="interaction_regression", pair=pair, evidence=path
                )
                break
        if pid in rejected:
            continue
        try:
            updated = engine.backend.materialize(parent, trial, folder / "harnesses")
        except ValueError as exc:
            rejected[pid] = dict(reason="invalid_registry", error=str(exc))
            continue
        accepted, reserved, draft = trial, needed, updated

    freeze(
        folder / "merge.json",
        dict(
            plan=plan,
            selected=[p["id"] for p in accepted],
            harness=draft,
            K_used=used,
            bridge_reserved=len(reserved),
            deferred=rejected,
        ),
    )
    return draft, accepted, interactions, used
