"""Grade one original observation per distinct development layout."""

from collections import Counter, defaultdict
from fractions import Fraction


def evidence(row):
    if not row["blocked"] and row["applied"] and (row["progress"] or row["direct"]):
        return 2
    return int(row["applied"] and not row["blocked"])


def reliable(row):
    return row["win"] and evidence(row) == 2


def grade(cases, targets, initial, layer):
    if not cases or len({k[:3] for k in cases}) != len(cases):
        raise ValueError("Expected distinct original layouts")
    tasks = defaultdict(Counter)
    totals, costs, measured = Counter(), Counter(), Counter()
    wins, losses, direct, effects, progress, changed = [], [], [], [], [], []
    pairs, seen, verified_tasks = [], set(), set()
    scores = []
    strata = {label: Counter() for label in ("target", "related", "layout")}
    for key, rows in sorted(cases.items()):
        if len(rows) != 1:
            raise ValueError("Expected one observation per layout")
        tally = Counter()
        for r in rows:
            identity = tuple(r["case"])
            if identity != key or identity in seen:
                raise ValueError("Mismatched or duplicate paired seed")
            seen.add(identity)
            r["evidence_level"] = evidence(r)
            if reliable(r):
                pairs.append(list(identity))
            if evidence(r) == 2:
                verified_tasks.add(key[:2])
            for field in (
                "win",
                "loss",
                "direct",
                "changed_loss",
                "changed",
                "triggered",
                "shown",
                "progress",
                "recovery",
                "blocked",
                "parent_success",
                "child_success",
            ):
                tally[field] += int(r[field])
            costs.update(r["cost_delta"])
            measured.update(r["cost_delta"].keys())
        totals.update(tally)
        win_count, loss_count, n = tally["win"], tally["loss"], len(rows)
        tasks[key[:2]].update(n=1, W=win_count, L=loss_count, pairs=n)
        bucket = "target" if key in targets else "related"
        strata[bucket].update(
            layouts=1,
            pairs=n,
            wins=win_count,
            losses=loss_count,
            ties=n - win_count - loss_count,
            reliable_wins=sum(map(reliable, rows)),
        )
        scores.append(
            (
                bucket,
                Fraction(win_count - loss_count, n),
                Fraction(win_count - 2 * loss_count, n),
            )
        )
        for group, condition in (
            (wins, win_count),
            (losses, loss_count),
            (changed, tally["changed_loss"]),
            (direct, any(reliable(r) and r["direct"] for r in rows)),
            (effects, any(map(reliable, rows))),
            (progress, any(evidence(r) == 2 for r in rows)),
        ):
            if condition:
                group.append(list(key))

    def average(index, buckets):
        values = [score[index] for score in scores if score[0] in buckets]
        return sum(values, Fraction()) / len(values) if values else None

    full = {"target", "related", "layout"}
    net, utility = average(1, full), average(2, full)
    scope_results = {
        label: dict(
            counts,
            net_rate=float(average(1, {label})) if counts else None,
            utility=float(average(2, {label})) if counts else None,
        )
        for label, counts in strata.items()
    }
    observations = [r for rows in cases.values() for r in rows]
    shared = layer == "control" or (layer == "perception" and len(tasks) > 1)
    scope = not shared or (
        len(verified_tasks) >= 2 and any(r["negative_control"] for r in observations)
    )
    blocked = bool(totals["blocked"] or initial == "technical_blocked")
    severe = any(r.get("confirmed_severe_regression") for r in observations)
    if blocked or severe:
        letter, reason = "E", "technical_block" if blocked else "severe_regression"
    elif not progress:
        letter, reason = "E", "no_verified_effect"
    elif not scope or not pairs or utility <= 0:
        letter, reason = (
            "D",
            "scope_incomplete" if not scope else "insufficient_net_evidence",
        )
    elif len(pairs) == 1:
        letter, reason = "C", "limited_replication"
    else:
        letter, reason = (
            ("A", "direct_repair") if direct else ("B", "replicated_effect")
        )
    tag = dict(
        A="development_supported",
        B="development_supported",
        C="diagnosis_pending",
        D="potential",
        E="technical_blocked" if blocked or severe else "archived",
    )[letter]
    return dict(
        tag=tag,
        grade=letter,
        reason=reason,
        initial_tag=initial,
        original_cases=len(cases),
        pairs=sum(map(len, cases.values())),
        observed=dict(totals),
        direct=direct,
        repairs=direct,
        losses=losses,
        changed_losses=changed,
        progress=progress,
        unstable=[],
        deferred=[],
        changed_path_balance=len(direct) - len(changed),
        conservative_balance=len(direct) - len(losses),
        cost_delta=dict(costs),
        cost_pairs=dict(measured),
        causal_claim=False,
        W=totals["win"],
        L=totals["loss"],
        G=totals["win"] - totals["loss"],
        R=len(pairs),
        wins=wins,
        target_wins=[k for k in effects if tuple(k) in targets],
        related_wins=[k for k in effects if tuple(k) not in targets],
        layout_wins=[],
        effect_cases=effects,
        reliable_wins=pairs,
        replicated=pairs if len(pairs) >= 2 else [],
        same_layout_repeat=len(pairs) > len(effects),
        cross_layout_repeat=len(effects) >= 2,
        net_rate=float(net),
        utility=float(utility),
        original_net_rate=float(average(1, full - {"layout"})),
        scope_results=scope_results,
        scope_verified=scope,
        task_count=len(tasks),
        application_count=sum(r["applied"] for r in observations),
        no_progress_delta=sum(r["no_progress_delta"] for r in observations),
        task_results=[
            dict(task=list(k), **c, G=c["W"] - c["L"]) for k, c in sorted(tasks.items())
        ],
    )
