"""Equal-layout paired review. V4.1's historical reviewer remains the A control."""

from collections import Counter, defaultdict
from fractions import Fraction
from functools import partial

from ..v3.contracts import freeze, paired, read
from ..v4.review import _trial, unstable
from ..v41.review import _dispatch_pairs, observation


def evidence(row):
    if not row["blocked"] and row["applied"] and (row["progress"] or row["direct"]):
        return 2
    return int(row["applied"] and not row["blocked"])


def reliable(row):
    return row["win"] and evidence(row) == 2


def grade(cases, targets, initial, layer, layouts=()):
    """Keep the original-case denominator separate from the expanded scope."""
    original = set(cases)
    all_cases = dict(cases)
    for row in layouts:
        key = tuple(row["case"])
        if any(k[:3] == key[:3] for k in all_cases):
            raise ValueError("Duplicate reserve layout")
        all_cases[key] = [row]
    if not original or len({k[:3] for k in original}) != len(original):
        raise ValueError("Expected distinct original layouts")
    tasks = defaultdict(Counter)
    totals, costs, measured, extra = Counter(), Counter(), Counter(), Counter()
    wins, losses, direct, effects, progress, changed, mixed = [], [], [], [], [], [], []
    pairs, seen, verified_tasks = [], set(), set()
    scores = []
    strata = {label: Counter() for label in ("target", "related", "layout")}
    for key, rows in sorted(all_cases.items()):
        if not rows:
            raise ValueError("Missing paired observation")
        tally = Counter()
        for i, r in enumerate(rows):
            identity = tuple(r["case"])
            if identity[:3] != key[:3] or identity in seen:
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
            if i or key not in original:
                extra.update(r["pair_costs"])
        totals.update(tally)
        win_count, loss_count, n = tally["win"], tally["loss"], len(rows)
        tasks[key[:2]].update(n=1, W=win_count, L=loss_count, pairs=n)
        bucket = (
            "layout"
            if key not in original
            else "target"
            if key in targets
            else "related"
        )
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
            (mixed, unstable(rows)),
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
    observations = [r for rows in all_cases.values() for r in rows]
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
        original_cases=len(original),
        pairs=sum(map(len, cases.values())),
        observed=dict(totals),
        direct=direct,
        repairs=direct,
        losses=losses,
        changed_losses=changed,
        progress=progress,
        unstable=mixed,
        deferred=[],
        changed_path_balance=len(direct) - len(changed),
        conservative_balance=len(direct) - len(losses),
        cost_delta=dict(costs),
        cost_pairs=dict(measured),
        retest_costs=dict(extra),
        causal_claim=False,
        W=totals["win"],
        L=totals["loss"],
        G=totals["win"] - totals["loss"],
        R=len(pairs),
        wins=wins,
        target_wins=[k for k in effects if tuple(k) in targets],
        related_wins=[k for k in effects if tuple(k) in original - targets],
        layout_wins=[k for k in effects if tuple(k) not in original],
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


def review_wave(engine, number, directory, wave, batch, available, *, pipeline=None):
    if available is not None:
        raise ValueError("V4.2 requires uncapped eligible retests")
    folder = directory / "retests"
    reserves = {
        tuple(x["task"]): x["initials"]
        for x in read(directory / "sampling.json")["reserved"]
    }
    cases, arms, targets, layers = {}, {}, {}, {}
    layouts, excluded, jobs, unavailable = (
        defaultdict(list),
        defaultdict(list),
        defaultdict(list),
        [],
    )
    for pid, (group, baseline, current, record) in sorted(batch.items()):
        old, new = paired(baseline, current, group["cases"])
        targets[pid] = set(map(tuple, group["original_failures"]))
        layers[pid] = record["layer"]
        cases[pid] = {
            k: [observation(pid, old[k], new[k], layer=layers[pid])]
            for k in sorted(old)
        }
        if record["tag"] == "technical_blocked" or any(
            v[0]["blocked"] for v in cases[pid].values()
        ):
            continue
        planned = set()
        for k in sorted(old, key=lambda k: (k not in targets[pid], k)):
            arms[pid, k] = old[k], new[k]
            row = cases[pid][k][0]
            if not reliable(row):
                if row["loss"]:
                    jobs[pid].extend([(k, 0, None), (k, 1, None)])
                continue
            jobs[pid].append((k, 0, None))
            pool = reserves.get(k[:2], [])
            if len(pool) <= wave % 2:
                jobs[pid].append((k, 1, None))
                unavailable.append(dict(patch=pid, case=k))
            elif k[:2] not in planned:
                planned.add(k[:2])
                jobs[pid].append((k, 0, (*k[:2], pool[wave % 2], k[3])))

    def trial(pid, key, index, layout, **scheduling):
        return _trial(
            engine,
            number,
            pid,
            layout or key,
            *arms[pid, key],
            index,
            observer=partial(observation, layer=layers[pid]),
            **scheduling,
        )

    def stopped(pid):
        return any(r["blocked"] for rows in cases[pid].values() for r in rows) or any(
            r["blocked"] for r in layouts[pid]
        )

    used = 0
    for block in range(2):
        if pipeline is not None:
            (pid,) = batch
            completed = pipeline.dispatch(
                wave, block, pid, jobs, unavailable, trial,
                parallel_arms=engine.protocol.parallel_retest_arms,
            )
        else:
            label = f"wave_{wave}_block_{block}"
            freeze(
                folder / (label + ".json"), dict(jobs=dict(jobs), unavailable=unavailable)
            )
            completed = _dispatch_pairs(
                jobs,
                trial,
                engine.protocol.max_concurrency,
                folder / "dispatch" / label,
                first_check=block == 0,
            )
        for pid, results in completed.items():
            used += 2 * len(results)
            for (k, index, layout), row in zip(jobs[pid], results):
                if stopped(pid):
                    excluded[pid].append(
                        dict(original=k, layout=layout, index=index, observation=row)
                    )
                elif layout:
                    layouts[pid].append(row)
                else:
                    cases[pid][k].append(row)
        if block:
            break
        more = defaultdict(list)
        for pid in sorted(jobs):
            if stopped(pid):
                continue
            observations = [r for rows in cases[pid].values() for r in rows] + layouts[
                pid
            ]
            count = sum(map(reliable, observations))
            for k in sorted({j[0] for j in jobs[pid]}):
                rows = cases[pid][k]
                losses = sum(r["loss"] for r in rows)
                if (count == 1 and any(map(reliable, rows)) and losses < 2) or (
                    count and losses == 1 and unstable(rows)
                ):
                    more[pid].extend([(k, 2, None), (k, 3, None)])
        jobs = more

    for pid, (_, _, _, record) in sorted(batch.items()):
        review = grade(
            cases[pid], targets[pid], record["tag"], layers[pid], layouts[pid]
        )
        costs = Counter(review["retest_costs"])
        for job in excluded[pid]:
            costs.update(job["observation"]["pair_costs"])
            review["pairs"] += int(job["layout"] is None)
        review["retest_costs"] = dict(costs)
        review["excluded_after_block"] = len(excluded[pid])
        if review["tag"] == "technical_blocked":
            record.update(repair_links=[], progress_links=[])
        freeze(
            folder / (pid + ".json"),
            dict(
                patch_hash=record["patch_hash"],
                review=review,
                excluded_after_block=excluded[pid],
                layouts=layouts[pid],
                cases=[
                    dict(original=list(k), observations=rows)
                    for k, rows in cases[pid].items()
                ],
            ),
        )
        record.update(tag=review["tag"], review=review, state=review["tag"])
        freeze(directory / "contributions" / (pid + ".json"), record)
    return used
