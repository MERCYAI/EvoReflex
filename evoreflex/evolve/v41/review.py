"""Paired performance, action evidence and exposure are three different measurements."""

from collections import Counter, defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import partial

from ..v3.contracts import digest, freeze, paired, read
from ..v4.review import _trial, observe, summarize, unstable
from .attribution import already_present, applied_ids


def observation(pid, parent, child, *, layer):
    row = observe(pid, parent, child)
    ids = set(applied_ids(child, pid, layer))
    old = parent.get("actions", [])
    # Control interrupts a plan. Only a later, verified action can demonstrate its benefit.
    witnesses = (
        {a["index"] for a in child.get("actions", []) if pid in a["patches"]} if layer == "control" else ids
    )
    verified = [
        a["index"]
        for j, a in enumerate(child.get("actions", []))
        if a["index"] in witnesses
        and a.get("progress_eligible")
        and (j >= len(old) or a["hash"] != old[j]["hash"])
    ]
    row.update(
        applied=bool(ids),
        applied_indices=sorted(ids),
        verified_indices=verified,
        progress=bool(verified),
        executor=child.get("finish_source"),
        negative_control=pid in child.get("not_applicable", []) and not ids,
        no_progress_delta=int(child.get("agent_exit_reason", child.get("exit_reason")) == "no_progress")
        - int(parent.get("agent_exit_reason", parent.get("exit_reason")) == "no_progress"),
    )
    if layer == "task":
        row["decisions"] = [
            dict(e, parent_same_sequence=already_present(parent, e.get("required_sequence", e["expected"])))
            for e in child.get("task_decisions", {}).get(pid, [])
        ]
        row["applied"] = any(e["adopted"] and not e["parent_same_sequence"] for e in row["decisions"])
        if any("required_sequence" in e for e in row["decisions"]):
            eligible = {i for e in row["decisions"] if e["adopted"] and not e["parent_same_sequence"]
                        for i in e["indices"]}
            row["verified_indices"] = sorted(eligible.intersection(verified))
            row["progress"] = bool(row["verified_indices"])
    if layer == "control":
        row["control_effects"] = child.get("control_effects", {}).get(pid, [])
    if layer == "perception":
        # A prompt alone, an unchanged next action, or unverified movement earns no credit.
        row["applied"] = bool(verified)
        row["shown"] = pid in child.get("perception_shown", [])
        row["triggered"] = row["shown"]
    row["direct"] = row["direct"] and bool(ids) and layer not in {"task", "perception"}
    row["changed_loss"] = row["loss"] and bool(verified or row["changed"] and ids)
    return row


def grade(cases, targets, initial, layer, deferred=()):
    result = summarize(cases, targets, initial, deferred=list(deferred))
    wins, effects, replicated, tasks, progress = [], [], [], defaultdict(Counter), set()
    losses = result["losses"]
    all_rows = [r for rows in cases.values() for r in rows]
    for key, rows in sorted(cases.items()):
        count = tasks[key[:2]]
        count["n"] += 1
        if any(r["progress"] and r["applied"] for r in rows):
            progress.add(key[:2])
        if list(key) in losses:
            count["L"] += 1
        if 2 * sum(r["win"] for r in rows) <= len(rows):
            continue
        wins.append(list(key))
        count["W"] += 1
        if key in targets and 2 * sum(r["win"] and r["applied"] for r in rows) > len(rows):
            effects.append(list(key))
            if len(rows) >= 3:
                replicated.append(list(key))
    g = len(wins) - len(losses)
    targets_won = [k for k in wins if tuple(k) in targets]
    scope = layer != "control" or (len(progress) >= 2 and any(r["negative_control"] for r in all_rows))
    # A one-off signal requires a second independent win or a strict repeated majority.
    stable = bool(effects and (replicated or len(wins) >= 2))
    blocked = result["tag"] == "technical_blocked"
    if blocked:
        letter, why = "E", "technical_block"
    elif g < 0 and not replicated:
        letter, why = "E", "negative_balance"
    elif not scope:
        letter, why = "D", "insufficient_control_scope"
    elif targets_won and stable and g > 0 and not losses:
        letter, why = ("A", "direct_repair") if result["repairs"] else ("B", "replicated_effect")
    elif targets_won:
        letter, why = "C", "gain_with_risk_or_limited_replication"
    elif progress:
        letter, why = "D", "local_progress"
    else:
        letter = "E"
        why = (
            "not_triggered"
            if not any(r["triggered"] or r["shown"] for r in all_rows)
            else "not_applied"
            if not any(r["applied"] for r in all_rows)
            else "no_effect"
        )
    tag = {
        "A": "development_supported",
        "B": "development_supported",
        "C": "diagnosis_pending",
        "D": "potential",
        "E": "technical_blocked" if blocked else "archived",
    }[letter]
    result.update(
        grade=letter,
        reason=why,
        tag=tag,
        W=len(wins),
        L=len(losses),
        G=g,
        R=len(effects),
        wins=wins,
        target_wins=targets_won,
        effect_cases=effects,
        replicated=replicated,
        net_rate=g / len(cases),
        scope_verified=scope,
        task_count=len(tasks),
        application_count=sum(r["applied"] for r in all_rows),
        best_support=letter == "A" or (letter == "B" and bool(replicated)),
        no_progress_delta=sum(r["no_progress_delta"] for r in all_rows),
        task_results=[
            dict(task=list(k), n=c["n"], W=c["W"], L=c["L"], G=c["W"] - c["L"])
            for k, c in sorted(tasks.items())
        ],
    )
    return result


def _dispatch_pairs(jobs, trial, limit, journal, *, first_check=False):
    """Schedule complete pairs, never individual arms. Return each patch in plan order.

    Only the coordinator writes admission markers. On restart, finish the admitted
    prefix before extending it. The engine journal owns both immutable arm receipts.
    """
    if not jobs:
        return {}
    results = {pid: [] for pid in jobs}
    queue = deque()
    pending = {}
    blocked = set()
    admitted = Counter()
    for path in journal.glob("*.json"):
        entry = read(path)
        pid, slot = entry["pid"], entry["slot"]
        if (pid not in jobs or not 0 <= slot < len(jobs[pid])
                or path.stem != digest([pid, slot])
                or entry["job"] != digest(jobs[pid][slot])):
            raise ValueError("Retest admission differs from the frozen plan")
        admitted[pid] += 1

    def submit(pid, slot):
        results[pid].append(None)
        pending[pool.submit(trial, pid, *jobs[pid][slot])] = pid, slot

    def collect(*, replay=False):
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            pid, slot = pending.pop(future)
            row = future.result()
            results[pid][slot] = row
            if row["blocked"]:
                blocked.add(pid)
            elif first_check and slot == 0 and not replay:
                queue.append(pid)

    with ThreadPoolExecutor(max_workers=limit) as pool:
        # Replay the same set even if a later pair reported a block before a crash.
        for pid, count in admitted.items():
            for slot in range(count):
                marker = journal / (digest([pid, slot]) + ".json")
                if not marker.is_file():
                    raise ValueError("Non-contiguous retest admissions")
                if len(pending) == limit:
                    collect(replay=True)
                submit(pid, slot)
        while pending:
            collect(replay=True)

        # Give every patch a turn. Only the first repeat has to pass its
        # technical check before the other seeds of that patch can fan out.
        queue.extend(jobs)
        while queue or pending:
            while queue and len(pending) < limit and not any(f.done() for f in pending):
                pid = queue.popleft()
                slot = len(results[pid])
                if pid in blocked or slot == len(jobs[pid]):
                    continue
                args = jobs[pid][slot]
                freeze(journal / (digest([pid, slot]) + ".json"),
                       dict(pid=pid, slot=slot, job=digest(args)))
                submit(pid, slot)
                if not first_check or slot:
                    queue.append(pid)
            if pending:
                collect()
    return results


def review_wave(engine, number, directory, wave, batch, available):
    """Run each eligible pair once per planned seed. None removes the cross-candidate ceiling."""
    unbounded = available is None
    folder = directory / "retests"
    cases, arms, targets, layers, requests = {}, {}, {}, {}, {}
    deferred = defaultdict(list)
    reserves = {tuple(x["task"]): x["initials"] for x in read(directory / "sampling.json")["reserved"]}
    for pid, (group, baseline, current, record) in sorted(batch.items()):
        old, new = paired(baseline, current, group["cases"])
        targets[pid] = set(map(tuple, group["original_failures"]))
        layers[pid] = record["layer"]
        cases[pid] = {k: [observation(pid, old[k], new[k], layer=layers[pid])] for k in sorted(old)}
        if record["tag"] == "technical_blocked" or any(v[0]["blocked"] for v in cases[pid].values()):
            continue
        wins = sum(v[0]["win"] for v in cases[pid].values())
        for k, (r,) in cases[pid].items():
            arms[pid, k] = old[k], new[k]
            if k in targets[pid] and r["win"]:
                requests[pid, k] = 0 if wins >= 3 else 1
            elif r["loss"]:
                requests[pid, k] = 2
            elif k in targets[pid] and r["progress"]:
                requests[pid, k] = 3
    quotas = (None, None) if unbounded else ((24, 32)[wave], 4)
    used = 0

    def run_pair(p, k, index, layout=None):
        return _trial(
            engine, number, p, layout or k, *arms[p, k], index, observer=partial(observation, layer=layers[p])
        )

    def stopped(pid):
        return any(r["blocked"] for rows in cases[pid].values() for r in rows)

    after_block = defaultdict(list)
    for block, quota in enumerate(quotas):
        if unbounded:
            chosen = sorted(requests)
        else:
            rank, ordered = Counter(), []
            for p, k in sorted(requests, key=lambda x: (requests[x], digest([number, x]))):
                ordered.append((rank[p], requests[p, k], digest([number, p, k]), p, k))
                rank[p] += 1
            slots = min(quota, available - used) // 4
            chosen = [(p, k) for _, _, _, p, k in sorted(ordered)[:slots]]
        freeze(
            folder / f"wave_{wave}_block_{block}.json",
            dict(quota=quota, requests=len(requests), selected=chosen),
        )
        for pid, k in sorted(set(requests) - set(chosen)):
            deferred[pid].append(dict(case=list(k), block=block, additional_pairs=2, reason="quota"))
        scheduled = defaultdict(list)
        for pid, k in chosen:
            scheduled[pid].extend((k, i) for i in (2 * block, 2 * block + 1))
        completed = _dispatch_pairs(
            scheduled, run_pair, engine.protocol.max_concurrency,
            folder / "dispatch" / f"wave_{wave}_block_{block}", first_check=block == 0,
        )
        for pid, rows in completed.items():
            used += 2 * len(rows)
            for (k, index), row in zip(scheduled[pid], rows):
                if stopped(pid):
                    # An already admitted pair can finish past the first blocked
                    # slot. Account for it without feeding a partial block to grade.
                    after_block[pid].append(dict(original=list(k), index=index, observation=row))
                else:
                    cases[pid][k].append(row)
        requests = {
            (p, k): 0
            for p, k in chosen
            if not stopped(p) and (unstable(cases[p][k]) or any(r["loss"] for r in cases[p][k]))
        }
    # A patch may help more than one task. Each task has one reserved layout per wave.
    # Multiple wins on the same task must not duplicate that layout or its journal key.
    possibilities, unavailable = [], []
    for p in sorted(cases):
        if stopped(p) or batch[p][3]["tag"] == "technical_blocked":
            continue
        seen = set()
        for k in sorted(targets[p]):
            task = k[:2]
            if task in seen or 2 * sum(r["win"] for r in cases[p][k]) <= len(cases[p][k]):
                continue
            seen.add(task)
            if len(reserves[task]) <= wave % 2:
                unavailable.append(dict(patch=p, task=list(task), reason="no_reserved_layout"))
                continue
            key = (*task, reserves[task][wave % 2], k[3])
            possibilities.append((digest([number, p, key]), p, k, key))
            if not unbounded:
                break
    possibilities.sort()
    picks = possibilities if unbounded else possibilities[: min(8, available - used) // 2]
    freeze(
        folder / f"layouts_{wave}.json",
        dict(
            quota=None if unbounded else 8,
            selected=picks,
            deferred=[dict(patch=p, reason="quota") for _, p, _, _ in possibilities[len(picks):]],
            **(dict(unavailable=unavailable) if unbounded else {}),
        ),
    )
    by_patch = defaultdict(list)
    for _, p, k, key in picks:
        by_patch[p].append((k, 0, key))

    # Keep per-patch ordering and stop on technical failures. Never expose layout outcomes
    # to revision feedback or count them as additional original-state observations.
    layouts = _dispatch_pairs(
        by_patch, run_pair, engine.protocol.max_concurrency if unbounded else 1,
        folder / "dispatch" / f"layouts_{wave}",
    )
    used += 2 * sum(map(len, layouts.values()))
    for pid, (_, _, _, record) in sorted(batch.items()):
        results = layouts.get(pid, [])
        initial = "technical_blocked" if any(r["blocked"] for r in results) else record["tag"]
        review = grade(cases[pid], targets[pid], initial, layers[pid], deferred[pid])
        extra = after_block.get(pid, [])
        if extra:
            review["pairs"] += len(extra)
            review["excluded_after_block"] = len(extra)
        if results or extra:
            counts = Counter(review["retest_costs"])
            for result in results + [x["observation"] for x in extra]:
                counts.update(result["pair_costs"])
            review["retest_costs"] = dict(counts)
        if review["tag"] == "technical_blocked":
            record.update(repair_links=[], progress_links=[])
        freeze(
            folder / (pid + ".json"),
            dict(
                patch_hash=record["patch_hash"],
                review=review,
                **(dict(excluded_after_block=extra) if extra else {}),
                **(dict(layouts=results) if unbounded else dict(layout=results[0] if results else None)),
                cases=[dict(original=list(k), observations=v) for k, v in cases[pid].items()],
            ),
        )
        record.update(tag=review["tag"], review=review, state=review["tag"])
        freeze(directory / "contributions" / (pid + ".json"), record)
    return used
