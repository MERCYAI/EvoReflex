"""Five-stage v3 orchestration. Real side effects are isolated in the backend.

Receipts bind every operation to its full request. Resuming reuses all valid
successes AND failures. A failed API/worker is retried separately and cannot
become a task failure, reduce a denominator or refresh a proposal budget.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
import threading
from .observations import blocked
from .admission import balanced_schedule

from .contracts import TASKS, ROUTES, LEARNING_SPLITS, Journal, condition, digest, freeze, read, validate_outcome
from .evidence import EvidenceStore
from .sampling import ensure_plan
from .training import v41_steps
from .patches import make_groups, validate_patch, contribution, interaction_risks, interaction_record
from .admission import reserve, decide
from .reporting import compare_behavior, snapshot, summarize_arm


class InfrastructureError(RuntimeError):
    """Backend may retry this category; code/schema errors consume normal revision budgets."""

    def __init__(self, message, *, http_status=None):
        super().__init__(message)
        self.http_status = http_status


class Engine:
    def __init__(self, root, protocol, backend, *, initial_policy, initial_harness, ledger=None, retry_generation=0, parent_import=None):
        self.root, self.protocol, self.backend = Path(root), protocol, backend
        self.v4 = protocol.v4
        self.v41 = hasattr(protocol, "first_discovery")
        self.v42 = hasattr(protocol, "variant")
        self.start_modes = {}
        self.journal = Journal(self.root)
        self.store = EvidenceStore(self.root / "learning")
        self.ledger = ledger
        if type(retry_generation) is not int or retry_generation < 0:
            raise ValueError("Retry generation must be a nonnegative operator-issued integer")
        self.retry_generation = retry_generation
        self.semaphore = threading.BoundedSemaphore(protocol.max_concurrency)
        self.initial_policy, self.initial_harness = initial_policy, initial_harness
        self.runtime = backend.runtime_identity()
        self.binding = dict(protocol=protocol.validate(), initial_policy=initial_policy, initial_harness=initial_harness,
                            runtime=self.runtime)
        config = getattr(backend, "config", {})
        if sum(k in config for k in ("r1_parent","r2_parent","continuation_parent")) > 1:
            raise ValueError("Ambiguous parent")
        self.parent_import = config.get("continuation_parent", config.get("r2_parent", config.get("r1_parent", parent_import)))
        self.first_round = 1
        if self.parent_import is not None:
            if not getattr(protocol, "r2_upgrade", False) or protocol.rounds < 2:
                raise ValueError("R1 import requires the V4.2 continuation protocol")
            self.first_round = self.parent_import["round"] + 1
            self.binding[f"r{self.first_round-1}_parent"] = self.parent_import
        if not self.v42:
            self.binding["ledger"] = str(Path(ledger).resolve())
        freeze(self.root / "protocol.json", self.binding)
        # Equal protocols are reusable specifications, not unique experiments.
        import uuid
        identity = self.root / "experiment_id.json"
        if not identity.exists():
            freeze(identity, {"uuid": str(uuid.uuid4()), "binding": digest(self.binding)})
        saved = read(identity)
        if saved["binding"] != digest(self.binding):
            raise ValueError("Experiment identity belongs to a different protocol")
        self.experiment = str(uuid.UUID(saved["uuid"]))
        freeze(self.root / "retry_generations" / f"{retry_generation}.json",
               dict(generation=retry_generation, contract="new infrastructure attempts only; never new proposal revisions"))

    def call(self, name, request, fn, attempts):
        """Persist each actual failed/successful attempt, including SDK usage where available."""
        def run():
            for attempt in range(attempts):
                path = self.root / "attempts" / digest([name, request, self.retry_generation]) / f"{attempt}.json"
                if path.exists():
                    receipt = read(path)
                else:
                    try:
                        with self.semaphore:
                            value = fn()
                        receipt = {"ok": True, "value": value}
                    except InfrastructureError as exc:
                        receipt = {"ok": False, "error": str(exc), "category": "infrastructure"}
                        if self.v4 and exc.http_status is not None:
                            receipt["http_status"] = exc.http_status
                            if attempt + 1 < attempts and exc.http_status in {429, 500, 502, 503, 504}:
                                # Stagger cases using the frozen request hash. Allow an outage
                                # to clear without adding SDK requests or episode attempts.
                                jitter = int(path.parent.name[attempt], 16)
                                receipt["retry_delay_seconds"] = (60 if attempt == 0 else 420) + jitter
                    freeze(path, receipt)
                    if not receipt["ok"] and attempt + 1 < attempts:
                        import time
                        time.sleep(receipt.get("retry_delay_seconds", min(30, 2 ** attempt)))
                if receipt["ok"]:
                    return receipt["value"]
            raise InfrastructureError(f"Bounded attempts exhausted for {name}; retained results remain resumable")
        return self.journal.operation(name, request, run)

    def collect(self, name, cases, policy, harness, split, round_number, *, route="code_policy", mode="hybrid",
                executor=None, retest_start=None, skill_probe=None):
        # Route the system arm before choosing a collector. Standalone selection and all
        # learning splits keep the exact original request, including its operation identity.
        memory_profile = None
        if name == "r3/report_hybrid_m":
            raise ValueError("The retrospective R3 diagnostic is read-only")
        if split == "report" and mode == "hybrid" and route == "code_policy" and round_number >= 4:
            from ..adaptation import memory
            if memory.enabled(self, round_number):
                memory_profile = memory.report_profile(self, round_number, policy, harness)
        def one(case):
            decision = memory.choice(memory_profile, case) if memory_profile is not None else None
            actual_mode = "standalone" if decision and decision["strategy"] == "s1_only" else mode
            identity = condition(policy, harness, self.runtime, mode=actual_mode, route=route)
            if self.v4:
                start = "standalone" if actual_mode == "standalone" else "code" if route == "code" else "hybrid"
                if split == "retest":
                    from .contracts import validate_case
                    validate_case(case, "development")
                    start = retest_start
                if start == "hybrid" and split in {"discovery", "development", "interaction", "control"}:
                    start = self.start_modes[tuple(case)]
                identity["start_mode"] = start
            # Deliberate repetitions have a different name. Never search a directory for the best outcome.
            request = dict(case=list(case), condition=identity, split=split, round=round_number)
            if decision:
                request["memory"] = decision
            if skill_probe:
                if split!="control" or mode!="hybrid" or not getattr(self.protocol,"r2_upgrade",False):
                    raise ValueError("Skill probes may only execute in isolated development controls")
                request["skill_probe"]=skill_probe
            row = self.call(name + "/" + digest(case), request,
                            lambda: self.backend.episode(request, self.root / "raw" / split / digest([name, case])),
                            self.protocol.episode_attempts)
            validate_outcome(row, case, identity)
            if decision and (any(row.get("memory", {}).get(k) != v for k,v in decision.items())
                             or (decision["strategy"] == "s1_only" and row["costs"]["api_calls"])):
                raise ValueError("M rollout differs from the frozen task choice")
            if row.get("source_split") != split:
                raise ValueError("Execution receipt source partition mismatch")
            if split in LEARNING_SPLITS and not skill_probe:
                self.store.append(row, split=split, round_number=round_number)
            return row
        # Single-case screen extensions must also use the shared worker pool.
        # A control or a retest already on that pool calls collect without an executor.
        if len(cases) == 1 and not (executor is not None and self.v42 and self.protocol.pipelined):
            return [one(cases[0])]
        if executor is not None:
            return list(executor.map(one, cases))
        with ThreadPoolExecutor(max_workers=self.protocol.max_concurrency) as pool:
            return list(pool.map(one, cases))

    def develop(self, round_number, directory, groups, discovery, policy, parent):
        patches, records, outcomes = {}, {}, {}
        self.screened_executions = 0
        scheduler = None
        if self.v42 and self.protocol.active("C"):
            from ..v42.development import Scheduler
            scheduler = Scheduler(self, directory, round_number)
            if getattr(self.protocol, "r2_upgrade", False):
                from ..v42.routing import checked_profile
                scheduler.routing = checked_profile(directory, "route_development.json", round_number, policy)
        potential = None
        if self.v42 and self.protocol.tiered:
            from ..v42.potential import Potential
            potential = Potential(self.root, round_number, self.protocol.potential_seed, policy, parent)
            potential.prepare(directory, groups)
            scheduler.potential = potential
        view_path = directory / "development_reader.json"
        if not view_path.exists():
            target = condition(policy, parent, self.runtime) if self.v4 else discovery[0]["condition"]
            reader = self.store.reader("integration", round_number, target=target)
            if self.v4 and round_number > 1:
                previous = read(self.root / f"round_{round_number - 1}" / "profile_next.json")
                if "hgi_history" in previous:
                    reader["hgi_history"] = previous["hgi_history"]
            freeze(view_path, reader)
        view = read(view_path)
        # The same code-only parent control serves every group for this task.
        controls = {}
        locks = {task: threading.Lock() for task in TASKS}
        pending_controls = {}
        control_lock = threading.Lock()

        def matched_parent(group, route, discovery_rows):
            if scheduler:
                # Share each parent arm across groups and waves. The lock protects only
                # submission, so independent layouts of one task can run concurrently.
                mixed = route == "code_policy"
                sources = {tuple(row["case"]): row for row in discovery_rows} if mixed else {}
                pending = []
                for case in group["cases"]:
                    k = tuple(case)
                    row = sources.get(k)
                    if row and row.get("valid") is True and row["condition"] == dict(
                            condition(policy, parent, self.runtime), start_mode=self.start_modes[k]):
                        pending.append((row, None))
                        continue
                    key = k if mixed else ("code", *case)
                    stage = "mixed_control" if mixed else "parent_control"
                    with control_lock:
                        if key not in pending_controls:
                            pending_controls[key] = collectors.submit(
                                self.collect, f"r{round_number}/{stage}/{digest(key)}", [case],
                                policy, parent, "control", round_number, route=route)
                        future = pending_controls[key]
                    pending.append((None, future))
                return [row if future is None else future.result()[0] for row, future in pending]
            if route == "code_policy":
                if not self.v4:
                    return discovery_rows
                sources = {tuple(row["case"]): row for row in discovery_rows}
                result = []
                for case in group["cases"]:
                    key = tuple(case)
                    row = sources.get(key)
                    expected = dict(condition(policy, parent, self.runtime), start_mode=self.start_modes[key])
                    if row and row["condition"] == expected and row.get("valid") is True:
                        result.append(row)
                        continue
                    with locks[key[:2]]:
                        if key not in controls:
                            controls[key] = self.collect(f"r{round_number}/mixed_control/{digest(key)}", [case],
                                policy, parent, "control", round_number, route=route, executor=collectors)
                        result.extend(controls[key])
                return result
            rows = []
            for item in group["scope"]:
                task = tuple(item)
                with locks[task]:
                    if task not in controls:
                        keys = [k for k in group["cases"] if k[:2] == item]
                        controls[task] = self.collect(f"r{round_number}/parent_control/{digest(item)}", keys,
                                                      policy, parent, "control", round_number, route=route, executor=collectors)
                    rows.extend(controls[task])
            return rows

        # The pipeline has one writer per group. No current-round results from
        # other groups are inputs to proposals, grading or route selection.
        feedback_by_route, behaviors = {}, {}
        if self.v4:
            from ..v4.review import history, review_wave, save_pool
            if self.v41:
                from ..v41.review import review_wave
                if self.v42 and self.protocol.active("B"):
                    from ..v42.review import review_wave

        def develop_group(group, wave, batch):
            old = [r for r in discovery if r["case"] in group["cases"]]
            def parents(keys, arm):
                return matched_parent(dict(group, cases=keys), arm, old)
            routes = scheduler.routes(group, wave, feedback_by_route, lambda keys: parents(keys, "code")) if scheduler else ROUTES
            for route in routes:
                slot = (group["id"], route)
                if wave == 1 and not scheduler and slot not in feedback_by_route:
                    continue
                feedback = feedback_by_route.get(slot)
                if self.v42 and self.protocol.active("B") and feedback and "contribution" in feedback:
                    # Reserve layouts and their outcomes must never become revision examples.
                    record = feedback["contribution"]
                    review = record.get("review", {})
                    feedback = dict(feedback, contribution=dict(record, review={
                        key: review[key] for key in ("grade", "reason", "original_net_rate") if key in review}))
                previous_behavior = behaviors.get(slot)
                prior = history(self.root, round_number, group, route) if self.v4 and not potential else []
                for version in (range(2) if wave is None else [wave % 2]):
                    label = f"r{round_number}/proposal/{group['id']}/{route}/{version}"
                    request = dict(group=group, route=route, version=version, parent=parent,
                                   feedback=feedback, evidence=view, group_episodes=old)
                    if self.v42:
                        request["round"] = round_number
                    if self.v41:
                        from ..v41.references import menu, normalize
                        request["citation_options"] = menu(group, old)
                    if scheduler:
                        scheduler.prepare(request)
                    if prior:
                        request["potential_history"] = prior
                    reusable = self.reusable(group, route, parent, directory) if version == 0 and not prior and not self.v41 else None
                    if potential:
                        reusable = potential.enrich(request)
                    proposal = self.call(label, request, lambda: reusable if reusable is not None else self.backend.propose(request), self.protocol.api_attempts)
                    if scheduler and isinstance(proposal, dict) and "context_blocked" in proposal:
                        freeze(directory / "blocked" / (digest(label)+".json"), proposal)
                        scheduler.closed.add(group["id"])
                        continue
                    try:
                        clean = proposal
                        if self.v41:
                            if self.v42 and self.protocol.active("B"):
                                from ..v42.attribution import task_contract
                                proposal_input, contract = task_contract(proposal)
                            else:
                                proposal_input, contract = proposal, {}
                            clean, audit = normalize(proposal_input, request["citation_options"])
                            freeze(directory / "citations" / (digest(label)+".json"), audit)
                            if clean.get("layer") == "task" and (not audit["expected_behavior"]
                                    or not clean.get("changes",{}).get("guidance")
                                    or all(op=="reobserve" for op in audit["expected_behavior"])
                                    or clean.get("changes",{}).get("skills_code")
                                    or clean.get("changes",{}).get("parameters")):
                                raise ValueError("Task proposals require prompt-only guidance and expected_behavior before simulation")
                        def check_proposal():
                            return validate_patch(clean, group, route, version, v4=self.v4,
                                perception=self.v42 and self.protocol.features()["perception"] == "advisory",
                                **self.backend.parent_skills(parent))
                        # The sandbox's measured process memory varies across restarts.
                        # Bind the original successful test receipt to the full input.
                        if self.v42:
                            patch = self.journal.operation(label + "/selftest",
                                dict(parent=parent, proposal=clean, group=group, route=route, version=version),
                                check_proposal)
                        else:
                            patch = check_proposal()
                        if scheduler and (request.get("code_parent") or {}).get("solved") and patch["layer"] not in {"task","control"}:
                            raise ValueError("All Code targets solved. Investigate task selection or control only")
                        if patch.get("layer") == "perception" and patch["changes"]["perception"]["tool"] not in getattr(self.backend, "v42_settings", {}).get("calibrated", []):
                            raise ValueError("Perception tool has no calibration record")
                        if self.v41:
                            from ..v41.attribution import attach
                            patch.update(contract)
                            attach(patch, audit)
                    except (ValueError, SyntaxError, TypeError, KeyError, AttributeError) as exc:
                        feedback = dict(kind="selftest", error=str(exc), proposal=proposal)
                        feedback_by_route[slot] = feedback
                        freeze(directory / "blocked" / (digest(label) + ".json"), feedback)
                        continue
                    rejected = potential.reject(group, route, patch) if potential else []
                    if rejected:
                        rejection = dict(kind="repeated_failure", previous=rejected, proposal=proposal,
                                         error="Change the failed trigger or implementation before validation")
                        freeze(directory / "blocked" / (digest(label) + ".json"), rejection)
                        feedback_by_route[slot] = rejection
                        continue
                    behavior = digest({key: patch[key] for key in ("changes", "trigger", "dependencies", "replaces", "capability_route")})
                    if behavior == previous_behavior:
                        freeze(directory / "blocked" / (digest(label) + ".json"),
                               dict(kind="duplicate_behavior", reason="revision made no executable change; no repeated simulation"))
                        break
                    previous_behavior = behavior
                    behaviors[slot] = behavior
                    try:
                        harness = self.backend.materialize(parent, [patch], directory / "harnesses")
                    except ValueError as exc:
                        feedback = dict(kind="integration_selftest", error=str(exc), proposal=proposal)
                        feedback_by_route[slot] = feedback
                        freeze(directory / "blocked" / (digest(label) + ".json"), feedback)
                        continue
                    def evaluate(keys):
                        return self.collect(label + "/development", keys, policy, harness,
                                            "development", round_number, route=route, executor=collectors)
                    if scheduler:
                        def probe(key, spec):
                            return self.collect(label+"/skill_probe", [key], policy, harness, "control",
                                                round_number, route=route, executor=collectors, skill_probe=spec)[0]
                        screening = {"probe":probe} if getattr(self.protocol,"r2_upgrade",False) else {}
                        baseline, rows = scheduler.screen(group, patch, lambda keys: parents(keys, route), evaluate, **screening)
                        if baseline is None:
                            freeze(directory / "screening" / (patch["id"] + ".patch.json"), patch)
                            feedback_by_route[slot] = dict(kind="screening", proposal=proposal, episodes=rows,
                                screen=scheduler.screens[patch["id"]], new_evidence=True)
                            continue
                    else:
                        rows = evaluate(group["cases"])
                        baseline = matched_parent(group, route, old)
                    record = contribution(patch, group, baseline, rows)
                    if scheduler and getattr(self.protocol,"r2_upgrade",False) and patch["layer"]=="skill":
                        record["skill_evaluation"]=scheduler.screens[patch["id"]]["skill_evaluation"]
                    if self.v41:
                        from ..v41.attribution import add_task_links
                        add_task_links(patch, group, baseline, rows, record)
                    if self.v4:
                        from ..v4.metrics import metrics
                        record["execution_metrics"] = metrics(rows)
                    freeze(directory / "patches" / (patch["id"] + ".json"), patch)
                    patches[patch["id"]], records[patch["id"]], outcomes[patch["id"]] = patch, record, rows
                    if self.v4:
                        batch[patch["id"]] = group, baseline, rows, record
                        feedback_by_route[slot] = dict(kind="development", contribution=record, proposal=proposal,
                                                        episodes=rows, new_evidence=True)
                        continue
                    freeze(directory / "contributions" / (patch["id"] + ".json"), record)
                    if record["tag"] in {"development_supported", "archived"}:
                        break
                    feedback = dict(kind="development", contribution=record, proposal=proposal,
                                    episodes=rows, new_evidence=True)
        def finish_batch(batch):
            if scheduler:
                scheduler.finish_wave(batch)
            for pid, (group, _, _, record) in batch.items():
                if record["tag"] in {"development_supported", "technical_blocked"}:
                    feedback_by_route.pop((group["id"], patches[pid]["capability_route"]), None)

        pipelined = self.v42 and self.protocol.pipelined
        limit = self.protocol.max_concurrency
        if pipelined:
            config = getattr(self.backend, "config", {})
            if config.get("collector_ports"):
                limit = min(limit, len(config["collector_ports"]) * config.get("collectors_per_port", 1))

        # Keep group coordinators separate from the pool that runs actual episodes.
        with ThreadPoolExecutor(max_workers=limit) as collectors:
            with ThreadPoolExecutor(max_workers=min(self.protocol.max_concurrency, max(1, len(groups)))) as pool:
                if not self.v4:
                    list(pool.map(lambda g: develop_group(g, None, {}), groups))
                else:
                    from ..v41.pipeline import overlap_prepare
                    budget, used = self.protocol.retest_budget, 0
                    if pipelined:
                        from ..v42.pipeline import HarnessPipeline
                        pipeline = HarnessPipeline(directory, collectors, limit)

                        def advance(group, wave):
                            ready = {}
                            develop_group(group, wave, ready)
                            cost = 0
                            if ready:
                                cost = review_wave(self, round_number, directory, wave, ready,
                                                   budget, pipeline=pipeline)
                                finish_batch(ready)
                            return cost, tuple(ready), group["id"] in scheduler.closed

                        # Prewarm only immutable Discovery and replay data, once.
                        with overlap_prepare(self, discovery, directory, policy):
                            used = pipeline.run(pool, groups, advance)
                    else:
                        from contextlib import nullcontext
                        for wave in range(4 if scheduler else 2):
                            batch = {}
                            with overlap_prepare(self, discovery, directory, policy) if wave == 1 else nullcontext():
                                list(pool.map(lambda g: develop_group(g, wave, batch), groups))
                            available = None if budget is None else budget - used
                            if wave == 0 and not self.v41:
                                # Legacy V4 reserves a quarter of its blocks for revisions.
                                available = budget - (budget // 16) * 4
                            used += review_wave(self, round_number, directory, wave, batch, available)
                            finish_batch(batch)
                    persist = potential.save if potential else save_pool
                    pool_size = persist(self.root, round_number, directory, groups, patches, records)
                    reviews = [records[pid]["review"] for pid in sorted(records)]
                    freeze(directory / "retests" / "summary.json", dict(budget=budget, executions=used,
                           pairs=used // 2, pool_size=pool_size,
                           **(dict(mode="all_eligible",
                                   repeat_pairs=sum(r["pairs"] - r["original_cases"] for r in reviews),
                                   layout_pairs=used // 2 - sum(r["pairs"] - r["original_cases"] for r in reviews))
                              if budget is None else {}),
                           costs={key: sum(r["retest_costs"].get(key, 0) for r in reviews)
                                  for key in ("api_calls", "input_tokens", "output_tokens", "seconds")},
                           reviewed_repairs=len({tuple(k) for r in reviews for k in r["repairs"]
                                                 if r["tag"] in {"development_supported", "diagnosis_pending"}}),
                           deferred_blocks=sum(len(r["deferred"]) for r in reviews)))
        if scheduler:
            controls = {key: arm.result() for key, arm in pending_controls.items()}
            self.screened_executions = scheduler.save(discovery, controls, patches, records, outcomes)
        freeze(directory / "parent_controls.json", dict(count=sum(map(len, controls.values())),
               events=sorted(r["event_id"] for arm in controls.values() for r in arm)))
        return tuple(dict(sorted(values.items())) for values in (patches, records, outcomes))

    def reusable(self, group, route, parent, directory):
        """Historical proposals are hypotheses; every reuse still gets a full current group execution."""
        from .patches import REQUIRED, V4_REQUIRED
        for path in sorted(self.root.glob("round_*/patches/*.json"), reverse=self.v4):
            if directory in path.parents:
                continue
            candidate = read(path)
            prior_record = read(path.parent.parent / "contributions" / path.name)
            if prior_record["tag"] not in {"development_supported", "diagnosis_pending"}:
                continue
            if prior_record["tag"] == "diagnosis_pending" and not self.review_repairs(prior_record):
                continue
            if candidate["scope"] != group["scope"] or candidate["capability_route"] != route:
                continue
            source_groups = read(path.parent.parent / "groups.json")
            source_group = next(g for g in source_groups if g["id"] == candidate["group_id"])
            if source_group["mechanism_key"] != group["mechanism_key"]:
                continue
            proposal = {key: candidate[key] for key in (V4_REQUIRED if self.v4 else REQUIRED)}
            proposal["evidence_refs"] = group["evidence_refs"]
            try:
                validate_patch(proposal, group, route, 0, v4=self.v4, **self.backend.parent_skills(parent))
            except (ValueError, TypeError, KeyError, AttributeError):
                continue
            return proposal
        return None

    @staticmethod
    def review_repairs(record):
        return record["review"]["repairs"] if "review" in record else record["repaired"]

    @staticmethod
    def can_explore(record):
        review = record.get("review", {})
        if "grade" in review:
            wins = review["reliable_wins"] if "reliable_wins" in review else review["target_wins"]
            return review["grade"] == "C" and bool(wins) and review["scope_verified"]
        return bool(Engine.review_repairs(record))

    @staticmethod
    def reserve_bridge(selected, records, budget):
        """Reserve unique cases before optional pair checks, preserving the agent's execution order."""
        def priority(p):
            row = records[p["id"]]
            return (-len(Engine.review_repairs(row)) / row["n"], len(row["losses"]) / row["n"],
                    -len(row["behavior_change_refs"]) / row["n"], -len(p["scope"]), p["id"])
        needed, deferred = set(), []
        for patch in sorted((p for p in selected if p["capability_route"] == "code"), key=priority):
            union = needed.union(map(tuple, patch["cases"]))
            if len(union) <= budget:
                needed = union
            else:
                deferred.append(patch["id"])
        return [p for p in selected if p["id"] not in deferred], deferred, len(needed)

    def integrate(self, round_number, directory, patches, records, outcomes, discovery, policy, parent):
        eligible = {key: p for key, p in patches.items() if records[key]["tag"] == "development_supported" or
                    (records[key]["tag"] == "diagnosis_pending" and self.can_explore(records[key]))}
        if not eligible:
            return parent, [], [], 0
        target = condition(policy, parent, self.runtime) if self.v4 else discovery[0]["condition"]
        if not (directory / "profile_merge.json").exists():
            freeze(directory / "profile_merge.json", self.store.profile("integration", round_number, target))
        if not (directory / "merge_reader.json").exists():
            freeze(directory / "merge_reader.json", self.store.reader("integration", round_number, target=target))
        profile = read(directory / "profile_merge.json")
        interactions, checked, k_used = [], set(), 0
        feedback = None
        for index in range(self.protocol.merge_calls):
            request = dict(parent=parent, patches=list(eligible.values()), contributions=records,
                           interactions=interactions, profile=profile,
                           evidence=read(directory / "merge_reader.json"),
                           calls_left=self.protocol.merge_calls - index,
                           remaining_K=self.protocol.interaction_budget - k_used, feedback=feedback)
            if self.v42:
                request["round"] = round_number
            plan = self.call(f"r{round_number}/merge/{index}", request,
                             lambda: self.backend.merge(request), self.protocol.api_attempts)
            if isinstance(plan, dict) and set(plan) == {"evidence_queries"}:
                queries = plan["evidence_queries"]
                if index + 1 >= self.protocol.merge_calls or not isinstance(queries, list) or len(queries) > 4:
                    feedback = {"error": "Evidence queries exceeded the frozen integration call/query budget"}
                    continue
                answers = []
                for query in queries:
                    if not isinstance(query, dict) or set(query) - {"task", "cursor", "limit", "contribution_id", "event_id"}:
                        answers.append({"error": "unsupported evidence query"})
                        continue
                    if (type(query.get("limit", 8)) is not int or query.get("limit", 8) < 1 or
                            type(query.get("cursor", 0)) is not int or query.get("cursor", 0) < 0 or
                            ("task" in query and query["task"] not in [list(t) for t in TASKS]) or
                            ("contribution_id" in query and not isinstance(query["contribution_id"], str))):
                        answers.append({"error": "invalid query values"})
                        continue
                    if len(set(query) & {"task", "contribution_id", "event_id"}) > 1:
                        answers.append({"error": "choose only one evidence target"})
                    elif "event_id" in query:
                        answers.append(self.store.detail(query["event_id"], round_number, target=target,
                            cursor=query.get("cursor", 0), limit=min(20, query.get("limit", 8))))
                    elif "contribution_id" in query:
                        answers.append(records.get(query["contribution_id"], {"error": "unknown contribution"}))
                    else:
                        answers.append(self.store.reader("integration", round_number, target=target,
                            task=query.get("task"), cursor=query.get("cursor", 0), limit=min(20, query.get("limit", 8))))
                answer_path = directory / f"reader_answers_{index}.json"
                if not answer_path.exists():
                    freeze(answer_path, answers)
                feedback = {"evidence_answers": read(answer_path)}
                continue
            try:
                selected = self.validate_merge(plan, eligible, records)
            except ValueError as exc:
                feedback = dict(error=str(exc))
                continue
            if self.v42:
                from ..v42.integration import integrate
                return integrate(self, round_number, directory, plan, selected, records, outcomes,
                                 discovery, policy, parent)
            selected, deferred, reserved = self.reserve_bridge(selected, records,
                                                                 self.protocol.interaction_budget - k_used)
            prior_checks = len(interactions)
            risks = interaction_risks(selected, interactions)
            if any(r["technical_conflict"] for r in risks):
                feedback = dict(technical_conflicts=[r for r in risks if r["technical_conflict"]],
                                action="choose compatible alternatives")
                continue
            for risk in risks:
                pair = tuple(risk["patches"])
                if pair in checked:
                    continue
                a, b = (eligible[p] for p in pair)
                common = set(map(tuple, a["cases"])) & set(map(tuple, b["cases"]))
                keys = sorted(common)
                subset = lambda values: [r for r in values if tuple(r["case"]) in common]
                single = {p["id"]: subset(outcomes[p["id"]]) for p in (a, b)}
                changed_route = [p for p in (a, b) if any(r["condition"]["route"] != "code_policy" for r in single[p["id"]])]
                check_cost = len(keys) * (1 + len(changed_route))
                # A full frozen common task group is required; never cherry-pick one favorable case.
                if not keys or check_cost > self.protocol.interaction_budget - k_used - reserved:
                    continue
                freeze(directory / "interaction_plans" / (digest(pair) + ".json"), dict(patches=list(pair), cases=keys,
                    cost=check_cost, route_rechecks=[p["id"] for p in changed_route]))
                for patch in changed_route:
                    treatment = self.backend.materialize(parent, [patch], directory / "harnesses")
                    single[patch["id"]] = self.collect(f"r{round_number}/interaction/{digest(pair)}/{patch['id']}",
                        keys, policy, treatment, "interaction", round_number)
                combined = self.backend.materialize(parent, [a, b], directory / "harnesses")
                rows = self.collect(f"r{round_number}/interaction/{digest(pair)}", keys, policy, combined, "interaction", round_number)
                record = interaction_record(a, b, subset(discovery), single[a["id"]], single[b["id"]], rows, keys)
                freeze(directory / "interactions" / (digest(pair) + ".json"), record)
                interactions.append(record); checked.add(pair); k_used += check_cost
            unresolved = [r for r in risks if tuple(r["patches"]) not in checked]
            # Technical failures in a tested combination cannot be waived by the merger.
            selected_ids = {p["id"] for p in selected}
            critical = [r for r in interactions if r["technical_issues"] and set(r["patches"]) <= selected_ids]
            if critical:
                feedback = dict(technical_conflicts=critical, action="choose compatible alternatives")
                continue
            if len(interactions) > prior_checks and index + 1 < self.protocol.merge_calls:
                feedback = dict(interactions=interactions, unresolved=unresolved, action="freeze final selection with observed losses disclosed")
                continue
            harness = self.backend.materialize(parent, selected, directory / "harnesses") if selected else parent
            freeze(directory / "merge.json", dict(plan=plan, selected=[p["id"] for p in selected],
                                                   harness=harness, unresolved=unresolved, K_used=k_used,
                                                   bridge_reserved=reserved, deferred_by_budget=deferred))
            return harness, selected, interactions, k_used
        freeze(directory / "merge_fallback.json", dict(reason="no_valid_bounded_merge", feedback=feedback, K_used=k_used))
        return parent, [], interactions, k_used

    @staticmethod
    def validate_merge(plan, eligible, records):
        required = {"selected", "excluded", "reasons", "exploratory", "rollback", "deferred"}
        if not isinstance(plan, dict) or set(plan) != required:
            raise ValueError("Merger must return a structured selection, not arbitrary code or pass/fail claims")
        ids = plan["selected"]
        if (not all(isinstance(plan[k], list) and all(isinstance(x, str) for x in plan[k])
                    for k in ("selected", "excluded")) or not isinstance(plan["reasons"], dict)
                or not isinstance(plan["exploratory"], dict)):
            raise ValueError("Invalid merge decision types")
        if len(set(ids)) != len(ids) or not set(ids) <= set(eligible):
            raise ValueError("Unknown or duplicate selected patch")
        if set(ids) & set(plan["excluded"]) or set(ids) | set(plan["excluded"]) != set(eligible):
            raise ValueError("Merger must account for every eligible patch")
        for key in ids:
            if not plan["reasons"].get(key):
                raise ValueError("Every selected patch needs a contribution-based reason")
            if records[key]["tag"] == "diagnosis_pending":
                if records[key].get("review", {}).get("grade") == "C":
                    risk = plan["exploratory"].get(key)
                    if not isinstance(risk,dict) or not all(isinstance(risk.get(k),str) and risk[k].strip()
                            for k in ("gain","losses","scope","rollback")):
                        raise ValueError("C requires gain, losses, scope and rollback")
                if not Engine.can_explore(records[key]) or not plan["exploratory"].get(key):
                    raise ValueError("Exploration requires actual repairs and an explicit observed-loss justification")
        if not plan["rollback"]:
            raise ValueError("Missing rollback plan")
        return [eligible[key] for key in ids]

    def run(self):
        with self.journal.owner():
            if self.parent_import is not None:
                from ..v42.continuation import install
                install(self, self.parent_import)
            self.backend.preflight(self.binding)
            policy, harness = self.initial_policy, self.initial_harness
            best = harness
            reports = [[*task, initial, self.protocol.seed] for task in TASKS for initial in range(10, 20)]
            previous = None
            if self.protocol.report_baseline:
                previous = snapshot(self.collect("baseline_hybrid", reports, policy, harness, "report", 0))
                freeze(self.root / "baseline_report_behavior.json", previous)
            summaries = []
            for round_number in range(self.first_round, self.protocol.rounds + 1):
                directory = self.root / f"round_{round_number}"
                if (directory / "complete.json").exists():
                    if self.v42:
                        from ..v42.release import verify_release
                        summary = verify_release(self, round_number, policy, harness)
                    else:
                        summary = read(directory / "complete.json")
                        previous = read(directory / "report_behavior.json")
                        best = summary.get("best_harness", harness)
                    policy, harness = summary["policy"], summary["harness"]
                    summaries.append(summary)
                    continue
                if self.v41:
                    import time
                    if not (directory/"start.json").exists():
                        freeze(directory/"start.json",dict(wall=time.time()))
                current = condition(policy, harness, self.runtime)
                freeze(directory / "profile_sampling.json", self.store.profile("sampling", round_number, current))
                history = self.store.history(round_number)
                if getattr(self.protocol, "r2_upgrade", False):
                    from ..v42.routing import profile as routing_profile
                    freeze(directory / "route_prior.json", routing_profile(history, round_number, policy))
                plan = ensure_plan(directory / "sampling.json", round_number, self.protocol, history,
                    priorities=self.store.selection_index(round_number))
                if self.v4:
                    self.start_modes = {tuple(item["key"]): item["start_mode"] for item in plan["cases"]}
                discovery = self.collect(f"r{round_number}/discovery", [r["key"] for r in plan["cases"]],
                                         policy, harness, "discovery", round_number)
                if getattr(self.protocol, "r2_upgrade", False):
                    from ..v42.routing import refresh
                    refresh(directory, round_number, policy, harness, plan, history, discovery)
                if self.v42 and self.protocol.active("C"):
                    from ..v42.development import make_groups as staged_groups
                    groups = staged_groups(discovery, len(plan["cases"]) // len(TASKS), self.protocol.max_group_tasks)
                else:
                    groups = make_groups(discovery, cases_per_task=len(plan["cases"]) // len(TASKS))
                freeze(directory / "groups.json", groups)
                patches, records, outcomes = self.develop(round_number, directory, groups, discovery, policy, harness)
                def merge_branch():
                    return self.integrate(round_number, directory, patches, records,
                                          outcomes, discovery, policy, harness)
                if not self.v41:
                    draft, selected, interactions, k_used = merge_branch()
                links = [link for key in sorted(records) for link in records[key]["repair_links"]]
                freeze(self.store.root / "repairs" / f"{round_number}.json", links)
                if self.v4:
                    partial = [item for key in sorted(records) for item in records[key]["progress_links"]]
                    freeze(self.store.root / "progress" / f"{round_number}.json", partial)
                # Formal records are never passed to the trainer, profiler or model agents.
                training_input = directory / "training_input.json"
                if self.v41:
                    from ..v41.replay import prior_rounds
                    history_ids=prior_rounds(self.root, round_number)
                if self.v41 or not training_input.exists():
                    freeze(training_input, dict(parent_policy=policy, round=round_number,
                           events=[e for e in self.store.events() if e["split"] in {"discovery", "development"}],
                           repair_links=[link for n in range(1, round_number + 1)
                                         for link in read(self.store.root / "repairs" / f"{n}.json")] +
                               ([link for n in range(1, round_number + 1)
                                 for link in read(self.store.root / "progress" / f"{n}.json")] if self.v4 else []),
                           **(dict(replay_history=history_ids,protocol_hash=digest(self.binding)) if self.v41 else {}),
                           recipe=(f"{'v42' if self.v42 else 'v41'}_lora256_512_{v41_steps(self.protocol.replay_mode, getattr(self.backend, 'config', None))}_masked_v1"
                                   if self.v41 else "v4_lora256_512_3000" if self.v4 else "v3_lora256_512_3000")))
                training_request = read(training_input)
                if training_request["parent_policy"] != policy or training_request["round"] != round_number:
                    raise ValueError("Frozen training pool belongs to a different round/policy")
                def train_branch():
                    receipt = self.backend.train(training_request, directory / "training")
                    if self.v42 and getattr(self.backend,"config",{}).get("s1_selection"):
                        from ..v42.selection800 import select
                        receipt = select(self, directory/"training", round_number, receipt)
                    return receipt
                if self.v41:
                    from ..v41.pipeline import execute
                    merge_input=dict(parent=harness,policy=policy,round=round_number,patches=digest(patches),
                                     records=digest(records),outcomes=digest(outcomes),discovery=digest(discovery))
                    merged,training=execute(self,directory,round_number,policy,merge_input,merge_branch,
                                            training_request,train_branch)
                    draft,selected,interactions,k_used=merged
                else:
                    training = self.journal.operation(f"r{round_number}/train", training_request, train_branch)
                    self.backend.verify_training(training)
                new_policy = training["policy"]
                if self.v42:
                    from ..v42.release import finish
                    summary = finish(self, directory, round_number, policy, harness, training, merged,
                                     discovery, groups, patches, records, outcomes, links, partial)
                    summaries.append(summary)
                    policy, harness = new_policy, summary["harness"]
                    continue
                bridge_request = dict(parent=harness, draft=draft, patches=selected, policy=new_policy,
                                      remaining_K=self.protocol.interaction_budget - k_used)
                bridge = self.journal.operation(f"r{round_number}/bridge", bridge_request,
                                               lambda: self.backend.bridge(bridge_request))
                if bridge.get("ok") is not True:
                    draft, selected = harness, []
                # Code-only development -> a mixed deployment is a real route change.
                # Check that handoff under P_new inside K; do not reuse Code-only scores as mixed scores.
                code_patches = [p for p in selected if p["capability_route"] == "code"]
                bridge_keys = sorted({tuple(k) for p in code_patches for k in p["cases"]})
                bridge_note = dict(cases=bridge_keys, remaining_K=self.protocol.interaction_budget - k_used,
                                   comparison="technical_handoff_only", success_gate=False)
                if len(bridge_keys) > self.protocol.interaction_budget - k_used:
                    raise ValueError("Reserved handoff budget violated")
                if bridge_keys:
                    rows = self.collect(f"r{round_number}/policy_bridge", bridge_keys, new_policy, draft, "bridge", round_number)
                    k_used += len(bridge_keys)
                    technical_failure = any(blocked(r) for r in rows)
                    if self.v4:
                        untested = [p["id"] for p in code_patches if not any(
                            p["id"] in a["patches"] for r in rows for a in r.get("actions", []))]
                        if self.v41:
                            from ..v41.attribution import bridge_ok
                            untested = [p["id"] for p in code_patches if not bridge_ok(p,rows)]
                        bridge_note["unverified"] = untested
                        technical_failure |= bool(untested)
                    bridge_note.update(event_refs=[r["event_id"] for r in rows], result="failed" if technical_failure else "valid")
                    if technical_failure:
                        draft, selected = harness, []
                else:
                    bridge_note["result"] = "no_route_change_requires_simulation"
                freeze(directory / "policy_bridge.json", bridge_note)
                # Diagnostic only: independent of the held-out reports and never a policy gate.
                probe_keys = sorted({tuple(x["case"]) for x in links},
                                    key=lambda k: digest([self.protocol.seed, round_number, k]))
                probe_keys = probe_keys[:min(self.protocol.absorption_probes,
                                            self.protocol.interaction_budget - k_used)]
                freeze(directory / "absorption_plan.json", probe_keys)
                probes = self.collect(f"r{round_number}/absorption", probe_keys, new_policy, harness,
                                      "absorption", round_number, mode="standalone") if probe_keys else []
                k_used += len(probes)
                freeze(directory / "absorption.json", dict(n=len(probes), successes=sum(r["success"] for r in probes),
                       references=[r["event_id"] for r in probes], causal_claim=False, performance_gate=False))
                # Freeze identity BEFORE reserving/opening independent outcomes.
                freeze(directory / "final_candidate.json", dict(policy=new_policy, parent=harness,
                    candidate=draft, anchor=self.initial_harness, **({"best": best} if self.v4 else {}), selected=[p["id"] for p in selected]))
                admission = {"accepted": False, "reason": "no_candidate", "n": 0}
                keep = harness
                if draft != harness:
                    keys = reserve(self.ledger, self.experiment, round_number, self.protocol.seed,
                                   excluded=self.backend.historical_confirmation_cases())
                    if self.v4:
                        from ..v4 import release
                        arms, aliases, schedule = release.schedule(keys, self.protocol.seed + round_number,
                            parent=harness, candidate=draft, anchor=self.initial_harness, best=best)
                    else:
                        arms = {"parent": harness, "candidate": draft}
                        if self.initial_harness != harness:
                            arms["anchor"] = self.initial_harness
                        schedule = balanced_schedule(keys, self.protocol.seed + round_number, "anchor" in arms)
                    freeze(directory / "admission_schedule.json", schedule)

                    def compare(item):
                        return {arm: self.collect(f"r{round_number}/admission_{arm}", [item["case"]],
                                                   new_policy, arms[arm], "admission", round_number)[0]
                                for arm in item["order"]}
                    with ThreadPoolExecutor(max_workers=self.protocol.max_concurrency) as pool:
                        comparisons = list(pool.map(compare, schedule))
                    old, candidate, anchor = ([row.get(arm, row["parent"]) for row in comparisons]
                                              for arm in ("parent", "candidate", "anchor"))
                    if self.v4:
                        anchor, incumbent = ([row[aliases[role]] for row in comparisons] for role in ("anchor", "best"))
                        admission = release.decide_release(old, candidate, anchor, incumbent, keys,
                            supported=any((records[p["id"]]["review"]["best_support"] if self.v41 else
                                           records[p["id"]]["tag"] == "development_supported") for p in selected),
                            max_drop_pp=self.protocol.max_drop_pp)
                        admission.update(arms=arms, aliases=aliases, execution_count=len(arms) * len(keys))
                    else:
                        admission = decide(old, candidate, anchor, keys, max_drop_pp=self.protocol.max_drop_pp)
                    freeze(directory / "admission_behavior.json",
                           compare_behavior(snapshot(old), snapshot(candidate), selected))
                    if admission["accepted"]:
                        keep = draft
                promoted = admission.get("best_promoted", admission["accepted"])
                if self.v4:
                    retained = draft if promoted else best
                    freeze(directory / "release.json", dict(policy=new_policy, old_exploration=harness, old_best=best,
                           exploration=keep, best=retained, decision=admission, candidate=draft))
                    best = retained
                else:
                    best = keep
                freeze(directory / "sealed_admission.json", admission)
                standalone = self.collect(f"r{round_number}/report_s1", reports, new_policy, best, "report", round_number, mode="standalone")
                hybrid = self.collect(f"r{round_number}/report_hybrid", reports, new_policy, best, "report", round_number)
                if self.v41:
                    from ..v41.reporting import save
                    save(directory,discovery,standalone,hybrid,round_number,training)
                current_rows = snapshot(hybrid)
                freeze(directory / "report_behavior.json", current_rows)
                released = selected if promoted else []
                comparison = compare_behavior(previous, current_rows, released) if previous is not None else None
                freeze(directory / "report_comparison.json", dict(versus_previous=comparison,
                       arm=summarize_arm(current_rows), deployed=best, frozen_candidate=draft,
                       admitted=promoted, diagnostic_only=True))
                previous = current_rows
                summary = dict(round=round_number, policy=new_policy, harness=keep, discovery_n=len(discovery),
                    discovery_successes=sum(r["success"] for r in discovery), groups=len(groups),
                    candidate_versions=len(patches), development_executions=self.screened_executions + sum(len(r) for r in outcomes.values()),
                    control_executions=read(directory / "parent_controls.json")["count"],
                    K_used=k_used, selected=[p["id"] for p in selected] if admission["accepted"] else [],
                    reports={"s1": [sum(r["success"] for r in standalone), 800],
                             "hybrid": [sum(r["success"] for r in hybrid), 800]}, admission=admission)
                if self.v4:
                    from ..v4.metrics import metrics, report
                    summary.update(best_harness=best, discovery_metrics=metrics(discovery),
                        distinct_direct_repairs=len({tuple(link["case"]) for link in links}),
                        distinct_progress_cases=len({tuple(link["case"]) for link in partial}),
                        admission_executions=admission.get("execution_count", 0))
                    if self.v41:
                        summary["replay_plan_hash"]=digest(read(directory/"training/replay_plan.json"))
                        summary["grades"]=dict(Counter(
                            r["review"]["grade"] for r in records.values()))
                    summary["retests"] = read(directory / "retests" / "summary.json")
                    summary["executions"] = (1600 + len(discovery) + summary["development_executions"] + summary["retests"]["executions"] +
                        summary["control_executions"] + k_used + summary["admission_executions"])
                    if "hgi" in training:
                        summary["hgi"] = {k: v for k, v in training["hgi"].items() if k != "history"}
                        summary["executions"] += training["hgi"]["executions"]
                    freeze(directory / "report_metrics.json", report(standalone, hybrid))
                freeze(directory / "patch_lifecycle.json", {key: dict(state="released" if key in summary["selected"]
                       else "potential" if record["tag"] == "potential" else "archived",
                       **({"promoted_to_best": promoted and key in summary["selected"]} if self.v4 else {}),
                       evidence_tag=record["tag"]) for key, record in records.items()})
                self.store.complete(round_number, discovery, expected=len(plan["cases"]))
                # Only adopted identities cross the formal boundary; formal outcomes do not enter C_next.
                profile = self.store.profile("integration", round_number, condition(new_policy, keep, self.runtime))
                if self.v4:
                    profile.update(schema="capability_profile_v4", best_harness=best)
                    if "hgi" in training:
                        profile["hgi_history"] = training["hgi"]["history"]
                    profile["profile_id"] = digest({k: v for k, v in profile.items() if k != "profile_id"})
                freeze(directory / "profile_next.json", profile)
                freeze(directory / "complete.json", summary)
                summaries.append(summary)
                policy, harness = new_policy, keep
            return summaries
