"""Freeze qualified training segments and enforce the v3 optimizer contract."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from .contracts import digest, file_hash, freeze
from ..adaptation import setting

RECIPE = dict(steps=3000, batch_size=16, vlm_lora_rank=256, expert_lora_rank=512,
              freeze_vision=True, trainable="lora_only", ewc_lambda=5e4, fisher_batches=50,
              warmup_steps=200, peak_lr=2.5e-5, end_lr=2.5e-6, gradient_clip=1.0,
              ema=None, replay_episodes=200, replay_tasks=40, replay_per_task=5,
              per_task_cap=10, min_segment_steps=15, action_chunk_steps=10,
              include_own_successes=False, frame_percent={"discovery": 30, "development": 30, "replay": 40},
              max_new_frame_draws=4)


V4_RECIPE = dict(RECIPE, protocol="evoreflex_v4", save_interval=1000,
                 frame_percent={"discovery": 25, "correction": 30, "development": 15, "replay": 30},
                 correction_weight=2)

from ..v42 import learning as upgrade

V41_BATCH_SIZE = 32


def v41_steps(replay_mode, config=None):
    """Keep the original 3k budget for explicitly selected historical controls."""
    if config and setting(config, "coverage_sampling") and replay_mode == "fixed800":
        from ..adaptation.sampling import round_steps
        steps = round_steps(config["protocol"]["rounds"])
        if setting(config, "train_steps", steps) != steps:
            raise ValueError("Frozen S1 step budget differs from the round")
        return steps
    return 5000 if replay_mode == "fixed800" else V4_RECIPE["steps"]


def training_recipe(v4, config=None):
    from dataclasses import asdict
    from ..v4.hgi import HGI
    from ..v41 import enabled
    recipe = V4_RECIPE
    if enabled(config):
        from ..v41.supervision import RULE
        mode=config["protocol"].get("replay_mode", "fixed800")
        recipe=dict(V4_RECIPE, protocol=config["protocol"]["schema"], steps=v41_steps(mode, config), batch_size=V41_BATCH_SIZE,
                    replay_mode=mode, supervision=RULE,
                    replay_episodes=None if mode=="dynamic" else 200, replay_per_task=None if mode=="dynamic" else 5)
        if mode == "fixed800":
            del recipe["frame_percent"]
            del recipe["max_new_frame_draws"]
            recipe.update(replay_episodes=800, replay_per_task=20,
                          sampling="uniform_without_replacement", sampling_scope="epoch")
    if v4 and upgrade.enabled(config):
        recipe=dict(recipe,supervision=upgrade.RULE,include_own_successes=True,
                    retention_allocation=upgrade.ALLOCATION)
        if setting(config, "coverage_sampling"):
            from ..adaptation.sampling import ALLOCATION
            recipe.update(retention_allocation=ALLOCATION, compact_pi05=True)
    hgi = HGI.parse(config or {})
    if not hgi.enabled:
        return recipe if v4 else RECIPE
    if not v4:
        raise ValueError("V3 does not support HGI")
    return dict(recipe, correction_weight=1, hgi=asdict(hgi),
                correction_mode="handoff_loss", trainable="lora_plus_auxiliary_head"
                if hgi.autonomy_weight else "lora_only")


def select_examples(events, *, repair_links=(), v4=False, config=None):
    """Identical evidence checks and deduplication for the probe and training workers."""
    from evoreflex.logs.schema import read_episodes, load_arrays
    from ..v41 import enabled
    from ..v41 import supervision
    v41 = enabled(config)
    if v41 and not v4:
        raise ValueError("V4.1 supervision requires V4 episode evidence")
    original_cases = supervision.discovery_index(events) if v41 else {}
    candidates = []
    links = {r["event_id"]: r for r in repair_links}
    originals = {e["row"]["event_id"]: e for e in events if e["split"] == "discovery"}
    grouped = defaultdict(list)
    excluded = Counter()
    seen, kept_segments = set(), set()
    for event in sorted(events, key=lambda e: (-e["round"], e["row"]["event_id"])):
        row = event["row"]
        if event["split"] not in {"discovery", "development"}:
            continue  # bridge/interaction are not silently added to the frozen current training pool.
        if row.get("source_split") != event["split"] or row["case"][2] not in range(10):
            raise ValueError("Training source partition mismatch")
        if v41 and not row.get("valid", True):
            excluded["invalid_execution"] += 1
            continue
        if not row["success"] or row.get("skill_errors") or row.get("safety_events"):
            continue
        if not v4 and row.get("finish_source") in {"automatic_recovery", "policy"}:
            excluded[row["finish_source"]] += 1
            continue
        link = None
        original_id = None
        if event["split"] == "development":
            link = links.get(row["event_id"])
            if v41:
                original_id = supervision.original_failure(original_cases, event)
                if link and link["original_id"] != original_id:
                    raise ValueError("Development link differs from the original failure")
                if original_id is None:
                    excluded["no_original_failure"] += 1
                    continue
            elif not link or link["original_id"] not in originals:
                continue
        if link:
            original = originals[link["original_id"]]
            base = original["row"]
            if (original["round"] != event["round"] or base["success"] or base["case"] != row["case"]
                    or base["instruction"] != row["instruction"] or link["instruction"] != row["instruction"]
                    or link["case"] != row["case"] or link["policy"] != row["condition"]["policy"]
                    or base["condition"]["policy"] != link["policy"]
                    or link["patch_id"] not in row.get("triggered_patches", [])):
                raise ValueError("Development example has no matching original failure")
        source = Path(row["episode_file"])
        if file_hash(source) != row["source_hash"]:
            raise ValueError("Raw episode changed before training")
        episodes = list(read_episodes(source.parent))
        if len(episodes) != 1:
            raise ValueError("v3 episode artifact must contain exactly one execution")
        ep = episodes[0]
        if (not ep.success or ep.skill_errors or ep.collision_or_safety_violation
                or ep.stage != ("v4_" if v4 else "v3_") + event["split"] or ep.task_instruction != row["instruction"]
                or ep.policy_version != row["condition"]["policy"]
                or [ep.task_suite, ep.task_id, ep.init_state_index, ep.seed] != row["case"]):
            raise ValueError("Training episode differs from the frozen outcome")
        if v4:
            actual = [e for e in ep.agent_trace if e.get("kind") == "execution_protocol"]
            if (len(actual) != 1 or actual[0].get("start_mode") != row["condition"].get("start_mode")
                    or actual[0].get("route") != row["condition"]["route"]):
                raise ValueError("Training controller identity differs from its raw evidence")
            if link and (base["condition"]["runtime"] != row["condition"]["runtime"]
                         or (row["condition"]["route"] == "code_policy" and
                             base["condition"]["start_mode"] != row["condition"]["start_mode"])):
                raise ValueError("Original failure used incompatible execution conditions")
        if link and not any(e.get("kind") == "patch_activation" and e.get("patch_id") == link["patch_id"]
                            and e.get("patch_hash") == link["patch_hash"] for e in ep.agent_trace):
            raise ValueError("Development activation is missing its registered patch identity")
        from .observations import summarize
        evidence = summarize(ep.agent_trace, True, row["event_id"])
        if not v4 and evidence["finish_source"] != "code":
            excluded["missing_code_completion"] += 1
            continue
        if link:
            proof = "progress_eligible" if v4 and link.get("kind") == "progress" else "credit_eligible"
            prompt=set()
            if v4 and link.get("witness")=="prompt_adoption":
                from ..v41.attribution import evidence_indices
                prompt=set(evidence_indices(evidence,link["patch_id"]))
            supported = [a for a in evidence["actions"] if a.get(proof)
                         and (link["patch_id"] in a["patches"] or a["index"] in prompt)
                         and a["index"] in link.get("tool_indices", [])]
            if not supported:
                raise ValueError("Development success lacks a credited executed patch override")
        adaptive = v41 and upgrade.enabled(config)
        autonomous = (adaptive and event["split"]=="discovery"
                      and actual[0]["start_mode"]=="s1_first" and not ep.vlm_calls)
        if (event["split"] == "discovery" or v41) and not ep.interventions and not autonomous:
            if v41:
                excluded["no_intervention"] += 1
            continue  # Preserve include_own_successes=False.
        arrays_path = source.parent / "arrays" / (ep.episode_id + ".npz")
        arrays = load_arrays(source.parent, ep.episode_id)
        # Sampling multiplicity is controlled once, by the frame schedule after quality selection.
        pool = event["split"]
        if v4:
            from ..v4.supervision import segments as verified_segments
            if row.get("arrays_hash") != file_hash(arrays_path):
                raise ValueError("Training arrays changed after collection")
            required = [a["index"] for a in supported] if link else []
            if v41:
                segments, audit = supervision.segments(
                    ep, arrays, mode=actual[0]["start_mode"], discovery=pool == "discovery", required=required, adaptive=adaptive)
                if not segments:
                    excluded["no_continuous_supervision"] += 1
                    continue
            else:
                segments, audit = verified_segments(ep, arrays, required=required)
            if pool == "discovery" and audit["corrected"]:
                pool = "correction"
        else:
            raise ValueError("EvoReflex requires verified supervision")
        if link and not any(s["start"] < a["end"] and a["start"] < s["end"]
                            for a in supported for s in segments):
            excluded["credited_action_not_sampled"] += 1
            continue
        # A trajectory key depends on actual synchronized observations/actions, not a candidate label.
        import hashlib
        trajectory = hashlib.sha256()
        for name in ("image", "wrist_image", "state", "action"):
            trajectory.update(arrays[name].tobytes())
        trajectory_id = trajectory.hexdigest()
        if not segments:
            continue
        if v4:
            for seg in segments:
                key = hashlib.sha256()
                for name in ("image", "wrist_image", "state", "action"):
                    key.update(arrays[name][seg["start"]:seg["end"]].tobytes())
                seg["segment_hash"] = key.hexdigest()
        candidates.append(dict(event_id=row["event_id"], case=row["case"],
            source=str(source), source_hash=row["source_hash"], arrays=str(arrays_path),
            arrays_hash=file_hash(arrays_path), trajectory_id=trajectory_id, episode_id=ep.episode_id,
            instruction=ep.task_instruction, split=pool, segments=segments, evidence=audit,
            repair_link=link, round=event["round"],
            **(dict(steps=ep.num_steps, policy=ep.policy_version,
                    budget=actual[0].get("action_budget"),
                    **({"recovery_start":actual[0]["native_budget"]}
                       if actual[0].get("recovery_started") else {})) if v4 else {}),
            **(dict(original_failure_id=original_id, admission="linked" if link else
                    "verified_demo" if original_id else "masked_success") if v41 else {})))

    selected_cases = set()
    if v41:
        candidates.sort(key=supervision.rank)
    for example in candidates:
        case_id = (example["round"], tuple(example["case"]))
        if example["trajectory_id"] in seen or (v41 and case_id in selected_cases):
            if v41:
                excluded["duplicate_trajectory_or_case"] += 1
            continue
        if v4:
            segments, audit, link = example["segments"], example["evidence"], example["repair_link"]
            # Repeated candidates can share a prefix even when their endings differ.
            # Keep each identical synchronized interval only once.
            unique = [s for s in segments if s["segment_hash"] not in kept_segments]
            if not unique or (link and not any(set(s["tools"]) & set(link["tool_indices"]) for s in unique)):
                excluded["duplicate_segment"] += 1
                continue
            example["segments"] = unique
            kept = {str(index) for s in unique for index in s["tools"]}
            audit["witnesses"] = {key: value for key, value in audit["witnesses"].items() if key in kept}
            audit["masked"] = example["steps"] - sum(s["realized_frames"] for s in unique)
            audit["operations"] = dict(Counter(v["operation"] for v in audit["witnesses"].values()))
            audit["corrected"] = any((v["deviation"] or {}).get("source") == "policy"
                                     for v in audit["witnesses"].values())
            if example["split"] == "correction" and not audit["corrected"]:
                example["split"] = "discovery"
            kept_segments.update(s["segment_hash"] for s in unique)
        seen.add(example["trajectory_id"])
        selected_cases.add(case_id)
        grouped[tuple(example["case"][:2])].append(example)
    selected = []
    for task in sorted(grouped):
        if v41 and config["protocol"].get("replay_mode", "fixed800") == "fixed800":
            # One ranked list per task, with no reserved positions for any source.
            pools = [grouped[task]]
        else:
            pools = [[row for row in grouped[task] if row["split"] == source]
                     for source in (("development", "correction", "discovery") if v4 else ("development", "discovery"))]
        if v4:
            for pool in pools:
                # Keep a first pass over distinct initial conditions before repeats.
                first = {}
                for row in pool:
                    first.setdefault(row["case"][2], row["event_id"])
                pool.sort(key=lambda row: row["event_id"] != first[row["case"][2]])
        ranked = [pool[i] for i in range(max(map(len, pools))) for pool in pools if i < len(pool)]
        if v41 and setting(config, "coverage_sampling") and not setting(config, "coverage_study"):
            from ..adaptation.integration import retain
            selected.extend(retain(ranked, config["protocol"]["rounds"], RECIPE["per_task_cap"]))
        else:
            selected.extend(ranked[:RECIPE["per_task_cap"]])
    if not selected:
        raise ValueError("No qualified new trajectories; refusing replay-only training")
    if v41 and upgrade.enabled(config):
        upgrade.mark(selected, events)
    return selected, excluded


def freeze_dataset(events, replay, destination, *, repair_links=(), v4=False, config=None, replay_plan=None):
    """Qualified raw segments only; no formal outcome or whole failed episode labels."""
    recipe = training_recipe(v4, config)
    selected, excluded = select_examples(events, repair_links=repair_links, v4=v4, config=config)
    count=200
    if recipe.get("replay_mode"):
        from ..v41.replay import capacity
        if not replay_plan or replay_plan["selection_hash"]!=digest(selected):
            raise ValueError("Replay not bound to frozen supervision")
        count=len(replay_plan["episodes"])
        uniform = recipe["replay_mode"] == "fixed800"
        starts, demand = capacity([s for r in selected for s in r["segments"]],
                                  draws=recipe["steps"] * recipe["batch_size"], uniform=uniform)
        if (count<200 or count%40 or replay_plan["demand"]!=demand
                or replay_plan["evolution_starts"] != starts
                or replay_plan["dynamic"] != (recipe["replay_mode"] == "dynamic")
                or (not replay_plan["dynamic"] and count != recipe["replay_episodes"])
                or replay_plan["ids"] != [r["uid"] for r in replay_plan["episodes"]]
                or set(replay_plan["ids"]).intersection(r["uid"] for r in replay_plan["holdout"])
                or (recipe["replay_mode"]=="dynamic" and replay_plan["capacity"]<demand)
                or len(set(replay_plan["ids"]))!=count or
                [(r["task"],r["sha256"]) for r in replay]!=[(r["task_index"],r["sha256"]) for r in replay_plan["episodes"]]):
            raise ValueError("Replay quota or source mismatch")
    if len(replay) != count or len({r["task"] for r in replay}) != 40:
        raise ValueError("Replay must cover all 40 tasks at the frozen quota")
    if any(sum(r["task"] == task for r in replay) != count//40 for task in {r["task"] for r in replay}):
        raise ValueError("Replay task allocation mismatch")
    for row in replay:
        if file_hash(row["path"]) != row["sha256"]:
            raise ValueError("Replay changed before freezing")
    phase_frames = Counter()
    for row in selected:
        for seg in row["segments"]:
            phase_frames[seg.get("source", row["split"]) + "/" + seg["phase"]] += seg["realized_frames"]
    manifest = dict(recipe=recipe, selected=selected, replay=replay, excluded_by_evidence=dict(excluded),
                    effective_frames_by_source_and_phase=dict(phase_frames),
                    effective_new_frames=sum(s["realized_frames"] for r in selected for s in r["segments"]),
                    event_snapshot=digest(events), selected_trajectories=len(selected),
                    selected_cases=len({tuple(r["case"]) for r in selected}))
    if v4:
        manifest.update(trajectories_by_round=dict(Counter(str(x["round"]) for x in selected)),
                        unique_trajectories_by_source=dict(Counter(x["split"] for x in selected)),
                        recovery_frames=sum(hi-lo for x in selected for s in x["segments"] for lo, hi in s["core"]))
    if recipe.get("supervision"):
        from ..v41.supervision import summary
        manifest["supervision"] = {
            "discovery": summary([x for x in selected if x["split"] != "development"]),
            "development": summary([x for x in selected if x["split"] == "development"]),
            "admissions": dict(Counter(x["admission"] for x in selected)),
        }
    if replay_plan is not None:
        manifest["replay_plan_hash"]=digest(replay_plan)
    manifest["manifest_hash"] = digest(manifest)
    freeze(destination, manifest)
    return manifest


def verify_training(receipt, *, v4=False, config=None):
    recipe = training_recipe(v4, config)
    if receipt.get("recipe") != recipe or receipt.get("completed_steps") != recipe["steps"]:
        raise ValueError("Training receipt differs from frozen v3 recipe or V4 contract")
    if recipe.get("replay_mode"):
        draws=receipt["frame_draws"]["train"]
        if recipe["replay_mode"] == "fixed800":
            from ..v4.schedule import BALANCED_ALLOCATION, verify_uniform_plan
            for key, steps in (("train", recipe["steps"]), ("fisher", recipe["fisher_batches"])):
                plan = receipt["frame_draws"][key]
                allocation = plan.get("source_allocation")
                retention = recipe.get("supervision")==upgrade.RULE and key=="train"
                if retention and setting(config, "coverage_sampling"):
                    from ..adaptation.integration import verify
                    verify(plan, config)
                    continue
                if retention != (allocation==upgrade.ALLOCATION):
                    raise ValueError("Incompatible retention schedule")
                if retention:
                    upgrade.verify(plan,steps * recipe["batch_size"],recipe)
                    continue
                if allocation is not None and (key != "train" or recipe["protocol"] != "evoreflex_v4_2"
                                               or allocation != BALANCED_ALLOCATION):
                    raise ValueError("Unexpected source allocation for this sampling stage")
                verify_uniform_plan(plan, steps * recipe["batch_size"], recipe)
                if plan["source_starts"] != draws["source_starts"]:
                    raise ValueError("Fisher and training window pools differ")
        elif (sum(draws["draws"].values()) != recipe["steps"] * recipe["batch_size"]
                or draws["max_new_repeats"] > recipe["max_new_frame_draws"]
                or draws["draws"]["replay"] < recipe["steps"] * recipe["batch_size"] * recipe["frame_percent"]["replay"] // 100
                or (recipe["replay_mode"]=="dynamic"
                and draws["details"]["replay"]["unique_used"]!=draws["draws"]["replay"])):
            raise ValueError("Invalid V4.1 training distribution")
    if "hgi" in recipe:
        hgi, spec = receipt.get("hgi", {}), recipe["hgi"]
        if (hgi.get("settings") != spec or not hgi.get("summary_hash") or not hgi.get("weight_hash")
                or hgi["executions"] != hgi["labels"] * spec["trials"]
                or hgi["head_updates"] != (min(recipe["steps"], hgi["labels"] * spec["head_epochs"])
                                            if spec["autonomy_weight"] else 0)
                or bool(hgi["head_updates"]) != bool(hgi.get("head_hash"))):
            raise ValueError("Invalid HGI training receipt")
    audit = receipt.get("audit", {})
    required = {"lora_only", "vision_frozen", "ranks_verified", "checkpoint_loadable", "normalization_verified"}
    if any(audit.get(key) is not True for key in required):
        raise ValueError("Checkpoint/rank/freeze/normalization audit incomplete")
    if not receipt.get("policy") or not receipt.get("manifest_hash"):
        raise ValueError("Missing training data or checkpoint identity")
    return receipt["policy"]
