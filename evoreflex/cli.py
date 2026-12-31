"""Inspect an EvoReflex plan offline or continue a verified LIBERO-PRO release on Linux."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

from .evolve.v3.contracts import TASKS, digest, file_hash, freeze, read
from .evolve.v3.training import training_recipe
from .evolve.v4.hgi import HGI
from .evolve.v41 import validate_resources
from .evolve.v42 import Protocol, claim_live, guard_live, continuation as cont
from .evolve.v42.budget import limit_for
from .evolve.v42.resources import capacity
from .evolve.v42.runtime import runtime_settings
from .evolve.v42.checkpoint import PROTOCOL
from .evolve.adaptation import inheritance, setting
from .evolve.adaptation.sampling import (
    ALLOCATION,
    BATCH,
    INTERVAL,
    ROUND_STEPS,
    feedback,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "configs/experiment.example.json"


def validate_config(config):
    """Check the protocol, capacity and training contract without accessing live assets."""
    try:
        protocol = Protocol(**config["protocol"])
    except TypeError as exc:
        raise ValueError("Unsupported protocol fields. Use the current example config.") from exc
    protocol.validate()
    validate_resources(config, protocol)
    runtime_settings(protocol, config)
    capacity(config, protocol)
    limit_for(config)
    reference = read(ROOT / "configs/collection.json")
    if (
        protocol.rounds not in ROUND_STEPS
        or setting(config, "coverage_sampling") is not True
        or setting(config, "coverage_study")
        or config.get("evaluation_protocol") != PROTOCOL
        or "s1_selection" in config
        or protocol.parallel
        or any(getattr(protocol, k) != v for k, v in reference["protocol"].items())
    ):
        raise ValueError(
            "Expected round 4 or 5 with fixed800 replay and single-pass evaluation"
        )
    if asdict(HGI.parse(config)) != reference["hgi"]:
        raise ValueError("Handoff probe settings differ from the collection profile")
    feedback(setting(config, "retention", []), protocol.rounds)
    recipe = training_recipe(True, config)
    if (
        any(recipe.get(k) != v for k, v in reference["data"].items())
        or recipe["retention_allocation"] != ALLOCATION
        or recipe["steps"] != ROUND_STEPS[protocol.rounds]
        or recipe["batch_size"] != BATCH
        or recipe["save_interval"] != INTERVAL
    ):
        raise ValueError("Training recipe differs from the collection profile")
    # No embedded credentials; environment values can configure renderer/thread limits only.
    forbidden = {"password", "api_key", "token", "secret", "authorization"}

    def walk(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key.lower() in forbidden or (
                    "key" in key.lower() and key.lower().endswith("_key")
                ):
                    raise ValueError(
                        "Use environment variable names, never literal credentials in configuration"
                    )
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, str) and value.startswith("sk-"):
            raise ValueError("Literal credentials are forbidden")

    walk(config)
    for key in (
        "runtime_max_tokens",
        "proposer_max_tokens",
        "agent_timeout_seconds",
        "episode_timeout_seconds",
        "training_timeout_seconds",
    ):
        if key in config and (type(config[key]) is not int or config[key] <= 0):
            raise ValueError("Execution/output limits must be finite positive integers")
    forbidden_env = {config["api_key_env"], config["api_base_env"]}
    if forbidden_env.intersection(config["environment"]):
        raise ValueError("Set API variables outside the experiment configuration")
    return protocol


def describe(config, protocol):
    recipe = training_recipe(True, config)
    return dict(
        experiment_started=False,
        round=protocol.rounds,
        parent_round=protocol.rounds - 1,
        tasks=len(TASKS),
        discovery_cases=protocol.first_discovery,
        training=dict(recipe, retention_allocation="coverage"),
        window_draws=recipe["steps"] * recipe["batch_size"],
        replay_bonus_pp=feedback(setting(config, "retention", []), protocol.rounds),
        max_hgi_continuations=HGI.parse(config).budget,
        resources=capacity(config, protocol),
        evaluation_protocol=PROTOCOL,
        checkpoint_step=recipe["steps"],
        report_cases_per_arm=len(TASKS) * 10,
        live_enabled=config.get("live_enabled") is True,
    )


def prepare(config, previous):
    """Snapshot approved learning evidence and bind the immediate predecessor's artifacts."""
    cfg = dict(config)
    number = validate_config(cfg).rounds
    prev = number - 1
    root = Path(cfg["experiment_root"]).parent
    previous = previous.resolve(strict=True)
    if (
        root.resolve() in (previous, *previous.parents)
        or previous in root.resolve().parents
    ):
        raise ValueError("Use a separate stage outside the previous run")
    folder = previous / f"round_{prev}"
    if (
        not (folder / "complete.json").is_file()
        or not (previous / f"learning/complete/{prev}.json").is_file()
    ):
        raise ValueError(f"Missing complete R{prev} parent evidence")
    cont.verify_round(folder, prev)
    rel = read(folder / "release.json")
    harness = read(previous / "artifacts/harnesses" / (rel["harness"] + ".json"))
    pol = read(previous / "artifacts/policies" / (rel["policy"] + ".json"))
    if (
        digest(pol["files"]) != rel["policy"]
        or not (Path(pol["path"]) / "params").is_dir()
        or file_hash(harness["path"]) != harness["sha256"]
    ):
        raise ValueError("Parent artifacts are not available")
    cfg.update(
        initial_checkpoint=pol["path"],
        initial_harness=harness["path"],
        initial_policy_config=pol["config_name"],
    )
    if root == root.parent or root.resolve() == ROOT or ROOT in root.resolve().parents:
        raise ValueError("Choose a separate stage outside the source checkout")
    if (root / "live.json").is_file():
        existing = read(root / "live.json")
        cfg["continuation_parent"] = existing["continuation_parent"]
    guard_live(cfg, Path(cfg["experiment_root"]) / "run")
    seed = root / "seed"
    for name in sorted(cont.required(prev)):
        freeze(seed / name, read(previous / name))
    for p in sorted((previous / "learning/events").glob("*.json")):
        ev = read(p)
        if (
            not 1 <= ev["round"] <= prev
            or ev["split"] != ev["row"]["source_split"]
            or p.stem != ev["row"]["event_id"]
            or ev["split"] in ("report", "admission")
        ):
            raise ValueError("Invalid learning event")
        freeze(seed / "learning/events" / p.name, ev)
    cfg["continuation_parent"] = dict(
        seed=str(seed),
        index_hash=digest(cont.index(seed, prev)),
        round=prev,
        rng_seed=cfg["protocol"]["seed"],
        policy=rel["policy"],
        harness=rel["harness"],
    )
    proto = validate_config(cfg)
    plan = cont.preview(cfg["continuation_parent"], proto)
    if plan["round"] != number or len(plan["cases"]) != 320:
        raise ValueError("Discovery plan changed")
    inherited = inheritance.pin(folder, root, number)
    guard_live(cfg, Path(cfg["experiment_root"]) / "run")
    freeze(root / "discovery_plan.json", plan)
    freeze(root / "live.json", cfg)
    return dict(
        config=str(root / "live.json"),
        round=number,
        experiment_started=False,
        inherited_modes=inherited["counts"],
        plan_hash=plan["plan_hash"],
    )


def execute(config, protocol, report):
    """Run live services only after validating the frozen seed and explicit deployment opt-in."""
    parent = config.get("continuation_parent")
    number = protocol.rounds
    if not parent or parent["round"] != number - 1:
        raise ValueError("Run prepare first and supply its live.json configuration")
    root = Path(config["experiment_root"])
    output = root / "run"
    guard_live(config, output)
    if report and not (output / f"round_{number}/complete.json").is_file():
        raise ValueError("Report requires the completed target round")
    plan = cont.preview(parent, protocol)
    if digest(plan) != digest(read(root.parent / "discovery_plan.json")):
        raise ValueError("Discovery plan changed after preparation")
    inheritance.for_run(config, Path(parent["seed"]), number)
    for key in ("api_key_env", "api_base_env"):
        if not os.environ.get(config[key]):
            raise ValueError(f"Missing environment variable {config[key]}")
    os.environ.update(config["environment"])
    os.environ.update(
        HF_LEROBOT_HOME=config["dataset_root"],
        HF_HUB_OFFLINE="1",
        WANDB_MODE="disabled",
        EVOREFLEX_INSTRUCTION="bddl",
        CUDA_VISIBLE_DEVICES="",
        PYTHONUNBUFFERED="1",
        EVOREFLEX_INIT_MANIFEST=config["initial_state_inventory"],
        EVOREFLEX_INIT_MANIFEST_SHA256=file_hash(config["initial_state_inventory"]),
    )
    from .evolve.v3.backend import LiveBackend
    from .evolve.v3.engine import Engine

    claim_live(config, output)
    backend = LiveBackend(config, output, protocol)
    try:
        policy = backend.register_policy(
            config["initial_checkpoint"], config_name=config["initial_policy_config"]
        )
        harness = backend.register_harness(config["initial_harness"])
        engine = Engine(
            output,
            protocol,
            backend,
            initial_policy=policy,
            initial_harness=harness,
            ledger=config.get("confirmation_ledger"),
        )
        if report:
            from .evolve.v42.release import run_reports

            return run_reports(engine, number)
        return engine.run()
    finally:
        backend.stop_services()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        nargs="?",
        default="plan",
        choices=["plan", "prepare", "run", "report"],
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=EXAMPLE,
        help="JSON configuration (default: offline example)",
    )
    parser.add_argument(
        "--parent-run", type=Path, help="Previous run directory, used only by prepare"
    )
    args = parser.parse_args(argv)
    if (args.command == "prepare") != bool(args.parent_run):
        parser.error("Supply --parent-run only with prepare, where it is required")
    try:
        config = read(args.config)
        protocol = validate_config(config)
        if args.command == "plan":
            result = describe(config, protocol)
        else:
            if config.get("live_enabled") is not True or sys.platform != "linux":
                parser.error(
                    "Live deployment requires Linux and live_enabled=true in a local configuration"
                )
            os.umask(0o077)
            if args.command == "prepare":
                result = prepare(config, args.parent_run)
            else:
                result = execute(config, protocol, args.command == "report")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
