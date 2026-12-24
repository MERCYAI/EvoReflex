"""Round-invariant local release and independently replayable reports."""

from dataclasses import dataclass
from pathlib import Path

from ..v41 import Protocol as Base

SCHEMA = "evoreflex_v4_2"


@dataclass(frozen=True)
class Protocol(Base):
    schema: str = SCHEMA
    variant: str = "F"
    max_group_tasks: int = 3
    perception_mode: str = "shadow"
    local_recovery: bool = False
    release_mode: str = "local_v1"
    harness_schedule: str = "pipeline_arms"
    potential_mode: str = "tiered_v1"
    potential_seed: str = ""
    r2_upgrade: bool = False
    s1_first_recovery_steps: int = 0

    @property
    def tiered(self):
        return self.active("F") and self.potential_mode == "tiered_v1"

    @property
    def pipelined(self):
        # Only C-F have the per-group route scheduler and uncapped V4.2 reviews.
        return self.harness_schedule in ("pipeline", "pipeline_arms") and self.active("C")

    @property
    def parallel_retest_arms(self):
        return self.pipelined and self.harness_schedule == "pipeline_arms"

    def active(self, stage):
        return self.variant >= stage

    def validate(self):
        if self.variant not in tuple("ABCDEF") or self.retest_budget is not None:
            raise ValueError("Choose A-F with full paired retests")
        if self.potential_mode not in ("legacy", "tiered_v1"):
            raise ValueError("Unknown potential pool mode")
        if not isinstance(self.potential_seed, str) or (self.potential_seed and
                (not self.tiered or not Path(self.potential_seed).is_absolute())):
            raise ValueError("An explicit absolute seed path requires tiered V4.2-F")
        if self.harness_schedule not in ("wave", "pipeline", "pipeline_arms"):
            raise ValueError("Choose wave, pipeline or pipeline_arms for Harness scheduling")
        if type(self.max_group_tasks) is not int or not 1 <= self.max_group_tasks <= 40:
            raise ValueError("Invalid task cap")
        if self.perception_mode not in ("shadow", "off", "advisory"):
            raise ValueError("Invalid perception mode")
        if self.perception_mode == "advisory" and not self.active("E"):
            raise ValueError("Advisory perception requires E or F")
        if type(self.local_recovery) is not bool or (
            self.local_recovery and not self.active("F")
        ):
            raise ValueError("Local recovery requires F")
        if self.report_baseline or self.release_mode != "local_v1":
            raise ValueError("V4.2 requires local release and separate post-round reports")
        if type(self.r2_upgrade) is not bool or (self.r2_upgrade and
                (self.variant != "F" or self.replay_mode != "fixed800")):
            raise ValueError("Adaptive execution requires V4.2-F and fixed800")
        if (type(self.s1_first_recovery_steps) is not int or self.s1_first_recovery_steps not in (0, 400)
                or self.s1_first_recovery_steps and not self.r2_upgrade):
            raise ValueError("S1-first recovery needs V4.2 coordination and a separate 400-step cap")
        fields = super().validate()
        if not self.s1_first_recovery_steps:
            fields.pop("s1_first_recovery_steps", None)
        if not self.r2_upgrade:
            fields.pop("r2_upgrade", None)
        fields.pop("max_drop_pp", None)
        if self.potential_seed:
            from ..v3.contracts import digest
            from .potential import verified_seed
            fields["potential_seed_digest"] = digest(verified_seed(self.potential_seed))
        return fields

    def features(self):
        return dict(
            **(dict(s1_first_recovery_steps=400) if self.s1_first_recovery_steps else {}),
            early_stop=self.active("B"),
            demand_routes=self.active("C"),
            screening=self.active("D"),
            experience=self.active("F"),
            tiered_pool=self.tiered,
            **(dict(execution_upgrade="execution_v2", post_discovery_profile=True, verified_return=True, skill_stages=True, retention=True) if self.r2_upgrade else {}),
            perception=self.perception_mode if self.active("E") else "off",
            local_recovery=self.local_recovery,
        )


def guard_live(config, output):
    """Fail before constructing a backend, creating directories or starting services."""
    if config.get("live_enabled") is not True:
        raise ValueError("Live execution disabled")
    raw = Path(config["experiment_root"])
    root = raw.resolve()
    if (
        not raw.is_absolute()
        or root.parent == root
        or (
            root.name != "evoreflex_live"
            and not any(tag in root.name.lower().replace(".", "") for tag in ("v42", "v43"))
        )
    ):
        raise ValueError("Choose a dedicated absolute evoreflex_live root")
    for path, sub in [
        (output, "run"),
        (config["dataset_root"], "datasets"),
        *([(config["confirmation_ledger"], "ledger")] if "confirmation_ledger" in config else []),
    ]:
        target = root / sub
        if Path(path).resolve() != target or target.is_symlink():
            raise ValueError(f"V4.2 requires {target}")
    for key in (
        "initial_checkpoint",
        "replay_root",
        "openpi_root",
        "libero_root",
        "initial_harness",
        *(["confirmation_history"] if "confirmation_history" in config else []),
        "initial_state_inventory",
    ):
        source = Path(config[key]).resolve()
        if source == root or source in root.parents or root in source.parents:
            raise ValueError(f"Isolate V4.2 output from {key}")
    if root.exists() and any(root.iterdir()):
        from ..v3.contracts import digest, read

        marker = root / ".v42-owner.json"
        if not marker.is_file() or read(marker) != {
            "schema": SCHEMA,
            "config": digest(config),
        }:
            raise ValueError("Refuse an occupied or differently configured root")


def claim_live(config, output):
    from ..v3.contracts import digest, freeze

    guard_live(config, output)
    freeze(
        Path(config["experiment_root"]) / ".v42-owner.json",
        {"schema": SCHEMA, "config": digest(config)},
    )
