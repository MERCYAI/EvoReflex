"""V4.1 uses the V4 runtime and a separate, frozen experiment identity."""

from dataclasses import dataclass

from ..v4 import Protocol as V4

SCHEMA = "evoreflex_v4_1"


def enabled(config):
    return (config or {}).get("protocol", {}).get("schema") in (SCHEMA, "evoreflex_v4_2")


@dataclass(frozen=True)
class Protocol(V4):
    schema: str = SCHEMA
    report_baseline: bool = False  # Begin with fresh Discovery, keeping all post-training reports.
    retest_budget: int | None = None  # All eligible paired checks, no round or wave quota.
    first_discovery: int = 320
    replay_mode: str = "fixed800"
    parallel: bool = True

    @property
    def v4(self):
        return True

    def validate_retest_budget(self):
        if self.retest_budget is not None:
            super().validate_retest_budget()
            if self.retest_budget != 80:
                raise ValueError("Use null for all eligible retests or 80 for the historical V4.1 schedule")

    def validate(self):
        if (
            self.schema != type(self).schema
            or type(self.report_baseline) is not bool
            or self.first_discovery not in (320, 640)
            or type(self.first_discovery) is not int
            or type(self.parallel) is not bool
            or self.replay_mode not in ("fixed800", "fixed", "dynamic")
        ):
            raise ValueError("V4.1 requires 320/640 cases, fixed800/fixed/dynamic replay")
        return super().validate()


def validate_resources(config, protocol):
    ids = str(config.get("train_gpu", "")).split(",")
    commands = config["policy_commands"]
    ports = config["collector_ports"]
    if not (len(set(ids)) == len(ids) == 2 and all(i.isdigit() for i in ids)):
        raise ValueError("V4.1 B32 uses two distinct training devices")
    if len(ports) != 2 or len(set(ports)) != 2 or len(commands) != 2:
        raise ValueError("Configure two isolated serving endpoints")
    devices = [str(c["env"]["CUDA_VISIBLE_DEVICES"]) for c in commands]
    if (
        len(set(devices)) != 2
        or not all(i.isdigit() for i in devices)
        or any(str(p) not in c["argv"] for p, c in zip(ports, commands))
    ):
        raise ValueError("Collector ports must match the ordered GPU commands")
    if protocol.parallel and devices[1] in ids:
        raise ValueError("Reserve the second server for old S1 or choose serial mode")
    if not config.get("hgi", {}).get("enabled"):
        raise ValueError("V4.1 requires the parent-policy HGI probes")
