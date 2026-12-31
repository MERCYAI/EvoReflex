"""Bind the final scheduled training update before any report episodes run."""

from pathlib import Path

from ..v3.contracts import digest, file_hash, read

PROTOCOL = "single_pass_v1"


def final_path(receipt):
    steps = receipt["recipe"]["steps"]
    path = Path(receipt["checkpoint"])
    if (
        type(steps) is not int
        or steps <= 0
        or receipt["completed_steps"] != steps
        or path.name != str(steps - 1)
        or path.resolve() != path
        or not (path / "params").is_dir()
    ):
        raise ValueError("The scheduled final checkpoint is required")
    return path


def bind_final(directory, receipt, register):
    path = final_path(receipt)
    if (
        not path.is_relative_to((directory / "checkpoints").resolve())
        or receipt != read(directory / "receipt.json")
        or not read(path / "_CHECKPOINT_METADATA").get("commit_timestamp_nsecs")
    ):
        raise ValueError("Missing or changed final training receipt")
    audit = receipt["audit"]
    norms = {
        str(p.relative_to(path)): file_hash(p)
        for p in (path / "assets").rglob("norm_stats.json")
    }
    if (
        not norms
        or norms != audit["normalization_hashes"]
        or not audit["checkpoint_loadable"]
    ):
        raise ValueError("Invalid checkpoint or normalization assets")
    policy = register(str(path), config_name="evoreflex_v3", load_audit=audit)
    return dict(receipt, policy=policy, evaluation_protocol=PROTOCOL)


def verify_final(receipt, registry):
    path = final_path(receipt)
    record = read(Path(registry) / "policies" / (receipt["policy"] + ".json"))
    if (
        receipt.get("evaluation_protocol") != PROTOCOL
        or digest(record["files"]) != receipt["policy"]
        or not any(Path(k).parts[0] == "params" for k in record["files"])
        or record["path"] != str(path)
        or record["load_audit"] != receipt["audit"]
    ):
        raise ValueError("Registered S1 differs from the final checkpoint")
    hgi = receipt.get("hgi", {})
    if hgi.get("head_updates"):
        head = read(path / "autonomy.json")
        if (
            head["updates"] != hgi["head_updates"]
            or head["head_hash"] != hgi["head_hash"]
            or record["files"]["autonomy.npz"] != hgi["head_hash"]
        ):
            raise ValueError("Final checkpoint and autonomy head disagree")
