"""V4.2 resource ownership. A collector runs at most one episode at a time."""

from ..v3.contracts import file_hash, read


def training_fraction(config):
    """Platform allocation and fixed memory fractions are mutually exclusive."""
    allocator = config.get("training_allocator", "default")
    if allocator == "platform":
        if "training_memory_fraction" in config:
            raise ValueError("Choose either platform allocation or a memory fraction")
        return None
    if allocator != "default":
        raise ValueError("Unknown V4.2 training allocator")
    value = config.get("training_memory_fraction", 0.73)
    if type(value) not in (float, int) or not 0 < value <= 1:
        raise ValueError("Invalid V4.2 training memory fraction")
    return value


def capacity(config, protocol, *, serial=False):
    ports = config["collector_ports"]
    slots = config.get("collectors_per_port", 1)
    if (
        len(ports) != 2
        or len(set(ports)) != 2
        or any(type(port) is not int or not 0 < port < 65536 for port in ports)
    ):
        raise ValueError("Two distinct V4.2 policy endpoints are required")
    if (
        type(slots) is not int
        or slots < 1
        or slots * len(ports) > protocol.max_concurrency
    ):
        raise ValueError("Collector slots exceed the shared V4.2 concurrency limit")
    if config.get("training_preallocate", False) is not False:
        raise ValueError("V4.2 training requires on-demand GPU allocation")
    fraction = training_fraction(config)
    for env in [
        config.get("environment", {}),
        *(c.get("env", {}) for c in config["policy_commands"]),
    ]:
        if str(env.get("XLA_PYTHON_CLIENT_PREALLOCATE", "false")).lower() != "false":
            raise ValueError("V4.2 policy services require on-demand GPU allocation")
    total = slots * len(ports)
    overlap = protocol.parallel and not serial
    return dict(
        ports=ports,
        collectors_per_port=slots,
        collectors=total,
        shared_limit=protocol.max_concurrency,
        harness_schedule=protocol.harness_schedule if protocol.pipelined else "wave",
        shared_harness_slots=total,
        # Up to this many distinct pairs can have one arm running.
        retest_pairs=total,
        pair_arms_concurrent=protocol.parallel_retest_arms,
        retest_pairs_with_both_arms_running=total // 2 if protocol.parallel_retest_arms else 0,
        hgi_per_port=min(slots, 10),
        hgi_workers=min(slots, 10) * len(ports),
        hgi_before_parallel_branches=True,
        training_overlaps_integration=overlap,
        interaction_slots=slots if overlap else total,
        training_preallocate=False,
        **({"training_allocator": "platform"} if fraction is None else {"training_memory_fraction": fraction}),
        policy_preallocate=False,
    )


def allocation(env, fraction):
    """Applied before importing JAX. Do not mutate the launcher or another service."""
    result = dict(env)
    result.pop("XLA_CLIENT_MEM_FRACTION", None)
    result["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    result["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(fraction)
    return result


def configure_training(env, config):
    """Apply to a copy in the launcher and to os.environ in the worker, before JAX loads."""
    fraction = training_fraction(config)
    env.pop("XLA_CLIENT_MEM_FRACTION", None)
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    if fraction is None:
        env.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)
        env.pop("TF_GPU_ALLOCATOR", None)
        env["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
    else:
        env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(fraction)
    return env


def training_environment(env, config):
    return configure_training(dict(env), config)


def fisher_only(directory, recipe):
    """Recover a verified step-zero EWC cache without overwriting an unknown checkpoint."""
    if not directory.exists():
        return False
    folder = directory / "v3_ewc"
    if (
        directory.is_symlink()
        or folder.is_symlink()
        or any(p.name != "v3_ewc" for p in directory.iterdir())
        or not (folder / "ready.json").is_file()
    ):
        raise ValueError(
            "Unrecognized incomplete checkpoint directory; preserving it for inspection"
        )
    meta = read(folder / "ready.json")
    if (
        meta.get("lambda") != 50000
        or meta.get("batches") != recipe["fisher_batches"]
        or not (folder / "arrays.npz").is_file()
        or file_hash(folder / "arrays.npz") != meta.get("arrays_hash")
    ):
        raise ValueError("Cannot reuse an incomplete or changed Fisher cache")
    return True


def replay_actions(arrays):
    """Use recorded actuator precision only for prefix replay, never for learning."""
    if "executed_action" not in arrays:
        return (
            arrays  # Legacy trajectory. The caller still checks state and both images.
        )
    import numpy as np

    raw, labels = arrays["executed_action"], arrays["action"]
    if (
        raw.shape != labels.shape
        or raw.ndim != 2
        or raw.shape[1] != 7
        or not np.isfinite(raw).all()
        or not np.array_equal(raw.astype(np.float32), labels)
    ):
        raise ValueError("HGI action prefix does not match the training trajectory")
    return dict(arrays, action=raw)
