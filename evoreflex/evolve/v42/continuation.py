"""Import a frozen, external parent as history. No report, API ledger, or run journal crosses this boundary."""
from pathlib import Path

from ..v3.contracts import digest, file_hash, freeze, read
from ..v3.evidence import EvidenceStore
from ..v3.sampling import build_plan

SEED_FILES = {
    "learning/complete/1.json", "learning/repairs/1.json", "learning/progress/1.json",
    "round_1/profile_next.json", "round_1/complete.json", "round_1/experience.json",
    "round_1/potential_pool.json", "round_1/avoidance_pool.json",
    "round_1/training/replay_plan.json", "round_1/policy_bridge.json", "round_1/release.json",
}


def required(last):
    if type(last) is not int or last not in (1,2,3,4):
        raise ValueError("Expected a completed R1 to R4 parent")
    files = set(SEED_FILES)
    for i in range(2, last+1):
        files.update(f.replace("round_1/", f"round_{i}/").replace("/1.json", f"/{i}.json") for f in SEED_FILES)
    if last >= 2:
        files.add("round_2/deployed_parent.json")
    return files


def index(root, last=1):
    allowed = required(last)
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Parent history may not contain links")
        if not path.is_file():
            continue
        name = path.relative_to(root).as_posix()
        if name not in allowed and not (path.parent == root / "learning/events"
                                          and path.suffix == ".json" and len(path.stem) == 64):
            raise ValueError("Unexpected artifact in parent history")
        files[name] = file_hash(path)
    if not allowed.issubset(files):
        raise ValueError("Missing required parent evidence")
    return files


def validate(parent, protocol):
    root = Path(parent["seed"])
    last = parent["round"]
    if (type(last) is not int or last not in (1, 2, 3, 4) or not getattr(protocol, "r2_upgrade", False) or protocol.rounds <= last
            or not root.is_absolute() or protocol.potential_seed
            or protocol.seed != parent["rng_seed"]):
        raise ValueError("Invalid continuation protocol")
    files = index(root, last)
    if digest(files) != parent["index_hash"]:
        raise ValueError(f"Changed R{last} evidence")
    for n in range(1, last+1):
        verify_round(root / f"round_{n}", n)
    release = read(root / f"round_{last}/release.json")
    if last >= 2:
        base = read(root / "round_2/release.json")
        # The approved 3k/H8 deployment is separate from the original R2 release.
        deployed = read(root / "round_2/deployed_parent.json")
        if (deployed["round"] != 2 or deployed["step"] != 3000
                or deployed["base_hash"] != digest(base)
                or deployed["base_receipt"] != digest(read(root / "round_2/complete.json"))
                or len(set(deployed["all_patch_ids"])) != 8
                or deployed["policy"] != base["policy"]):
            raise ValueError("Unbound 3k/H8 deployment")
        release = deployed
        for n in range(3,last+1):
            current = read(root / f"round_{n}/release.json")
            if current["parent_policy"] != release["policy"] or current["parent"] != release["harness"]:
                raise ValueError("Broken continuation lineage")
            release = current
    if any(parent[k] != release[k] for k in ("policy","harness")):
        raise ValueError("Parent checkpoint or harness mismatch")
    return files


def verify_round(folder, number):
    release = read(folder / "release.json")
    summary = read(folder / "complete.json")
    if (digest(release) != summary["release_hash"] or release["round"] != number
            or any(release[k] != summary[k] for k in ("round","harness","policy","selected"))
            or release["bridge_hash"] != digest(read(folder / "policy_bridge.json"))
            or summary["replay_plan_hash"] != digest(read(folder / "training/replay_plan.json"))):
        raise ValueError(f"Invalid R{number} release")


def preview(parent, protocol):
    validate(parent, protocol)
    store = EvidenceStore(Path(parent["seed"]) / "learning")
    number = parent["round"] + 1
    history = store.history(number)
    if any(sum(e["round"] == n for e in history) != 320 for n in range(1, number)):
        raise ValueError("Incomplete Discovery history")
    return build_plan(number, protocol, history, priorities=store.selection_index(number))


def install(engine, parent):
    """Call inside the run owner lock. Freeze is idempotent, including partial copies."""
    if parent["policy"] != engine.initial_policy or parent["harness"] != engine.initial_harness:
        raise ValueError("Current checkpoint or Harness does not match the imported release")
    root = Path(parent["seed"])
    for name, checksum in validate(parent, engine.protocol).items():
        value = read(root / name)
        if file_hash(root / name) != checksum:
            raise ValueError("Parent changed during import")
        freeze(engine.root / name, value)
    freeze(engine.root / "parent_import.json", parent)
