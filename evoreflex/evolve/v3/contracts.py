"""Portable protocol identities, immutable receipts and case-level resumability."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import threading

from . import SCHEMA

SETTINGS = tuple(f"libero_{suite}_{p}" for suite in ("spatial", "object", "goal", "10") for p in ("swap", "task"))
TASKS = tuple((setting, task) for setting in SETTINGS for task in range(10))
ROUTES = ("code", "code_policy")
LEARNING_SPLITS = {"discovery", "development", "interaction", "bridge", "control", "absorption"}
HELD_OUT = {"admission", "report"}


def output_limits(config):
    """Resolve per-request budgets shared by validation, run identity and API calls."""
    return {
        "runtime_max_tokens": config.get("runtime_max_tokens", 4096),
        "proposer_max_tokens": config.get("proposer_max_tokens", 16384),
    }


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def freeze(path, value):
    """Exclusive immutable publication. Same-value replay is idempotent."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode()
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != json.loads(encoded):
            raise ValueError(f"Frozen artifact changed: {path}")
        return value
    # A crash cannot leave a partially written, apparently committed receipt.
    import uuid
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if json.loads(path.read_text(encoding="utf-8")) != json.loads(encoded):
                raise ValueError(f"Concurrent conflicting artifact: {path}")
    finally:
        temporary.unlink(missing_ok=True)
    return value


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Protocol:
    schema: str = SCHEMA
    rounds: int = 5
    seed: int = 7
    decay: float = 0.7
    prior_strength: float = 2.0
    weight_floor: float = 0.05
    max_concurrency: int = 40
    interaction_budget: int = 80  # Engineering budget K, configurable before freezing.
    merge_calls: int = 3
    absorption_probes: int = 8
    api_attempts: int = 3
    episode_attempts: int = 3
    runtime_model: str = "gpt-6.1-sol"
    runtime_effort: str = "xhigh"
    proposer_model: str = "gpt-6.3-astra"
    proposer_effort: str = "xhigh"
    max_drop_pp: float = 5.0
    report_baseline: bool = True

    @property
    def v4(self):
        from ..v4 import SCHEMA as V4
        return self.schema == V4

    def validate(self):
        if self.v4:
            if (self.runtime_model, self.runtime_effort, self.proposer_model, self.proposer_effort) != (
                    "gpt-6.2-sol", "xhigh", "gpt-6.3-astra", "xhigh"):
                raise ValueError("V4 requires 6.2 Sol and 6.3 Astra, both xhigh")
            if (self.interaction_budget > 80 or self.absorption_probes > 8 or
                    max(self.merge_calls, self.api_attempts, self.episode_attempts) > 3):
                raise ValueError("V4 call or development budget exceeds its ceiling")
        if (not self.v4 and self.schema != SCHEMA) or not 1 <= self.rounds <= 5:
            raise ValueError("v3 requires a new namespace and one to five rounds")
        if not 1 <= self.max_concurrency <= 40:
            raise ValueError("The shared concurrency ceiling is 40")
        if not 0 < self.decay <= 1 or self.prior_strength <= 0 or self.weight_floor <= 0:
            raise ValueError("Invalid difficulty estimator")
        if not 0 <= self.max_drop_pp <= 5:
            raise ValueError("v3 final tolerance may not exceed five percentage points")
        if any(type(x) is not int or x < 1 for x in (self.merge_calls, self.api_attempts, self.episode_attempts)):
            raise ValueError("Calls and retries must have finite positive limits")
        if type(self.interaction_budget) is not int or self.interaction_budget < 0:
            raise ValueError("K must be a nonnegative integer")
        if type(self.absorption_probes) is not int or self.absorption_probes < 0:
            raise ValueError("Invalid S1 diagnostic budget")
        return asdict(self)


def case_key(row):
    return tuple(row["case"])


def validate_case(key, split):
    if len(key) != 4 or tuple(key[:2]) not in TASKS or type(key[2]) is not int or type(key[3]) is not int:
        raise ValueError("Unknown task or malformed case")
    allowed = range(10) if split in LEARNING_SPLITS else range(10, 20) if split == "report" else range(50, 130) if split == "admission" else ()
    if key[2] not in allowed:
        raise ValueError(f"Initial state {key[2]} is outside {split}")


def condition(policy, harness, runtime, *, mode="hybrid", route="code_policy"):
    if mode not in {"hybrid", "standalone"} or route not in ROUTES:
        raise ValueError("Invalid execution mode/route")
    return dict(policy=policy, harness=harness if mode == "hybrid" else "none",
                runtime=runtime, mode=mode, route=route)


def validate_outcome(row, key, identity):
    if tuple(row.get("case", ())) != tuple(key) or row.get("condition") != identity:
        raise ValueError("Outcome differs from frozen execution conditions")
    if "start_mode" in identity:
        expected_modes = ({"standalone"} if identity["mode"] == "standalone" else
                          {"code"} if identity["route"] == "code" else {"hybrid", "s1_first"})
        if identity["start_mode"] not in expected_modes:
            raise ValueError("Execution mode does not match controller permissions")
    if type(row.get("success")) is not bool or row.get("valid") is not True:
        raise ValueError("Infrastructure/incomplete records are not task failures")
    import re
    if any(not re.fullmatch(r"[0-9a-f]{64}", str(row.get(field, ""))) for field in ("source_hash", "event_id")):
        raise ValueError("Outcome needs immutable source evidence")
    return row


def paired(parent, candidate, keys):
    keys = {tuple(k) for k in keys}
    old = {case_key(r): r for r in parent}
    new = {case_key(r): r for r in candidate}
    if len(old) != len(parent) or len(new) != len(candidate) or set(old) != keys or set(new) != keys or not keys:
        raise ValueError("Paired comparison requires the complete unique frozen denominator")
    for rows in (parent, candidate):
        def arm(row):
            return {k: v for k, v in row["condition"].items() if k != "start_mode"}
        if any(arm(row) != arm(rows[0]) for row in rows):
            raise ValueError("A comparison arm must use one frozen execution condition for every case")
    for key in keys:
        a, b = old[key], new[key]
        validate_outcome(a, key, a["condition"])
        validate_outcome(b, key, b["condition"])
        if a["condition"].get("start_mode") != b["condition"].get("start_mode"):
            raise ValueError("Incompatible paired start_mode")
        if not a.get("instruction") or a.get("instruction") != b.get("instruction"):
            raise ValueError("Incompatible paired instruction")
        # A route change needs its own parent control.
        for field in ("policy", "runtime", "mode", "route"):
            if a["condition"][field] != b["condition"][field]:
                raise ValueError(f"Incompatible paired {field}")
    return old, new


class Journal:
    """Persistent operation IDs. Completed responses survive interruption without reissuing calls."""
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()

    def operation(self, name, request, fn):
        path = self.root / "operations" / digest(name)
        freeze(path / "request.json", {"name": name, "request": request})
        if (path / "result.json").exists():
            return read(path / "result.json")
        result = fn()
        freeze(path / "result.json", result)
        return result

    @contextmanager
    def owner(self):
        """OS lock is released on process death; no manual stale-lock deletion."""
        path = self.root / ".owner.lock"
        with path.open("a+b") as stream:
            stream.seek(0)
            if os.name == "nt":
                import msvcrt
                if path.stat().st_size == 0:
                    stream.write(b"0"); stream.flush()
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                if os.name == "nt":
                    stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(stream, fcntl.LOCK_UN)
