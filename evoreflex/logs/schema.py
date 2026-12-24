"""Structured intervention logs.

Every episode is written as one JSON line (metadata, segments, interventions) plus one
compressed ``.npz`` with the per-step arrays (images, state, action). The consolidation
stage only reads these files, so the harness and the trainer stay decoupled.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import time
import uuid
from typing import Any

import numpy as np


@dataclasses.dataclass
class ProgressCheck:
    """One monitor call. Only uses observations (camera + robot state), never sim internals."""

    t: int
    subtask: str
    done: bool
    stuck: bool
    dropped: bool
    failure_mode: str | None = None  # free-text label from the VLM monitor, e.g. "grasp_slip"


@dataclasses.dataclass
class Intervention:
    """System 2 deviated from "just execute" (retry / retreat / rephrase / replan)."""

    rule_id: str  # e.g. "R03_retreat_then_retry"
    failure_mode: str | None
    object_category: str | None
    t_err: int  # last passed progress check before t_detect
    t_detect: int  # monitor alarm / rule trigger
    t_rec: int | None = None  # first passed progress check after the intervention (None = not recovered)
    subtask_before: str | None = None
    subtask_after: str | None = None  # instruction System 2 sent to System 1 during the intervention


@dataclasses.dataclass
class EpisodeLog:
    episode_id: str
    stage: str  # task-stream stage, e.g. "S1"
    task_suite: str
    task_id: int
    task_instruction: str  # original instruction; consolidation relabels to this
    perturbation: str | None
    seed: int
    harness_version: str
    policy_version: str
    success: bool  # from the read-only grader, never shown to the harness
    num_steps: int
    wall_time_s: float
    vlm_calls: int
    collision_or_safety_violation: bool = False
    prompt_tokens: int = 0  # System 2 tokens this episode (API cost)
    completion_tokens: int = 0
    init_state_index: int | None = None
    subtask_per_step: list[str] = dataclasses.field(default_factory=list)
    progress_checks: list[ProgressCheck] = dataclasses.field(default_factory=list)
    interventions: list[Intervention] = dataclasses.field(default_factory=list)
    agent_trace: list[dict[str, Any]] = dataclasses.field(default_factory=list)  # untruncated code-agent requests/results; image payloads omitted
    agent_exit_reason: str | None = None  # why System 2 stopped (distinct from episode outcome)
    exit_reason: str | None = None  # task_done | step_budget | agent_turn_limit | skill_error | api/policy/environment/runtime_error | no_progress
    skill_errors: list[dict[str, Any]] = dataclasses.field(default_factory=list)  # comparable candidate defects, not infrastructure outages

    @property
    def intervened(self) -> bool:
        return len(self.interventions) > 0

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @staticmethod
    def from_json(d: dict[str, Any]) -> "EpisodeLog":
        d = dict(d)
        d["progress_checks"] = [ProgressCheck(**p) for p in d.get("progress_checks", [])]
        d["interventions"] = [Intervention(**i) for i in d.get("interventions", [])]
        return EpisodeLog(**d)


def new_episode_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]


IMAGE_KEYS = ("image", "wrist_image")


def encode_arrays(arrays: dict[str, np.ndarray], quality: int = 90) -> dict[str, np.ndarray]:
    """JPEG-encode (T,H,W,3) image stacks into one byte buffer + offsets (~10x smaller than raw npz)."""
    import io

    from PIL import Image

    out = {}
    for k, v in arrays.items():
        if k in IMAGE_KEYS and v.ndim == 4 and len(v):
            bufs = []
            for frame in v:
                b = io.BytesIO()
                Image.fromarray(frame).save(b, format="JPEG", quality=quality)
                bufs.append(np.frombuffer(b.getvalue(), dtype=np.uint8))
            out[f"{k}__jpg"] = np.concatenate(bufs)
            out[f"{k}__off"] = np.cumsum([0] + [len(b) for b in bufs]).astype(np.int64)
        else:
            out[k] = v
    return out


def decode_arrays(z: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    import io

    from PIL import Image

    out = {k: v for k, v in z.items() if not k.endswith(("__jpg", "__off"))}
    for k in IMAGE_KEYS:
        if f"{k}__jpg" in z:
            buf, off = z[f"{k}__jpg"], z[f"{k}__off"]
            out[k] = np.stack([np.asarray(Image.open(io.BytesIO(buf[a:b].tobytes()))) for a, b in zip(off[:-1], off[1:])])
    return out


class EpisodeWriter:
    """Appends episodes to ``<root>/episodes.jsonl``; arrays (if any) go to ``<root>/arrays/<episode_id>.npz``
    with JPEG-encoded images. No file is written when ``arrays`` is empty (inodes are scarce)."""

    def __init__(self, root: str | pathlib.Path):
        self.root = pathlib.Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index = self.root / "episodes.jsonl"

    def write(self, log: EpisodeLog, arrays: dict[str, np.ndarray]) -> None:
        if arrays:
            (self.root / "arrays").mkdir(exist_ok=True)
            np.savez(self.root / "arrays" / f"{log.episode_id}.npz", **encode_arrays(arrays))
        with self.index.open("a") as f:
            f.write(json.dumps(log.to_json(), ensure_ascii=False) + "\n")


def read_episodes(root: str | pathlib.Path) -> list[EpisodeLog]:
    index = pathlib.Path(root) / "episodes.jsonl"
    if not index.exists():
        return []
    with index.open() as f:
        return [EpisodeLog.from_json(json.loads(line)) for line in f if line.strip()]


def load_arrays(root: str | pathlib.Path, episode_id: str) -> dict[str, np.ndarray]:
    with np.load(pathlib.Path(root) / "arrays" / f"{episode_id}.npz") as z:
        return decode_arrays({k: z[k] for k in z.files})
