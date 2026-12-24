"""Action imitation scaling in the V4.3 live S1 rounds."""

from __future__ import annotations

PURE_CODE_WEIGHT = 0.5
PURE_CODE_SCOPE = "whole_episode_code_mask"


def code_weight(config, number):
    if config.get("v43_sampling") and not config.get("v43_study") and number >= 4:
        return PURE_CODE_WEIGHT
    return 1.0


def all_code(row):
    """Check all executed actions, including those omitted from the sampled segments."""
    import numpy as np

    # A policy or mixed segment is already proof the episode is not pure Code.
    if any(s["executor"] != "code" for s in row["segments"]):
        return False
    with np.load(row["arrays"], allow_pickle=False) as data:
        mask = data["code"]
    if not (
        row["steps"] > 0
        and mask.shape == (row["steps"],)
        and np.isin(mask, [0, 1]).all()
    ):
        raise ValueError("Invalid full-episode Code mask")
    if not mask.all():
        return False
    if row["evidence"].get("independent") or any(
        s.get("imitation_scale") is not None for s in row["segments"]
    ):
        raise ValueError("Pure Code cannot also be autonomous S1")
    return True
