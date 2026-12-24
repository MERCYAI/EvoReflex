"""Merge output format and per-candidate evidence for the V4.3 deployment."""

from types import SimpleNamespace

import pytest

from evoreflex.evolve.v3.backend import LiveBackend
from evoreflex.evolve.v3.engine import Engine
from evoreflex.evolve.v42 import Protocol


def test_merge_prompt_has_json_and_multiple_c():
    backend = SimpleNamespace(
        protocol=Protocol(rounds=4, r2_upgrade=True),
        parent_skills=lambda parent: {},
        _agent=lambda role, payload, prompt: (role, prompt),
    )
    role, prompt = LiveBackend.merge(
        backend, dict(parent="p", patches=[], contributions={})
    )
    assert role == "integration" and "JSON" in prompt
    assert "at most one c" not in prompt.lower()
    assert "Multiple eligible C" in prompt


def test_per_patch_requirements_still_apply_to_multiple_c():
    ids = ["a", "b", "c"]
    eligible = {k: {"id": k} for k in ids}
    records = {
        k: dict(
            tag="diagnosis_pending",
            review=dict(grade="C", reliable_wins=[[1]], scope_verified=True),
        )
        for k in ids
    }
    decision = dict(
        selected=ids,
        excluded=[],
        reasons={k: "paired win" for k in ids},
        exploratory={
            k: dict(gain="win", losses="none", scope="one task", rollback="parent")
            for k in ids
        },
        rollback="parent",
        deferred=[],
    )
    assert Engine.validate_merge(decision, eligible, records) == list(eligible.values())
    for k in ids:
        decision["exploratory"][k]["losses"] = ""
        with pytest.raises(ValueError):
            Engine.validate_merge(decision, eligible, records)
        decision["exploratory"][k]["losses"] = "none"
        records[k]["review"]["reliable_wins"] = []
        with pytest.raises(ValueError):
            Engine.validate_merge(decision, eligible, records)
        records[k]["review"]["reliable_wins"] = [[1]]
