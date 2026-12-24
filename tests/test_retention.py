import json
import pytest
from scripts.retention import compare
from evoreflex.evolve.adaptation.sampling import feedback


def test_independent_pairs(tmp_path):
    ref = tmp_path / "a.jsonl"
    current = tmp_path / "b.jsonl"
    base = dict(
        task_suite="libero_object",
        task_id=0,
        init_state_index=4,
        seed=7,
        task_instruction="example",
        policy_version="reference",
        harness_version="none",
        success=True,
        num_steps=41,
        exit_reason="task_done",
        vlm_calls=0,
        interventions=[],
    )
    ref.write_text(json.dumps(base))
    cur = dict(
        base,
        policy_version="current",
        success=False,
        num_steps=280,
        exit_reason="step_budget",
    )
    current.write_text(json.dumps(cur))
    row = compare(ref, current, 3)
    assert row["n"] == 1 and feedback([row], 4) == 5
    for change in (
        dict(task_suite="libero_object_swap"),
        dict(vlm_calls=1),
        dict(init_state_index=3),
        dict(num_steps=100),
        dict(policy_version="reference"),
    ):
        current.write_text(json.dumps(dict(cur, **change)))
        with pytest.raises(ValueError):
            compare(ref, current, 3)
