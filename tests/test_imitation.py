import numpy as np
import pytest

from evoreflex.evolve.v3.contracts import digest
from evoreflex.evolve.v4.hgi import loss_weights
from evoreflex.evolve.adaptation.imitation import code_weight, all_code


def test_live_scope():
    cfg = dict(coverage_sampling=True)
    assert [code_weight(cfg, i) for i in (3, 4, 5)] == [1.0, 0.5, 0.5]
    assert code_weight({}, 4) == 1.0
    assert code_weight(dict(cfg, coverage_study=True), 4) == 1.0


def trajectory(path, mask, start=0, executor="code", autonomous=False):
    np.savez(path, code=np.asarray(mask))
    segment = dict(
        start=start,
        end=len(mask),
        executor=executor,
        repeats=1,
        segment_hash=path.stem,
        tools=[],
    )
    if autonomous:
        segment["imitation_scale"] = 0.5
    return dict(
        segments=[segment],
        steps=len(mask),
        arrays=str(path),
        evidence={"independent": autonomous},
    )


def test_code_episode_discount_before_normalization(tmp_path):
    pure = trajectory(tmp_path / "c.npz", [1] * 12)
    rescued = trajectory(tmp_path / "r.npz", [0] * 10 + [1] * 12, start=10)
    mixed = trajectory(tmp_path / "m.npz", [0, 1] * 6, executor="mixed")
    own = trajectory(tmp_path / "a.npz", [0] * 12, executor="policy", autonomous=True)
    rows = [pure, rescued, mixed, own]
    indices = [0, 0, 2, 12, 24, 36, 48]  # last draw is replay
    before, old = loss_weights(rows, indices, {"gains": {}}, 4)
    new, audit = loss_weights(rows, indices, {"gains": {}}, 4, pure_code_weight=0.5)
    assert np.allclose(np.asarray(before) * old["raw_mean"], [1, 1, 1, 1, 1, 0.5, 1])
    raw = [0.5, 0.5, 0.5, 1.0, 1.0, 0.5, 1.0]
    assert np.allclose(np.asarray(new) * audit["raw_mean"], raw)
    assert np.mean(new) == pytest.approx(1.0)
    assert audit["weight_hash"] == digest(raw)
    assert (
        audit["pure_code_trajectories"],
        audit["pure_code_draws"],
        audit["pure_code_unique_windows"],
    ) == (1, 3, 2)


def test_gain_multiplier_retained(tmp_path):
    r = trajectory(tmp_path / "a.npz", [1] * 20)
    h = {"gains": {"a": [[0, 10, 0.5]]}}
    w, audit = loss_weights([r], [0, 10, 20], h, 4, pure_code_weight=0.5)
    assert np.allclose(np.asarray(w) * audit["raw_mean"], [1.5, 0.5, 1.0])
    assert audit["pure_code_hgi_draws"] == 1


def test_whole_trajectory_with_gap(tmp_path):
    r = trajectory(tmp_path / "a.npz", [1] * 31)
    first = r["segments"][0]
    first["end"] = 10
    r["segments"].append(dict(first, start=21, end=31, segment_hash="b"))
    w, info = loss_weights([r], [0, 10, 20], {"gains": {}}, 4, pure_code_weight=0.5)
    assert np.allclose(np.asarray(w) * info["raw_mean"], [0.5, 0.5, 1.0])
    np.savez(r["arrays"], code=[1] * 10 + [0] * 11 + [1] * 10)
    assert not all_code(r)


def test_invalid_mask(tmp_path):
    r = trajectory(tmp_path / "a.npz", [1] * 10 + [2])
    with pytest.raises(ValueError, match="mask"):
        all_code(r)
