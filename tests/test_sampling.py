from collections import Counter
import pytest
from evoreflex.evolve.adaptation.sampling import ALLOCATION, policy, feedback, budget
from evoreflex.evolve.adaptation.integration import verify, retain
from evoreflex.evolve.v4.schedule import frame_plan
from evoreflex.evolve.v42.continuation import required, index, validate
from evoreflex.evolve.v3.contracts import digest, freeze
from types import SimpleNamespace


def point(i, x):
    return dict(
        n=100,
        successes=x,
        reference_successes=80,
        round=i,
        case_hash="A",
        reference_case_hash="A",
        benchmark="LIBERO",
        independent=True,
        arm="s1",
    )


def test_forgetting():
    assert feedback([], 4) == 0
    assert feedback([point(1, 77)], 4) == 0
    assert feedback([point(1, 76), point(2, 74), point(3, 80)], 4) == 5
    with pytest.raises(ValueError):
        feedback([dict(point(3, 60), independent=False)], 4)
    with pytest.raises(ValueError):
        feedback([point(4, 60)], 4)
    with pytest.raises(ValueError):
        feedback([dict(point(2, 70), case_hash="B")], 4)
    assert budget(75629, 8418, 5) == 76047
    assert budget(150000, 10000, 0) == 96000
    assert budget(21804, 10307, 0) == 40000
    assert budget(51193, 10965, 0) == 62158
    assert policy({}, 3) is None


def test_retention_selection():
    rs = [
        dict(
            trajectory_id=str(i),
            round=1 if i < 15 else 4,
            split="correction" if i == 0 else "discovery",
        )
        for i in range(18)
    ]
    first, second = retain(rs, 4, 10), retain(rs, 5, 10)
    assert len(first) == len(second) == 10 and all(r in first for r in rs[-3:])
    assert first != second and rs[0] in first and rs[0] in second


@pytest.mark.parametrize(
    "lengths",
    [
        [28000, 10000, 7000, 4000, 128302],
        [65000, 38000, 3000, 5000, 128302],
        [38000, 56000, 1000, 600, 128302],
        [50, 32, 27, 19, 128302],
    ],
)
@pytest.mark.parametrize("number,draws", [(3, 160000), (4, 224000), (5, 288000)])
def test_schedule(lengths, number, draws):
    cfg = dict(
        coverage_sampling=True, coverage_study=number == 3, protocol={"rounds": number}
    )
    src = ["discovery", "discovery", "correction", "development", "replay"]
    intervals = [
        dict(
            origin_round=number - 1 if i == 0 else number,
            trajectory_id=str(i),
            task="g" + str(i),
            independent=False,
            retention_risk=i == 0,
            purpose="new",
        )
        for i in range(5)
    ]

    def run():
        return frame_plan(
            lengths,
            src,
            draws,
            seed=45,
            fractions=None,
            phases=src,
            intervals=intervals,
            hgi=True,
            balanced=True,
            retention=True,
            coverage=policy(cfg, number),
        )

    idx, plan = run()
    assert idx == run()[0]
    assert len(idx) == draws and len(plan["blocks"]) == draws // 32000
    verify(plan, cfg)
    assert plan["blocks"][0]["trajectories"] == 4
    assert all(
        len(set(idx[j : j + 32000]) & set(range(sum(lengths[:-1]))))
        == plan["blocks"][j // 32000]["draws"]
        for j in range(0, draws, 32000)
    )
    counts = Counter(idx)
    offset = 0
    for i, L in enumerate(lengths):
        assert not any(k in counts for k in range(offset + L - 9, offset + L))
        if (
            i in (2, 3)
            and plan["requested"] >= plan["available"] + plan["fresh_repairs"]
        ):
            assert all(counts[j] == 2 for j in range(offset, offset + L - 9))
        offset += L
    if number > 3:
        with pytest.raises(ValueError, match="training budget"):
            frame_plan(
                lengths,
                src,
                160000,
                seed=45,
                fractions=None,
                phases=src,
                intervals=intervals,
                hgi=True,
                balanced=True,
                retention=True,
                coverage=policy(cfg, number),
            )
    plan["duplicate_draws"] += 1
    with pytest.raises(ValueError):
        verify(plan, cfg)


@pytest.mark.parametrize("last", [3, 4])
def test_parent_continuation(tmp_path, last):
    for n in range(1, last + 1):
        folder = tmp_path / f"round_{n}"
        rel = dict(
            round=n,
            policy=f"p{n}",
            harness=f"h{n}",
            selected=[],
            parent_policy=f"p{n - 1}",
            parent="deployed" if n == 3 else f"h{n - 1}",
            bridge_hash=digest({}),
        )
        complete = dict(
            round=n,
            policy=rel["policy"],
            harness=rel["harness"],
            selected=[],
            release_hash=digest(rel),
            replay_plan_hash=digest({}),
        )
        freeze(folder / "release.json", rel)
        freeze(folder / "complete.json", complete)
        if n == 2:
            freeze(
                folder / "deployed_parent.json",
                dict(
                    round=2,
                    step=3000,
                    policy="p2",
                    harness="deployed",
                    base_hash=digest(rel),
                    base_receipt=digest(complete),
                    all_patch_ids=list(range(8)),
                ),
            )
    for name in required(last):
        if not (tmp_path / name).is_file():
            freeze(tmp_path / name, {})
    parent = dict(
        seed=str(tmp_path),
        index_hash=digest(index(tmp_path, last)),
        round=last,
        policy=f"p{last}",
        harness=f"h{last}",
        rng_seed=7,
    )
    proto = SimpleNamespace(r2_upgrade=True, seed=7, rounds=last + 1, potential_seed="")
    assert validate(parent, proto) == index(tmp_path, last)
    with pytest.raises(ValueError):
        validate(dict(parent, policy="p1"), proto)


@pytest.mark.parametrize(
    "number,total,low,high,penalty",
    [(4, 224000, 56000, 134400, 11200), (5, 288000, 72000, 172800, 14400)],
)
def test_round_limits(number, total, low, high, penalty):
    from evoreflex.evolve.v3.training import v41_steps

    cfg = dict(coverage_sampling=True, protocol=dict(rounds=number))
    assert v41_steps("fixed800", cfg) * 32 == total
    assert v41_steps("fixed800", dict(cfg, coverage_sampling=False)) == 5000
    with pytest.raises(ValueError):
        v41_steps("fixed800", dict(cfg, train_steps=5000))
    assert budget(1000, 0, 0, draws=total) == low
    assert budget(80000, 10000, 0, draws=total) == 90000
    assert budget(total, 0, 0, draws=total) == high
    assert budget(total, 0, 5, draws=total) == high - penalty


@pytest.mark.parametrize("number,steps", [(4, 7000), (5, 9000)])
def test_collection_profile(number, steps):
    from pathlib import Path
    from evoreflex.evolve.v3.contracts import read, TASKS
    from evoreflex.evolve.v3.sampling import build_plan
    from evoreflex.evolve.v3.training import training_recipe
    from evoreflex.evolve.v42 import Protocol

    profile = read(Path(__file__).resolve().parents[1] / "configs/collection.json")
    fields = dict(profile["protocol"], rounds=number)
    proto = Protocol(**fields)
    plan = build_plan(number, proto, [])
    assert len(plan["cases"]) == 320 and proto.s1_first_recovery_steps == 400
    for task in TASKS:
        rows = [r for r in plan["cases"] if tuple(r["key"][:2]) == task]
        assert len({r["key"][2] for r in rows}) == 4
        assert all(r["key"][2] in range(10) and r["key"][3] == 7 for r in rows)
        assert Counter((r["reason"], r["start_mode"]) for r in rows) == Counter(
            (reason, mode)
            for reason in ("coverage", "difficulty")
            for mode in ("s1_first", "hybrid")
        )
    cfg = dict(protocol=fields, hgi=profile["hgi"], coverage_sampling=True)
    recipe = training_recipe(True, cfg)
    assert all(recipe[k] == v for k, v in profile["data"].items())
    assert recipe["retention_allocation"] == ALLOCATION
    assert recipe["steps"] == steps and recipe["replay_episodes"] == 800
