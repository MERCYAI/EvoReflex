"""The default command only reads the bundled reference profile."""

import json
from pathlib import Path

import pytest

from evoreflex import cli


@pytest.mark.parametrize(("number", "steps"), [(4, 7000), (5, 9000)])
def test_round_plan(number, steps, capsys, monkeypatch, tmp_path):
    config = cli.read(cli.EXAMPLE)
    config["protocol"]["rounds"] = number
    config["train_steps"] = steps
    path = tmp_path / "input.json"
    path.write_text(json.dumps(config), encoding="utf8")
    monkeypatch.chdir(tmp_path)
    cli.main(["--config", str(path)])
    plan = json.loads(capsys.readouterr().out)
    assert "version" not in plan
    assert plan["training"]["retention_allocation"] == "coverage"
    assert not plan["experiment_started"] and not plan["live_enabled"]
    assert plan["parent_round"] == number - 1
    assert plan["discovery_cases"] == 320
    assert plan["evaluation_protocol"] == "single_pass_v1"
    assert plan["checkpoint_step"] == steps
    assert plan["training"]["replay_episodes"] == 800
    assert plan["window_draws"] == steps * 32
    assert plan["max_hgi_continuations"] == 240
    assert list(Path.cwd().iterdir()) == [path]


@pytest.mark.parametrize("command", ["prepare", "run", "report"])
def test_disabled_by_default(command, tmp_path, capsys):
    args = [command]
    if command == "prepare":
        args.extend(["--parent-run", str(tmp_path)])
    with pytest.raises(SystemExit):
        cli.main(args)
    assert "live_enabled" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_reject_mismatched_recipe_or_embedded_secrets():
    config = cli.read(cli.EXAMPLE)
    for bad in [
        dict(train_steps=5000),
        dict(coverage_sampling=False),
        dict(api_key="example"),
        dict(environment={config["api_key_env"]: "example"}),
        dict(s1_selection="loss"),
        dict(hgi=dict(config["hgi"], enabled=False)),
    ]:
        with pytest.raises(ValueError):
            cli.validate_config(dict(config, **bad))


def test_missing_parent_stops_before_writes(tmp_path):
    parent = tmp_path / "parent"
    parent.mkdir()
    stage = tmp_path / "r4"
    config = dict(
        cli.read(cli.EXAMPLE),
        live_enabled=True,
        experiment_root=str(stage / "evoreflex_live"),
    )
    with pytest.raises(ValueError, match="R3 parent"):
        cli.prepare(config, parent)
    assert not stage.exists()


def test_archived_config_keeps_original_fields():
    config = cli.read(cli.EXAMPLE)
    archived = config.copy()
    for current, historical in [
        ("train_steps", "v43_train_steps"),
        ("retention", "v43_retention"),
        ("coverage_sampling", "v43_sampling"),
    ]:
        archived[historical] = archived.pop(current)
    before = cli.digest(archived)
    assert cli.describe(archived, cli.validate_config(archived)) == cli.describe(
        config, cli.validate_config(config)
    )
    assert cli.training_recipe(True, archived) == cli.training_recipe(True, config)
    assert cli.digest(archived) == before
    with pytest.raises(ValueError, match="Duplicate configuration"):
        cli.validate_config(dict(archived, train_steps=5000))
