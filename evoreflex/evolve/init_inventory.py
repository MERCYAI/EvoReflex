"""Bind an audited LIBERO initial-state extension to every subsequent collection.

This checks the generator's pinned manifest and file bytes without deserializing
state tensors. Physical restoration/uniqueness are the generator's audit; this
module prevents a different config or changed files from silently replacing it.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re

import yaml


def libero_config_path(root):
    return Path(os.environ.get("EVOREFLEX_LIBERO_CONFIG_PATH") or Path(root) / "libero_pro_config").expanduser().resolve()


def configure_libero(root):
    path = libero_config_path(root)
    os.environ["LIBERO_CONFIG_PATH"] = str(path)
    return path


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError("initial-state inventory: " + message)


def _checked_file(path, digest):
    _require(isinstance(path, str) and Path(path).is_absolute(), "file paths must be absolute")
    _require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest), "invalid SHA256")
    actual = Path(path).resolve(strict=True)
    _require(actual.is_file() and _sha(actual) == digest, f"file hash differs: {path}")
    return actual


def validate_initial_state_inventory(root):
    """Return only public path/hash metadata, or None for the legacy no-manifest mode."""
    manifest_name = os.environ.get("EVOREFLEX_INIT_MANIFEST")
    manifest_sha = os.environ.get("EVOREFLEX_INIT_MANIFEST_SHA256")
    if not manifest_name and not manifest_sha:
        return None
    _require(bool(manifest_name) and bool(manifest_sha), "manifest path and pinned SHA256 are required together")
    manifest = _checked_file(manifest_name, manifest_sha)
    data = json.loads(manifest.read_text(encoding="utf-8"))
    _require(data.get("schema_version") == 1 and data.get("status") == "complete"
             and data.get("purpose") == "independent_confirmation_extension", "complete production manifest required")
    _require(data.get("original_count") == 50 and type(data.get("total_count")) is int
             and data["total_count"] >= 130 and data.get("task_count") == 80, "production inventory must cover 80 tasks and at least 130 states")
    _require(data.get("algorithm") == "bddl_fixed_fixture_reset_restore_v3", "unknown generator algorithm")
    _require(isinstance(data.get("fixture_sampling"), str) and bool(data["fixture_sampling"].strip()),
             "missing fixed-fixture sampling description")
    bookkeeping = data.get("reset_bookkeeping")
    _require(isinstance(bookkeeping, dict)
             and bookkeeping.get("method") == "restore_constructor_lists_before_native_reset"
             and bookkeeping.get("lists") == ["object_property_initializers", "tracking_object_states_change"]
             and type(bookkeeping.get("runtime_seed")) is int and bookkeeping["runtime_seed"] == 7
             and bookkeeping.get("comparison") == "fresh_constructor_then_one_native_reset",
             "missing or incompatible reset bookkeeping audit")
    source_config = data["source_config"]
    output_config = data["output_config"]
    source_config_path = _checked_file(source_config["path"], source_config["sha256"])
    output_config_path = _checked_file(output_config["path"], output_config["sha256"])
    config_dir = libero_config_path(root)
    _require((config_dir / "config.yaml").resolve(strict=True) == output_config_path, "active LIBERO config is not the audited output config")
    _require(Path(os.environ.get("LIBERO_CONFIG_PATH", str(config_dir))).expanduser().resolve() == config_dir,
             "active LIBERO_CONFIG_PATH differs from the explicit configuration")
    old_config = yaml.safe_load(source_config_path.read_text(encoding="utf-8"))
    new_config = yaml.safe_load(output_config_path.read_text(encoding="utf-8"))
    _require(isinstance(old_config, dict) and isinstance(new_config, dict), "LIBERO configs must be mappings")
    source_root = Path(data["source_init_states_root"]).resolve(strict=True)
    output_root = Path(data["output_init_states_root"]).resolve(strict=True)
    _require(Path(old_config["init_states"]).resolve(strict=True) == source_root
             and Path(new_config["init_states"]).resolve(strict=True) == output_root, "config init_states root differs from manifest")
    _require({k: v for k, v in old_config.items() if k != "init_states"}
             == {k: v for k, v in new_config.items() if k != "init_states"}, "extension changed config fields beyond init_states")
    _checked_file(data["generator"]["path"], data["generator"]["sha256"])
    _require(bool(data.get("source_code")), "missing generator source audit")
    for name, digest in data["source_code"].items():
        _checked_file(name, digest)
    tasks, files = data["tasks"], data["files"]
    expected = {(f"libero_{suite}_{kind}", task) for suite in ("spatial", "object", "goal", "10")
                for kind in ("swap", "task") for task in range(10)}
    _require(len(tasks) == 80 and {(task["suite"], task["task_id"]) for task in tasks} == expected,
             "task inventory is not the complete 80-task protocol")
    _require(len(files) == 80 and {task["relative_path"] for task in tasks} == set(files), "task/file inventory differs")
    for task in tasks:
        _checked_file(task["bddl_path"], task["bddl_sha256"])
    added = data["total_count"] - 50
    for relative, item in files.items():
        relative_path = Path(relative)
        _require(not relative_path.is_absolute() and ".." not in relative_path.parts, "unsafe relative initial-state path")
        source = _checked_file(item["source_path"], item["source_sha256"])
        destination = _checked_file(item["destination_path"], item["destination_sha256"])
        _require(source == (source_root / relative_path).resolve(strict=True)
                 and destination == (output_root / relative_path).resolve(strict=True), "initial-state file is outside its declared mapping")
        shape = item["shape"]
        _require(len(shape) == 2 and shape[0] == data["total_count"] and type(shape[1]) is int and shape[1] > 0,
                 "invalid state shape")
        validation = item["validation"]
        replay_error = item.get("maximum_replay_world_error")
        _require(type(replay_error) in (int, float) and math.isfinite(replay_error) and 0 <= replay_error <= 1e-10,
                 "physical-state replay error exceeds the audited bound")
        _require(all(validation.get(key) == added for key in ("restored", "finite", "not_already_successful", "unique_new"))
                 and validation.get("model_static_matches") is True, "incomplete physical-state audit")
        fresh = item.get("fresh_replay")
        # All new states retain the restoration audit above. The v3 generator
        # independently checks first/middle/last in fresh environments as well.
        _require(isinstance(fresh, dict)
                 and fresh.get("indices") == [50, 50 + added // 2, data["total_count"] - 1]
                 and all(type(index) is int for index in fresh["indices"])
                 and type(fresh.get("count")) is int and fresh["count"] == 3
                 and fresh.get("model_static_matches") is True
                 and type(fresh.get("settling_steps")) is int and fresh["settling_steps"] == 10,
                 "incomplete fresh-environment replay audit")
        for name in ("maximum_state_error", "maximum_world_error"):
            error = fresh.get(name)
            _require(type(error) in (int, float) and math.isfinite(error) and 0 <= error <= 1e-10,
                     "fresh-environment replay error exceeds the audited bound")
        _require(all(type(fresh.get(name)) is int and fresh[name] >= 0 for name in
                     ("constructor_property_count", "runtime_property_count",
                      "constructor_tracking_count", "runtime_tracking_count")),
                 "missing fresh-environment reset bookkeeping counts")
        _require(len(item["original_row_sha256"]) == 50 and len(item["appended_row_sha256"]) == added
                 and len(item["physical_state_sha256"]) == data["total_count"]
                 and len(item["generation_seeds"]) == added, "incomplete per-state provenance")
    _require(_sha(manifest) == manifest_sha, "manifest changed during verification")
    return {"manifest_path": str(manifest), "manifest_sha256": manifest_sha,
            "config_path": str(output_config_path), "config_sha256": output_config["sha256"]}


def check_initial_state_inventory(root, expected):
    current = validate_initial_state_inventory(root)
    if current != expected:
        raise RuntimeError("initial-state inventory binding changed during the experiment")
    return current
