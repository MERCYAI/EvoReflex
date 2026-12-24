"""Process-local OpenPI configuration. Never edit an installed OpenPI checkout."""
from __future__ import annotations

import dataclasses
from pathlib import Path

from .training import RECIPE


def install_ranks():
    import openpi.models.gemma as gemma
    if getattr(gemma.get_config, "evoreflex_v3", False):
        return
    original = gemma.get_config
    def get_config(variant):
        config = original(variant)
        rank = {"gemma_2b_lora": 256, "gemma_300m_lora": 512}.get(variant)
        if rank is None:
            return config
        return dataclasses.replace(config, lora_configs={name: dataclasses.replace(value, rank=rank, alpha=float(rank))
                                                        for name, value in config.lora_configs.items()})
    get_config.evoreflex_v3 = True
    gemma.get_config = get_config


def build_config(checkpoint, *, repo_id=None, output=None, experiment="v3", resume=False, recipe=None):
    import flax.nnx as nnx
    import openpi.shared.nnx_utils as nnx_utils
    from openpi.training import config as configs, optimizer, weight_loaders
    from openpi.models.pi0_config import Pi0Config
    install_ranks()
    recipe = RECIPE if recipe is None else recipe
    base = configs.get_config("pi05_libero")
    model = Pi0Config(pi05=True, paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora",
                      action_horizon=RECIPE["action_chunk_steps"])
    result = dataclasses.replace(base, name="evoreflex_v3", model=model,
        freeze_filter=nnx.Not(nnx_utils.PathRegex(".*lora.*")),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(Path(checkpoint) / "params")),
        num_train_steps=recipe["steps"], batch_size=recipe["batch_size"], ema_decay=None, wandb_enabled=False,
        lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=recipe["warmup_steps"], peak_lr=recipe["peak_lr"],
                                                 decay_steps=recipe["steps"], decay_lr=recipe["end_lr"]),
        optimizer=optimizer.AdamW(clip_gradient_norm=recipe["gradient_clip"]),
        save_interval=recipe.get("save_interval", 100), log_interval=100,
        # Orbax tests the zero-based index (999, 1999, ...), not the update count.
        # Protect every scheduled fixed800 save from OpenPI's latest-only cleanup.
        keep_period=1 if recipe.get("replay_mode") == "fixed800" else base.keep_period,
        exp_name=experiment, resume=resume)
    if repo_id is not None:
        result = dataclasses.replace(result, data=configs.LeRobotLiberoDataConfig(repo_id=repo_id,
            base_config=configs.DataConfig(prompt_from_task=True), extra_delta_transform=False,
            assets=configs.AssetsConfig(assets_dir=str(Path(checkpoint) / "assets"), asset_id="physical-intelligence/libero")))
    if output is not None:
        result = dataclasses.replace(result, checkpoint_base_dir=str(output))
    return result


def audit_trainable(config, train_state):
    """Inspect the actual initialized parameter tree, not just a requested rank flag."""
    from flax import traverse_util
    from openpi.models import gemma
    tree = train_state.params.filter(config.trainable_filter).to_pure_dict()
    flat = traverse_util.flatten_dict(tree)
    if not flat or any("lora" not in "/".join(map(str, key)).lower() for key in flat):
        raise ValueError("Trainable tree contains non-LoRA parameters or is empty")
    if any("img" in "/".join(map(str, key)).lower() for key in flat):
        raise ValueError("Vision encoder must remain frozen")
    counts = {256: 0, 512: 0}
    for key, value in flat.items():
        name = "/".join(map(str, key)).lower()
        expected = 512 if ("_1/" in name or "_1" == str(key[-2])) else 256
        # OpenPI's stacked expert leaves carry a _1 suffix; both A/B factors must contain rank.
        if expected not in value.shape:
            raise ValueError(f"Unexpected LoRA factor shape: {name} {value.shape}; expected rank {expected}")
        counts[expected] += 1
    if not all(counts.values()):
        raise ValueError("Both VLM and action-expert LoRA factors must be present")
    for variant, rank in (("gemma_2b_lora", 256), ("gemma_300m_lora", 512)):
        if any(v.rank != rank for v in gemma.get_config(variant).lora_configs.values()):
            raise ValueError("Model factory rank differs from execution contract")
    return dict(lora_only=True, vision_frozen=True, ranks_verified=True, parameter_leaves=len(flat), rank_leaf_counts=counts)
