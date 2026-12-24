"""OpenPI optimizer loop for EvoReflex S1 consolidation.

Adapted from Physical Intelligence's OpenPI scripts/train.py.
https://github.com/Physical-Intelligence/openpi
The upstream code is covered by Apache-2.0 (see third_party/openpi/LICENSE).
EvoReflex adds frozen frame schedules, Fisher regularization, handoff-weighted
imitation, an auxiliary autonomy head and checkpoint-level diagnostics.
"""

import dataclasses
import functools
import json
import logging
import os
import pathlib
from typing import Any

import etils.epath as epath
import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax
import jax.experimental
import jax.numpy as jnp
import numpy as np
import openpi.models.model as _model
import openpi.shared.array_typing as at
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
import openpi.training.optimizer as _optimizer
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
import openpi.training.weight_loaders as _weight_loaders
import optax
import tqdm_loggable.auto as tqdm
from flax.training import common_utils


def init_logging():
    """Custom logging format for better readability."""
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        logger.addHandler(logging.StreamHandler())
    logger.handlers[0].setFormatter(formatter)


def _load_weights_and_validate(loader: _weight_loaders.WeightLoader, params_shape: at.Params) -> at.Params:
    """Loads and validates the weights. Returns a loaded subset of the weights."""
    loaded_params = loader.load(params_shape)
    at.check_pytree_equality(expected=params_shape, got=loaded_params, check_shapes=True, check_dtypes=True)

    # Remove jax.ShapeDtypeStruct from the loaded params. This makes sure that only the loaded params are returned.
    return traverse_util.unflatten_dict(
        {
            k: v
            for k, v in traverse_util.flatten_dict(loaded_params).items()
            if not isinstance(v, jax.ShapeDtypeStruct)
        }
    )


@at.typecheck
def init_train_state(
    config: _config.TrainConfig,
    init_rng: at.KeyArrayLike,
    mesh: jax.sharding.Mesh,
    *,
    resume: bool,
    with_head: bool = False,
) -> tuple[training_utils.TrainState, Any]:
    tx = _optimizer.create_optimizer(config.optimizer, config.lr_schedule, weight_decay_mask=None)

    def init(rng: at.KeyArrayLike, partial_params: at.Params | None = None) -> training_utils.TrainState:
        rng, model_rng = jax.random.split(rng)
        # initialize the model (and its parameters).
        model = config.model.create(model_rng)

        # Merge the partial params into the model.
        if partial_params is not None:
            graphdef, state = nnx.split(model)
            # This will produce an error if the partial params are not a subset of the state.
            state.replace_by_pure_dict(partial_params)
            model = nnx.merge(graphdef, state)

        params = nnx.state(model)
        # Convert frozen params to bfloat16.
        params = nnx_utils.state_map(
            params, config.freeze_filter, lambda p: p.replace(p.value.astype(jnp.bfloat16))
        )

        optimizer_state = tx.init(params.filter(config.trainable_filter))
        if with_head:
            from openpi.models import gemma

            from evoreflex.evolve.v4.autonomy import head_state

            width = gemma.get_config(config.model.paligemma_variant).width
            optimizer_state = head_state(optimizer_state, width, jax.random.fold_in(rng, 17))
        return training_utils.TrainState(
            step=0,
            params=params,
            model_def=nnx.graphdef(model),
            tx=tx,
            opt_state=optimizer_state,
            ema_decay=config.ema_decay,
            ema_params=None if config.ema_decay is None else params,
        )

    train_state_shape = jax.eval_shape(init, init_rng)
    state_sharding = sharding.fsdp_sharding(train_state_shape, mesh, log=True)

    if resume:
        return train_state_shape, state_sharding

    partial_params = _load_weights_and_validate(config.weight_loader, train_state_shape.params.to_pure_dict())
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    # Initialize the train state and mix in the partial params.
    train_state = jax.jit(
        init,
        donate_argnums=(1,),  # donate the partial params buffer.
        in_shardings=replicated_sharding,
        out_shardings=state_sharding,
    )(init_rng, partial_params)

    return train_state, state_sharding


# Elastic weight consolidation (EWC) toward the previous round鈥檚 weights.
# EVOREFLEX_EWC_LAMBDA > 0 enables it; the diagonal Fisher is estimated from squared gradients on
# EVOREFLEX_EWC_BATCHES batches at the initial (anchor) weights and normalised to mean 1, so
# penalty = lambda * mean_i F_i (theta_i - theta*_i)^2 over all trainable parameters.
EWC_LAMBDA = float(os.environ.get("EVOREFLEX_EWC_LAMBDA", "0"))
EWC_BATCHES = int(os.environ.get("EVOREFLEX_EWC_BATCHES", "50"))


def _trainable_dict(config, model):
    return nnx.state(model, config.trainable_filter).to_pure_dict()


def fisher_step(config, rng, state, batch, fisher):
    model = nnx.merge(state.model_def, state.params)
    model.train()

    def loss_fn(model, rng, observation, actions):
        return jnp.mean(model.compute_loss(rng, observation, actions, train=True))

    observation, actions = batch
    diff_state = nnx.DiffState(0, config.trainable_filter)
    grads = nnx.grad(loss_fn, argnums=diff_state)(model, rng, observation, actions)
    return jax.tree.map(lambda f, g: f + jnp.square(g.astype(jnp.float32)), fisher, grads.to_pure_dict())


@at.typecheck
def train_step(
    config: _config.TrainConfig,
    rng: at.KeyArrayLike,
    state: training_utils.TrainState,
    batch: tuple[_model.Observation, _model.Actions],
    ewc: Any = None,
    hgi: Any = None,
    *,
    compact: bool = False,
) -> tuple[training_utils.TrainState, dict[str, at.Array]]:
    model = nnx.merge(state.model_def, state.params)
    model.train()

    @at.typecheck
    def loss_fn(
        model: _model.BaseModel,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        actions: _model.Actions,
    ):
        if compact:
            from evoreflex.evolve.adaptation.fast_views import loss as compact_loss

            chunked_loss = compact_loss(model, rng, observation, actions, "compact")
        else:
            chunked_loss = model.compute_loss(rng, observation, actions, train=True)
        if hgi is None:
            loss = jnp.mean(chunked_loss)
        else:
            weights, _ = hgi
            # OpenPI reduces action dimensions only; broadcast over the action horizon.
            loss = jnp.mean(chunked_loss * weights[:, None])
        if ewc is None:
            return loss, (loss, jnp.zeros(()))
        cur = _trainable_dict(config, model)
        anchor, fisher, n = ewc
        sq = jax.tree.map(
            lambda c, a, f: jnp.sum(f * jnp.square(c.astype(jnp.float32) - a)), cur, anchor, fisher
        )
        pen = sum(jax.tree.leaves(sq)) / n
        return loss + EWC_LAMBDA * pen, (loss, pen)

    train_rng = jax.random.fold_in(rng, state.step)
    observation, actions = batch

    # Filter out frozen params.
    diff_state = nnx.DiffState(0, config.trainable_filter)
    (_, (loss, ewc_pen)), grads = nnx.value_and_grad(loss_fn, argnums=diff_state, has_aux=True)(
        model, train_rng, observation, actions
    )

    params = state.params.filter(config.trainable_filter)
    head_state = state.opt_state if hasattr(state.opt_state, "head_opt") else None
    auto_loss = jnp.zeros(())
    if hgi is not None and hgi[1] is not None:
        from evoreflex.evolve.v4.autonomy import joint_grads

        grads, head_state, auto_loss = joint_grads(model, diff_state, hgi[1], grads, head_state)
    base_state = head_state.base if head_state is not None else state.opt_state
    updates, new_opt_state = state.tx.update(grads, base_state, params)
    if head_state is not None:
        new_opt_state = head_state._replace(base=new_opt_state)
    new_params = optax.apply_updates(params, updates)

    # Update the model in place and return the new full state.
    nnx.update(model, new_params)
    new_params = nnx.state(model)

    new_state = dataclasses.replace(state, step=state.step + 1, params=new_params, opt_state=new_opt_state)
    if state.ema_decay is not None:
        new_state = dataclasses.replace(
            new_state,
            ema_params=jax.tree.map(
                lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new,
                state.ema_params,
                new_params,
            ),
        )

    # Filter out params that aren't kernels.
    kernel_params = nnx.state(
        model,
        nnx.All(
            nnx.Param,
            nnx.Not(nnx_utils.PathRegex(".*/(bias|scale|pos_embedding|input_embedding)")),
            lambda _, x: x.value.ndim > 1,
        ),
    )
    info = {
        "loss": loss,
        "ewc_pen": ewc_pen,
        "ewc_weighted": EWC_LAMBDA * ewc_pen,
        "grad_norm": optax.global_norm(grads),
        "param_norm": optax.global_norm(kernel_params),
    }
    if hgi is not None:
        scale = hgi[1][-1] if hgi[1] is not None else 0.0
        info.update(
            autonomy_bce=auto_loss,
            autonomy_updates=jnp.asarray(float(hgi[1] is not None)),
            hgi_mean_weight=jnp.mean(hgi[0]),
            total_loss=loss + EWC_LAMBDA * ewc_pen + scale * auto_loss,
        )
    return new_state, info


def main(
    config: _config.TrainConfig, *, lengths, plans, hgi=None, monitor=None, compact=False, audit_state=None
):
    """Train from immutable frame plans and resume from the last complete checkpoint."""
    init_logging()

    if (
        jax.process_count() != 1
        or jax.device_count() != 2
        or jax.local_device_count() != 2
        or any(d.platform != "gpu" for d in jax.devices())
        or config.fsdp_devices != 1
        or config.batch_size != 32
        or len(plans["train"]) != config.num_train_steps * config.batch_size
    ):
        raise RuntimeError("S1 training requires a single process, two local GPUs and a global batch of 32")
    if "JAX_COMPILATION_CACHE_DIR" not in os.environ:
        jax.config.update("jax_compilation_cache_dir", str(epath.Path("~/.cache/jax").expanduser()))

    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)

    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir,
        keep_period=config.keep_period,
        overwrite=config.overwrite,
        resume=config.resume,
    )

    from evoreflex.evolve.v3.frame_sampling import make_loader

    data_loader = make_loader(config, data_sharding, dict(lengths=lengths, indices=plans["fisher"]))
    data_iter = iter(data_loader)
    batch = next(data_iter)

    def audit_batch(value, phase):
        actions = value[1]
        sizes = [int(s.data.shape[0]) for s in actions.addressable_shards]
        if (
            actions.shape[0] != 32
            or sizes != [16, 16]
            or not actions.sharding.is_equivalent_to(data_sharding, actions.ndim)
        ):
            raise ValueError(f"Unexpected {phase} action partitions {sizes}")
        logging.info(
            "Verified %s on %s, local batch sizes %s", phase, os.environ["CUDA_VISIBLE_DEVICES"], sizes
        )

    audit_batch(batch, "Fisher")
    logging.info(f"Initialized data loader:\n{training_utils.array_tree_to_info(batch)}")

    use_head = hgi is not None and bool(hgi["schedule"])
    train_state, train_state_sharding = init_train_state(
        config, init_rng, mesh, resume=resuming, with_head=use_head
    )
    if audit_state is not None:
        audit_state(train_state)
    jax.block_until_ready(train_state)
    logging.info(f"Initialized train state:\n{training_utils.array_tree_to_info(train_state.params)}")

    if resuming:
        train_state = _checkpoints.restore_state(checkpoint_manager, train_state, data_loader)

    ewc = None
    ewc_dir = pathlib.Path(str(config.checkpoint_dir)) / "v3_ewc"
    ewc_ready = ewc_dir / "ready.json"
    if EWC_LAMBDA > 0 and ewc_ready.exists():
        receipt = json.loads(ewc_ready.read_text())
        from evoreflex.evolve.v3.contracts import file_hash

        if receipt["lambda"] != EWC_LAMBDA or receipt["batches"] != EWC_BATCHES:
            raise ValueError("Frozen EWC contract changed")
        if file_hash(ewc_dir / "arrays.npz") != receipt["arrays_hash"]:
            raise ValueError("Frozen EWC anchor/Fisher bytes changed")
        with np.load(ewc_dir / "arrays.npz", allow_pickle=False) as saved:
            anchor = traverse_util.unflatten_dict(
                {tuple(key): jnp.asarray(saved[f"a{i}"]) for i, key in enumerate(receipt["keys"])}
            )
            fisher = traverse_util.unflatten_dict(
                {tuple(key): jnp.asarray(saved[f"f{i}"]) for i, key in enumerate(receipt["keys"])}
            )
        ewc = (anchor, fisher, receipt["n"])
    elif EWC_LAMBDA > 0 and resuming:
        raise ValueError(
            "Resumed training lacks frozen EWC anchor/Fisher; refusing unregularized continuation"
        )
    elif EWC_LAMBDA > 0:
        pfisher = jax.jit(functools.partial(fisher_step, config))
        model0 = nnx.merge(train_state.model_def, train_state.params)
        anchor = jax.tree.map(
            lambda x: jnp.array(x, dtype=jnp.float32, copy=True), _trainable_dict(config, model0)
        )
        fisher = jax.tree.map(jnp.zeros_like, anchor)
        frng = jax.random.key(1234)
        for i in range(EWC_BATCHES):
            with sharding.set_mesh(mesh):
                fisher = pfisher(jax.random.fold_in(frng, i), train_state, batch, fisher)
            if i + 1 < EWC_BATCHES:
                batch = next(data_iter)
        leaves = jax.tree.leaves(fisher)
        n = float(sum(x.size for x in leaves))
        mean_f = sum(float(jnp.sum(x)) for x in leaves) / n
        if not np.isfinite(mean_f) or mean_f <= 0:
            raise ValueError("Fisher estimate is zero or nonfinite")
        fisher = jax.tree.map(lambda f: f / mean_f, fisher)
        ewc = (anchor, fisher, n)
        ewc_dir.mkdir(parents=True, exist_ok=True)
        a_flat, f_flat = traverse_util.flatten_dict(anchor), traverse_util.flatten_dict(fisher)
        keys = sorted(a_flat)
        arrays = {
            **{f"a{i}": np.asarray(a_flat[k]) for i, k in enumerate(keys)},
            **{f"f{i}": np.asarray(f_flat[k]) for i, k in enumerate(keys)},
        }
        temporary = ewc_dir / "arrays.tmp.npz"
        np.savez(temporary, **arrays)
        temporary.replace(ewc_dir / "arrays.npz")
        from evoreflex.evolve.v3.contracts import file_hash, freeze

        freeze(
            ewc_ready,
            {
                "keys": keys,
                "n": n,
                "lambda": EWC_LAMBDA,
                "batches": EWC_BATCHES,
                "arrays_hash": file_hash(ewc_dir / "arrays.npz"),
            },
        )
        logging.info(
            f"EWC on: lambda={EWC_LAMBDA}, fisher from {EWC_BATCHES} batches, {int(n)} params, raw mean F={mean_f:.3e}"
        )
        del model0

    ptrain_step = jax.jit(
        functools.partial(train_step, config, compact=compact),
        in_shardings=(
            replicated_sharding,
            train_state_sharding,
            data_sharding,
            replicated_sharding,
            replicated_sharding,
        ),
        out_shardings=(train_state_sharding, replicated_sharding),
        donate_argnums=(1,),
    )

    start_step = int(train_state.step)
    if monitor is not None:
        with sharding.set_mesh(mesh):
            monitor.start(start_step, config, train_state, train_state_sharding.params, data_sharding)
    if start_step < config.num_train_steps:
        data_loader = make_loader(
            config,
            data_sharding,
            dict(lengths=lengths, indices=plans["train"]),
            offset=start_step * config.batch_size,
        )
        if compact:
            from evoreflex.evolve.adaptation.fast_views import prepare

            prepare(data_loader, "compact")
        data_iter = iter(data_loader)
    pbar = tqdm.tqdm(
        range(start_step, config.num_train_steps),
        initial=start_step,
        total=config.num_train_steps,
        dynamic_ncols=True,
    )

    infos = []
    for step in pbar:
        batch = next(data_iter)
        if step == start_step:
            audit_batch(batch, "train")
        extra = None
        if hgi is not None:
            lo = step * config.batch_size
            weights = np.asarray(hgi["weights"][lo : lo + config.batch_size], dtype=np.float32)
            if len(weights) != config.batch_size:
                raise ValueError("HGI weight / action draw mismatch")
            label = hgi["schedule"].get(step)
            auxiliary = None if label is None else (*hgi["labels"][label], np.float32(hgi["coefficient"]))
            extra = (weights, auxiliary)
        with sharding.set_mesh(mesh):
            train_state, info = ptrain_step(train_rng, train_state, batch, ewc, extra)
        infos.append(info)
        completed = step + 1
        log_step = completed if monitor is not None else step
        if log_step % config.log_interval == 0 or (config.save_interval == 1000 and completed % 1000 == 0):
            stacked_infos = common_utils.stack_forest(infos)
            reduced_info = jax.device_get(jax.tree.map(jnp.mean, stacked_infos))
            info_str = ", ".join(f"{k}={v:.4f}" for k, v in reduced_info.items())
            pbar.write(f"Step {log_step}: {info_str}")

            if config.save_interval == 1000 and not all(np.isfinite(float(v)) for v in reduced_info.values()):
                raise FloatingPointError("Nonfinite training metrics")
            if monitor is not None:
                monitor.train(completed, reduced_info, len(infos))
            infos = []
        save = (
            (step + 1) % 1000 == 0
            if config.save_interval == 1000
            else step % config.save_interval == 0 and step > start_step
        )
        if save or step == config.num_train_steps - 1:
            _checkpoints.save_state(checkpoint_manager, train_state, data_loader, step)
            if monitor is not None:
                checkpoint_manager.wait_until_finished()
                with sharding.set_mesh(mesh):
                    monitor.checkpoint(completed, train_state)

    logging.info("Waiting for checkpoint manager to finish")
    checkpoint_manager.wait_until_finished()
    checkpoint_manager.close()
    if use_head:
        from evoreflex.evolve.v4.autonomy import export_head

        return export_head(
            config.checkpoint_dir / str(config.num_train_steps - 1),
            train_state.opt_state,
            len(hgi["schedule"]),
        )


if __name__ == "__main__":
    raise SystemExit("Run scripts/train_v3.py with a frozen frame schedule")
