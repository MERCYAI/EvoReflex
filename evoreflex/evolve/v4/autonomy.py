"""OpenPI auxiliary readout. Its optimizer lives in train_state, not the policy parameter tree."""
from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from ..v3.contracts import file_hash, freeze

HEAD_TX = optax.chain(optax.clip_by_global_norm(1.), optax.adam(1.e-3))


def init_head(width, rng):
    # One extra feature is the fraction of the original action budget left.
    w = jax.random.normal(rng, (width + 1,)) * (0.01 / width**0.5)
    return {"w": w, "b": jnp.zeros(())}


class HeadState(NamedTuple):
    base: Any
    head: dict
    head_opt: Any
    count: Any


def head_state(base, width, rng):
    params = init_head(width, rng)
    return HeadState(base, params, HEAD_TX.init(params), jnp.zeros((), jnp.int32))


def logits(model, head, observation, remaining):
    """Only public prefix tokens; no target actions, future observations or success flag."""
    from openpi.models import model as api
    from openpi.models.pi0 import make_attn_mask
    obs = api.preprocess_observation(None, observation, train=False)
    tokens, mask, ar = model.embed_prefix(obs)
    (hidden, _), _ = model.PaliGemma.llm(
        [tokens, None], mask=make_attn_mask(mask, ar), positions=jnp.cumsum(mask, axis=1) - 1)
    # Mean-pool non-padding prefix tokens. Normalization keeps the readout well scaled.
    pooled = jnp.sum(hidden.astype(jnp.float32) * mask[..., None], axis=1) / jnp.maximum(mask.sum(1)[:, None], 1)
    pooled = pooled * jax.lax.rsqrt(jnp.mean(pooled**2, axis=-1, keepdims=True) + 1.e-6)
    features = jnp.concatenate([pooled, remaining[:, None]], axis=-1)
    return features @ head["w"] + head["b"]


def joint_grads(model, diff_state, aux, grads, state):
    """BCE reaches the trainable VLM LoRA; no BCE target enters the action objective."""
    import flax.nnx as nnx
    observation, remaining, target, scale = aux

    def bce(net, head):
        prediction = logits(net, head, observation, remaining)
        loss = optax.sigmoid_binary_cross_entropy(prediction, target).mean()
        return scale * loss, loss

    (_, loss), (shared, head_grad) = nnx.value_and_grad(
        bce, argnums=(diff_state, 1), has_aux=True)(model, state.head)
    grads = jax.tree.map(jnp.add, grads, shared)
    update, opt = HEAD_TX.update(head_grad, state.head_opt, state.head)
    return grads, state._replace(head=optax.apply_updates(state.head, update),
                                 head_opt=opt, count=state.count+1), loss


def load_labels(config, selected, labels):
    """Use the exact OpenPI inference transforms, including the original prompt and normalization."""
    import openpi.transforms as transforms
    from openpi.models.model import Observation
    from evoreflex.logs.schema import load_arrays
    data = config.data.create(config.assets_dirs, config.model)
    if data.norm_stats is None:
        raise ValueError("Missing OpenPI normalization for HGI")
    transform = transforms.compose([
        *data.data_transforms.inputs, transforms.Normalize(data.norm_stats, use_quantiles=data.use_quantile_norm),
        *data.model_transforms.inputs])
    rows = {row["event_id"]: row for row in selected}
    current, result = None, []
    for label in labels:
        row = rows[label["event_id"]]
        if current != row["event_id"]:
            if file_hash(row["arrays"]) != row["arrays_hash"]:
                raise ValueError("HGI label source changed")
            arrays = load_arrays(Path(row["source"]).parent, row["episode_id"])
            current = row["event_id"]
        t = label["t"]
        inputs = transform({"observation/"+k: arrays[k][t].copy() for k in ("image", "wrist_image", "state")}
                           | {"prompt": row["instruction"]})
        obs = Observation.from_dict(jax.tree.map(lambda x: np.asarray(x)[None, ...], inputs))
        result.append((obs, np.asarray([label["remaining"]], np.float32), np.asarray([label["target"]], np.float32)))
    return result


def export_head(folder, state, expected):
    if int(state.count) != expected:
        raise ValueError("Wrong number of HGI head updates")
    values = jax.device_get(state.head)
    if not all(np.isfinite(x).all() for x in values.values()):
        raise FloatingPointError("Nonfinite autonomy head")
    path = Path(folder) / "autonomy.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as prior:
            if any(not np.array_equal(prior[k], x) for k, x in values.items()):
                raise ValueError("Conflicting HGI export")
    else:
        import uuid
        tmp = path.with_name(uuid.uuid4().hex + ".npz")
        np.savez(tmp, **values)
        tmp.replace(path)
    signature = file_hash(path)
    freeze(path.with_suffix(".json"), dict(head_hash=signature, updates=expected, calibrated=False,
                                          representation="masked_prefix_rms_plus_remaining_v1"))
    return signature
