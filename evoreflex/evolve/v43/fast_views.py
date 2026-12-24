# Adapted from Physical Intelligence OpenPI (Apache-2.0, see third_party/openpi/LICENSE).
# EvoReflex changes the observation prefix and training loss for compact two-view inputs.
"""LIBERO pi0.5 optimizer for fixed800 SFT only. Original observation schema at evaluation."""

import functools
import numpy as np

LEFT = ("base_0_rgb", "left_wrist_0_rgb")
PAD = "right_wrist_0_rgb"
MODES = ("original", "compact", "vision", "stable")


def pack(batch, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "original":
        return batch
    masks = batch["image_mask"]
    if set(batch["image"]) != set(LEFT + (PAD,)) or set(masks) != set(batch["image"]):
        return batch
    n = len(batch["actions"])
    if (
        any(v.dtype != np.bool_ or v.shape != (n,) for v in masks.values())
        or masks[PAD].any()
        or not all(masks[k].all() for k in LEFT)
    ):
        return batch
    if any(
        batch[k] is not None for k in ("token_ar_mask", "token_loss_mask") if k in batch
    ):
        return batch
    out = dict(
        batch,
        image={k: batch["image"][k] for k in LEFT},
        image_mask={k: masks[k] for k in LEFT},
    )
    if mode == "compact":
        mask = batch["tokenized_prompt_mask"]
        if (
            mask.dtype != np.bool_
            or mask.shape != (n, 200)
            or mask.shape != batch["tokenized_prompt"].shape
        ):
            raise ValueError("Unexpected pi0.5 prompt format")
        # The last occupied column is authoritative even for a non-contiguous prompt mask.
        stop = next(size for size in (64, 96, 200) if not mask[:, size:].any())
        for name in ("tokenized_prompt", "tokenized_prompt_mask"):
            out[name] = np.ascontiguousarray(batch[name][:, :stop])
    return out


def collate(items, *, mode):
    from openpi.training.data_loader import _collate_fn

    return pack(_collate_fn(items), mode)


def prepare(loader, mode):
    from openpi.training.data_loader import _collate_fn

    torch = loader._data_loader.torch_loader
    if mode == "original":
        return
    if torch.collate_fn is not _collate_fn or torch._iterator is not None:
        raise RuntimeError("Expected original loader before its first iterator")
    torch.collate_fn = functools.partial(collate, mode=mode)


def prefix(net, obs, mode):
    import jax.numpy as jnp

    tokens, mask, ar = net.embed_prefix(obs)
    if mode != "stable":
        return tokens, mask, ar
    # Conservative mode keeps the original Gemma matrix sizes while skipping one masked vision forward.
    if tokens.shape[1] != 712:
        raise ValueError("LIBERO token layout changed")

    def slot(x, axis):
        s = list(x.shape)
        s[axis] = 256
        return jnp.concatenate(
            (
                jnp.take(x, jnp.arange(512), axis=axis),
                jnp.zeros(s, dtype=x.dtype),
                jnp.take(x, jnp.arange(512, 712), axis=axis),
            ),
            axis=axis,
        )

    return slot(tokens, 1), slot(mask, 1), slot(ar, 0)


def loss(net, rng, observation, actions, mode):
    if mode == "original" or set(observation.images) != set(LEFT):
        return net.compute_loss(rng, observation, actions, train=True)
    if mode not in MODES or not net.pi05 or net.action_horizon != 10:
        raise ValueError("Only pi0.5 LIBERO horizon 10")
    from .compact_loss import compute_loss

    return compute_loss(net, rng, observation, actions, train=True, mode=mode)
