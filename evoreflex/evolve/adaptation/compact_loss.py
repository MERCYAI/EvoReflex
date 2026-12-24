# Adapted from Physical Intelligence OpenPI (Apache-2.0, see third_party/openpi/LICENSE).
# EvoReflex changes the observation prefix and training loss for compact two-view inputs.
from __future__ import annotations
import jax, jax.numpy as jnp
from openpi.shared import array_typing as at
from openpi.models import model as _model
from openpi.models.pi0 import make_attn_mask
from .fast_views import LEFT, prefix


def compute_loss(
    self,
    rng: at.KeyArrayLike,
    observation: _model.Observation,
    actions: _model.Actions,
    *,
    train: bool = False,
    mode: str,
) -> at.Float[at.Array, "*b ah"]:  # noqa: F722 - jaxtyping shape
    preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
    observation = _model.preprocess_observation(
        preprocess_rng, observation, train=train, image_keys=LEFT
    )

    batch_shape = actions.shape[:-2]
    noise = jax.random.normal(noise_rng, actions.shape)
    time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
    time_expanded = time[..., None, None]
    x_t = time_expanded * noise + (1 - time_expanded) * actions
    u_t = noise - actions

    # one big forward pass of prefix + suffix at once
    prefix_tokens, prefix_mask, prefix_ar_mask = prefix(self, observation, mode)
    suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
        observation, x_t, time
    )
    input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
    ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
    attn_mask = make_attn_mask(input_mask, ar_mask)
    positions = jnp.cumsum(input_mask, axis=1) - 1
    (prefix_out, suffix_out), _ = self.PaliGemma.llm(
        [prefix_tokens, suffix_tokens],
        mask=attn_mask,
        positions=positions,
        adarms_cond=[None, adarms_cond],
    )
    v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

    return jnp.mean(jnp.square(v_t - u_t), axis=-1)
