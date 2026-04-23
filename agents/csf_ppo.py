from functools import partial
from typing import Any

import distrax
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import ml_collections
import numpy as np
import optax

from utils.encoders import GCEncoder, encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import ScalarParam


def _freeze_config(config):
    if hasattr(config, 'to_dict'):
        return flax.core.freeze(config.to_dict())
    return flax.core.freeze(dict(config))


def _orthogonal_init(scale):
    return jax.nn.initializers.orthogonal(scale)


def _unit_normalize(x):
    norms = jnp.linalg.norm(x, axis=-1, keepdims=True)
    return x / jnp.maximum(norms, 1e-6)


def _sample_or_mode(dist, seed, temperature):
    sampled_actions = dist.sample(seed=seed)
    mode_actions = dist.mode() if hasattr(dist, 'mode') else dist.mean()
    return jnp.where(jnp.asarray(temperature) <= 0, mode_actions, sampled_actions)


def _update_target_params(source_params, target_params, tau):
    return jax.tree_util.tree_map(
        lambda source, target: tau * source + (1.0 - tau) * target,
        source_params,
        target_params,
    )


def _aggregate_successor_features(successor_features, latents, q_agg):
    qs = jnp.einsum('ebd,bd->eb', successor_features, latents)
    if q_agg == 'min':
        min_indices = jnp.argmin(qs, axis=0)[None, :, None]
        successor_features = jnp.take_along_axis(successor_features, min_indices, axis=0).squeeze(axis=0)
        values = qs.min(axis=0)
    elif q_agg == 'mean':
        successor_features = successor_features.mean(axis=0)
        values = qs.mean(axis=0)
    else:
        raise NotImplementedError(f'Unsupported q_agg `{q_agg}`.')
    return successor_features, values, qs


def _tree_l2_norm(tree):
    leaves = [jnp.reshape(x, (-1,)) for x in jax.tree_util.tree_leaves(tree)]
    if not leaves:
        return jnp.array(0.0, dtype=jnp.float32)
    flat = jnp.concatenate(leaves, axis=0)
    return jnp.linalg.norm(flat)


def _effective_rank(vectors):
    if vectors.ndim != 2 or vectors.shape[0] <= 1:
        return jnp.array(0.0, dtype=jnp.float32)
    centered = vectors - vectors.mean(axis=0, keepdims=True)
    cov = centered.T @ centered / jnp.maximum(vectors.shape[0] - 1, 1)
    eigvals = jnp.clip(jnp.linalg.eigvalsh(cov), a_min=0.0)
    total = eigvals.sum()
    probs = jnp.where(total > 0.0, eigvals / total, eigvals)
    entropy = -jnp.sum(jnp.where(probs > 0.0, probs * jnp.log(probs + 1e-8), 0.0))
    return jnp.exp(entropy)


def _mean_offdiag_cosine(vectors):
    if vectors.ndim != 2 or vectors.shape[0] <= 1:
        return jnp.array(0.0, dtype=jnp.float32)
    normalized = vectors / jnp.maximum(jnp.linalg.norm(vectors, axis=-1, keepdims=True), 1e-6)
    cosine = normalized @ normalized.T
    mask = ~jnp.eye(vectors.shape[0], dtype=bool)
    mask_f = mask.astype(cosine.dtype)
    return (cosine * mask_f).sum() / jnp.maximum(mask_f.sum(), 1.0)


def _to_float_metrics(info):
    return {key: float(np.asarray(value)) for key, value in info.items()}


def _default_update_metrics():
    return {
        'loss': 0.0,
        'ppo/loss': 0.0,
        'policy_loss': 0.0,
        'value_loss': 0.0,
        'entropy': 0.0,
        'entropy_coef': 0.0,
        'old_approx_kl': 0.0,
        'approx_kl': 0.0,
        'clipfrac': 0.0,
        'std': 0.0,
        'alpha/loss': 0.0,
        'alpha/alpha': 0.0,
        'alpha/log_alpha': 0.0,
        'alpha/entropy': 0.0,
        'repr/repr_loss': 0.0,
        'repr/inner': 0.0,
        'repr/log_sum_exp': 0.0,
        'repr/update_norm': 0.0,
        'repr/update_to_param_ratio': 0.0,
        'raw_delta/magnitude_mean': 0.0,
        'raw_delta/magnitude_std': 0.0,
        'raw_delta/feature_std_mean': 0.0,
        'raw_delta/effective_rank': 0.0,
        'raw_delta/mean_offdiag_cosine': 0.0,
        'repr_delta/magnitude_mean': 0.0,
        'repr_delta/magnitude_std': 0.0,
        'repr_delta/feature_std_mean': 0.0,
        'repr_delta/effective_rank': 0.0,
        'repr_delta/mean_offdiag_cosine': 0.0,
        'repr_alignment/positive_mean': 0.0,
        'repr_alignment/hardest_negative_mean': 0.0,
        'repr_alignment/margin_mean': 0.0,
        'repr_alignment/retrieval_top1': 0.0,
        'sf/critic_loss': 0.0,
        'sf/q_mean': 0.0,
        'sf/q_max': 0.0,
        'sf/q_min': 0.0,
        'sf/target_q_mean': 0.0,
        'explained_variance': 0.0,
        'num_minibatches': 0.0,
        'stopped_early': 0.0,
        'intrinsic_reward_mean': 0.0,
        'advantages_mean': 0.0,
        'returns_mean': 0.0,
        'replay/size': 0.0,
        'replay/unique_bin_count': 0.0,
        'aux/repr_updates_run': 0.0,
        'aux/sf_updates_run': 0.0,
        'warm_start/steps_completed': 0.0,
    }


def _diversity_metrics(vectors, prefix):
    magnitudes = jnp.linalg.norm(vectors, axis=-1)
    return {
        f'{prefix}/magnitude_mean': magnitudes.mean(),
        f'{prefix}/magnitude_std': magnitudes.std(),
        f'{prefix}/feature_std_mean': vectors.std(axis=0).mean(),
        f'{prefix}/effective_rank': _effective_rank(vectors),
        f'{prefix}/mean_offdiag_cosine': _mean_offdiag_cosine(vectors),
    }


def _skill_alignment_metrics(delta_reprs, latents, prefix):
    similarities = delta_reprs @ latents.T
    positive_scores = jnp.sum(delta_reprs * latents, axis=-1)
    if similarities.shape[0] > 1:
        negative_scores = jnp.where(
            jnp.eye(similarities.shape[0], dtype=bool),
            -jnp.inf,
            similarities,
        )
        hardest_negative = jnp.max(negative_scores, axis=-1)
        hardest_negative = jnp.where(jnp.isfinite(hardest_negative), hardest_negative, 0.0)
    else:
        hardest_negative = jnp.zeros_like(positive_scores)
    retrieval = jnp.argmax(similarities, axis=-1) == jnp.arange(similarities.shape[0])
    return {
        f'{prefix}/positive_mean': positive_scores.mean(),
        f'{prefix}/hardest_negative_mean': hardest_negative.mean(),
        f'{prefix}/margin_mean': (positive_scores - hardest_negative).mean(),
        f'{prefix}/retrieval_top1': retrieval.mean(),
    }


class GoalConditionedPPOActor(nn.Module):
    hidden_dims: tuple[int, ...]
    action_dim: int
    gc_encoder: nn.Module = None

    @nn.compact
    def __call__(self, observations, goals=None, goal_encoded=False, temperature=1.0):
        if self.gc_encoder is not None:
            x = self.gc_encoder(observations, goals, goal_encoded=goal_encoded)
        else:
            inputs = [observations.astype(jnp.float32)]
            if goals is not None:
                inputs.append(goals.astype(jnp.float32))
            x = jnp.concatenate(inputs, axis=-1)

        x = x.astype(jnp.float32)
        for hidden_dim in self.hidden_dims:
            x = nn.Dense(
                hidden_dim,
                kernel_init=_orthogonal_init(np.sqrt(2.0)),
                bias_init=nn.initializers.constant(0.0),
            )(x)
            x = nn.tanh(x)

        means = nn.Dense(
            self.action_dim,
            kernel_init=_orthogonal_init(0.01),
            bias_init=nn.initializers.constant(0.0),
        )(x)
        log_std = self.param('log_std', nn.initializers.zeros, (self.action_dim,))
        std = jnp.exp(log_std) * jnp.maximum(jnp.asarray(temperature), 1e-6)
        scale_diag = jnp.broadcast_to(std, means.shape)
        return distrax.MultivariateNormalDiag(loc=means, scale_diag=scale_diag)


class GoalConditionedPPOValue(nn.Module):
    hidden_dims: tuple[int, ...]
    gc_encoder: nn.Module = None

    @nn.compact
    def __call__(self, observations, goals=None, goal_encoded=False):
        if self.gc_encoder is not None:
            x = self.gc_encoder(observations, goals, goal_encoded=goal_encoded)
        else:
            inputs = [observations.astype(jnp.float32)]
            if goals is not None:
                inputs.append(goals.astype(jnp.float32))
            x = jnp.concatenate(inputs, axis=-1)

        x = x.astype(jnp.float32)
        for hidden_dim in self.hidden_dims:
            x = nn.Dense(
                hidden_dim,
                kernel_init=_orthogonal_init(np.sqrt(2.0)),
                bias_init=nn.initializers.constant(0.0),
            )(x)
            x = nn.tanh(x)

        values = nn.Dense(
            1,
            kernel_init=_orthogonal_init(1.0),
            bias_init=nn.initializers.constant(0.0),
        )(x)
        return values.squeeze(-1)


class PPORepresentation(nn.Module):
    hidden_dims: tuple[int, ...]
    latent_dim: int
    encoder: nn.Module = None

    @nn.compact
    def __call__(self, observations):
        if self.encoder is not None:
            x = self.encoder(observations)
        else:
            x = observations.astype(jnp.float32)

        for hidden_dim in self.hidden_dims:
            x = nn.Dense(
                hidden_dim,
                kernel_init=_orthogonal_init(np.sqrt(2.0)),
                bias_init=nn.initializers.constant(0.0),
            )(x)
            x = nn.tanh(x)

        return nn.Dense(
            self.latent_dim,
            kernel_init=_orthogonal_init(1.0),
            bias_init=nn.initializers.constant(0.0),
        )(x)


class _SingleSuccessorFeature(nn.Module):
    hidden_dims: tuple[int, ...]
    latent_dim: int
    gc_encoder: nn.Module = None

    @nn.compact
    def __call__(self, observations, goals=None, actions=None, goal_encoded=False):
        if self.gc_encoder is not None:
            inputs = [self.gc_encoder(observations, goals, goal_encoded=goal_encoded)]
        else:
            inputs = [observations.astype(jnp.float32)]
            if goals is not None:
                inputs.append(goals.astype(jnp.float32))
        if actions is not None:
            inputs.append(actions.astype(jnp.float32))

        x = jnp.concatenate(inputs, axis=-1)
        for hidden_dim in self.hidden_dims:
            x = nn.Dense(
                hidden_dim,
                kernel_init=_orthogonal_init(np.sqrt(2.0)),
                bias_init=nn.initializers.constant(0.0),
            )(x)
            x = nn.tanh(x)

        return nn.Dense(
            self.latent_dim,
            kernel_init=_orthogonal_init(1.0),
            bias_init=nn.initializers.constant(0.0),
        )(x)


class GoalConditionedPPOSuccessorFeature(nn.Module):
    hidden_dims: tuple[int, ...]
    latent_dim: int
    num_ensembles: int = 2
    gc_encoder: nn.Module = None

    @nn.compact
    def __call__(self, observations, goals=None, actions=None, goal_encoded=False):
        ensemble_cls = nn.vmap(
            _SingleSuccessorFeature,
            variable_axes={'params': 0},
            split_rngs={'params': True},
            in_axes=(None, None, None, None),
            out_axes=0,
            axis_size=self.num_ensembles,
        )
        return ensemble_cls(
            hidden_dims=self.hidden_dims,
            latent_dim=self.latent_dim,
            gc_encoder=self.gc_encoder,
        )(observations, goals, actions, goal_encoded)


class CSFPPOAgent(flax.struct.PyTreeNode):
    uses_latents = True
    needs_next_actions = False
    is_on_policy = True

    rng: Any
    network: TrainState
    repr_state: TrainState
    sf_state: TrainState
    alpha_state: TrainState
    target_repr_params: Any
    target_sf_params: Any
    config: Any = nonpytree_field()

    def _alpha(self):
        return jnp.exp(self.alpha_state())

    def _representation_delta(self, observations, next_observations, params=None, repr_state=None):
        if repr_state is None:
            repr_state = self.repr_state
        state_reprs = repr_state(observations, params=params)
        next_state_reprs = repr_state(next_observations, params=params)
        if self.config['normalize_repr']:
            state_reprs = _unit_normalize(state_reprs)
            next_state_reprs = _unit_normalize(next_state_reprs)
        return state_reprs, next_state_reprs, next_state_reprs - state_reprs

    def _target_representation_delta(self, observations, next_observations, target_repr_params=None):
        if target_repr_params is None:
            target_repr_params = self.target_repr_params
        state_reprs = self.repr_state(observations, params=target_repr_params)
        next_state_reprs = self.repr_state(next_observations, params=target_repr_params)
        if self.config['normalize_repr']:
            state_reprs = _unit_normalize(state_reprs)
            next_state_reprs = _unit_normalize(next_state_reprs)
        return next_state_reprs - state_reprs

    def repr_loss(self, batch, grad_params, rng):
        _, _, delta_reprs = self._representation_delta(
            batch['observations'],
            batch['next_observations'],
            params=grad_params,
        )
        latents = batch['latents']

        positive_scores = jnp.sum(delta_reprs * latents, axis=-1)
        if self.config['sample_new_z']:
            negative_latents = self.sample_latents(int(self.config['num_negative_z']), seed=rng)
            negative_scores = delta_reprs @ negative_latents.T
        else:
            negative_scores = delta_reprs @ latents.T
            negative_scores = jnp.where(
                jnp.eye(negative_scores.shape[0], dtype=bool),
                -jnp.inf,
                negative_scores,
            )

        if negative_scores.shape[0] > 1:
            log_sum_exp = jax.nn.logsumexp(negative_scores, axis=-1)
        else:
            log_sum_exp = jnp.zeros_like(positive_scores)
        loss = -(positive_scores - self.config['logsumexp_coef'] * log_sum_exp).mean()

        return loss, {
            'repr/repr_loss': loss,
            'repr/inner': positive_scores.mean(),
            'repr/log_sum_exp': log_sum_exp.mean(),
        }

    def sf_loss(self, batch, grad_params, actor_params, repr_state, target_repr_params, target_sf_params, rng):
        del repr_state
        next_dist = self.network.select('actor')(
            batch['next_observations'],
            batch['latents'],
            goal_encoded=True,
            params=actor_params,
        )
        next_actions = next_dist.sample(seed=rng)
        next_actions = jnp.clip(next_actions, -1.0, 1.0)

        target_delta_reprs = self._target_representation_delta(
            batch['observations'],
            batch['next_observations'],
            target_repr_params=target_repr_params,
        )
        target_next_sf = self.sf_state(
            batch['next_observations'],
            batch['latents'],
            next_actions,
            goal_encoded=True,
            params=target_sf_params,
        )
        target_next_sf, target_q, _ = _aggregate_successor_features(
            target_next_sf,
            batch['latents'],
            self.config['q_agg'],
        )
        masks = (
            jnp.ones_like(batch['masks'])
            if self.config.get('turn_off_dones', False)
            else batch['masks']
        )
        target_sf = target_delta_reprs + self.config['discount'] * masks[:, None] * target_next_sf

        successor_features = self.sf_state(
            batch['observations'],
            batch['latents'],
            batch.get('critic_actions', batch['actions']),
            goal_encoded=True,
            params=grad_params,
        )
        qs = jnp.einsum('ebd,bd->eb', successor_features, batch['latents'])
        loss = jnp.square(successor_features - target_sf[None]).mean()

        return loss, {
            'sf/critic_loss': loss,
            'sf/q_mean': qs.mean(),
            'sf/q_max': qs.max(),
            'sf/q_min': qs.min(),
            'sf/target_q_mean': target_q.mean(),
        }

    @jax.jit
    def compute_intrinsic_rewards(self, observations, next_observations, latents):
        _, _, delta_reprs = self._representation_delta(observations, next_observations)
        return jnp.sum(delta_reprs * latents, axis=-1)

    @jax.jit
    def sample_actions(self, observations, latents=None, seed=None, temperature=1.0):
        dist = self.network.select('actor')(
            observations,
            latents,
            goal_encoded=True,
            temperature=jnp.maximum(jnp.asarray(temperature), 1e-6),
        )
        actions = _sample_or_mode(dist, seed=seed, temperature=temperature)
        return jnp.clip(actions, -1.0, 1.0)

    @jax.jit
    def sample_actions_and_values(self, observations, latents, seed):
        dist = self.network.select('actor')(observations, latents, goal_encoded=True)
        actions = dist.sample(seed=seed)
        log_probs = dist.log_prob(actions)
        values = self.network.select('value')(observations, latents, goal_encoded=True)
        return actions, log_probs, values

    @jax.jit
    def get_values(self, observations, latents, seed=None):
        del seed
        return self.network.select('value')(observations, latents, goal_encoded=True)

    @jax.jit
    def ppo_loss(self, batch, grad_params, rng):
        del rng
        dist = self.network.select('actor')(
            batch['observations'],
            batch['latents'],
            goal_encoded=True,
            params=grad_params,
        )
        new_log_probs = dist.log_prob(batch['actions'])
        new_values = self.network.select('value')(
            batch['observations'],
            batch['latents'],
            goal_encoded=True,
            params=grad_params,
        )

        log_ratio = new_log_probs - batch['log_probs']
        ratio = jnp.exp(log_ratio)

        advantages = batch['advantages']
        if self.config['normalize_advantages']:
            advantages = (advantages - advantages.mean()) / jnp.maximum(advantages.std(), 1e-8)

        pg_loss_1 = -advantages * ratio
        pg_loss_2 = -advantages * jnp.clip(
            ratio,
            1.0 - self.config['clip_coef'],
            1.0 + self.config['clip_coef'],
        )
        policy_loss = jnp.maximum(pg_loss_1, pg_loss_2).mean()

        if self.config['clip_vloss']:
            value_error = new_values - batch['returns']
            value_loss_unclipped = jnp.square(value_error)
            value_pred_clipped = batch['values'] + jnp.clip(
                new_values - batch['values'],
                -self.config['clip_coef'],
                self.config['clip_coef'],
            )
            value_loss_clipped = jnp.square(value_pred_clipped - batch['returns'])
            value_loss = 0.5 * jnp.maximum(value_loss_unclipped, value_loss_clipped).mean()
        else:
            value_loss = 0.5 * jnp.square(new_values - batch['returns']).mean()

        if self.config['use_csf_entropy_bonus']:
            entropy_loss = dist.entropy().mean()
            entropy_coef = self._alpha()
        else:
            entropy_loss = dist.entropy().mean()
            entropy_coef = jnp.asarray(self.config['ent_coef'], dtype=jnp.float32)
        loss = policy_loss - entropy_coef * entropy_loss + self.config['vf_coef'] * value_loss

        old_approx_kl = (-log_ratio).mean()
        approx_kl = ((ratio - 1.0) - log_ratio).mean()
        clipfrac = jnp.mean(jnp.abs(ratio - 1.0) > self.config['clip_coef'])

        return loss, {
            'loss': loss,
            'policy_loss': policy_loss,
            'value_loss': value_loss,
            'entropy': entropy_loss,
            'entropy_coef': entropy_coef,
            'old_approx_kl': old_approx_kl,
            'approx_kl': approx_kl,
            'clipfrac': clipfrac,
            'std': dist.stddev().mean(),
        }

    @jax.jit
    def alpha_loss(self, batch, grad_params, rng):
        dist = self.network.select('actor')(batch['observations'], batch['latents'], goal_encoded=True)
        _, log_probs = dist.sample_and_log_prob(seed=rng)
        log_alpha = self.alpha_state(params=grad_params)
        loss = -(log_alpha * jax.lax.stop_gradient(log_probs + self.config['target_entropy'])).mean()
        return loss, {
            'alpha/loss': loss,
            'alpha/alpha': jnp.exp(log_alpha),
            'alpha/log_alpha': log_alpha,
            'alpha/entropy': -log_probs.mean(),
        }

    @jax.jit
    def repr_diagnostics(self, batch, repr_params):
        raw_deltas = batch['next_observations'] - batch['observations']
        _, _, delta_reprs = self._representation_delta(
            batch['observations'],
            batch['next_observations'],
            params=repr_params,
        )
        info = {}
        info.update(_diversity_metrics(raw_deltas, 'raw_delta'))
        info.update(_diversity_metrics(delta_reprs, 'repr_delta'))
        info.update(_skill_alignment_metrics(delta_reprs, batch['latents'], 'repr_alignment'))
        return info

    @jax.jit
    def _update_repr_minibatch(self, repr_state, batch, rng):
        old_repr_params = repr_state.params
        repr_state, repr_info = repr_state.apply_loss_fn(
            loss_fn=lambda grad_params: self.repr_loss(batch, grad_params, rng)
        )
        repr_info = {
            (f'repr/{key}' if key.startswith('grad/') else key): value
            for key, value in repr_info.items()
        }
        repr_update = jax.tree_util.tree_map(lambda new, old: new - old, repr_state.params, old_repr_params)
        repr_param_norm = _tree_l2_norm(repr_state.params)
        repr_update_norm = _tree_l2_norm(repr_update)
        repr_info['repr/update_norm'] = repr_update_norm
        repr_info['repr/update_to_param_ratio'] = repr_update_norm / jnp.maximum(repr_param_norm, 1e-8)
        repr_info.update(self.repr_diagnostics(batch, repr_state.params))
        return repr_state, repr_info

    @jax.jit
    def _update_sf_minibatch(self, network, repr_state, sf_state, target_repr_params, target_sf_params, batch, rng):
        sf_rng, _ = jax.random.split(rng)

        sf_state, sf_info = sf_state.apply_loss_fn(
            loss_fn=lambda grad_params: self.sf_loss(
                batch,
                grad_params,
                network.params,
                repr_state,
                target_repr_params,
                target_sf_params,
                sf_rng,
            )
        )
        sf_info = {
            (f'sf/{key}' if key.startswith('grad/') else key): value
            for key, value in sf_info.items()
        }
        new_target_sf_params = _update_target_params(
            sf_state.params,
            target_sf_params,
            self.config['tau'],
        )
        return sf_state, new_target_sf_params, sf_info

    @jax.jit
    def _update_ppo_minibatch(self, network, alpha_state, batch, rng):
        ppo_rng, alpha_rng = jax.random.split(rng)

        network, ppo_info = network.apply_loss_fn(
            loss_fn=lambda grad_params: self.ppo_loss(batch, grad_params, ppo_rng)
        )
        alpha_info = {}
        if self.config['use_csf_entropy_bonus']:
            alpha_state, alpha_info = alpha_state.apply_loss_fn(
                loss_fn=lambda grad_params: self.alpha_loss(batch, grad_params, alpha_rng)
            )
        return network, alpha_state, ppo_info, alpha_info

    @jax.jit
    def _update_minibatch(self, network, repr_state, sf_state, alpha_state, target_repr_params, target_sf_params, batch, rng):
        repr_rng, sf_rng, ppo_rng = jax.random.split(rng, 3)
        repr_state, repr_info = self._update_repr_minibatch(repr_state, batch, repr_rng)
        new_target_repr_params = _update_target_params(
            repr_state.params,
            target_repr_params,
            self.config['tau'],
        )
        sf_state, new_target_sf_params, sf_info = self._update_sf_minibatch(
            network,
            repr_state,
            sf_state,
            new_target_repr_params,
            target_sf_params,
            batch,
            sf_rng,
        )
        network, alpha_state, ppo_info, alpha_info = self._update_ppo_minibatch(network, alpha_state, batch, ppo_rng)
        ppo_loss = ppo_info['loss']
        combined_loss = ppo_loss + repr_info['repr/repr_loss'] + sf_info['sf/critic_loss']
        ppo_info = dict(ppo_info)
        ppo_info['ppo/loss'] = ppo_loss
        ppo_info['loss'] = combined_loss
        info = {}
        info.update(ppo_info)
        info.update(repr_info)
        info.update(sf_info)
        info.update(alpha_info)
        return network, repr_state, sf_state, alpha_state, new_target_repr_params, new_target_sf_params, info

    def _update_joint_rollout_batch(self, batch):
        batch_size = int(batch['observations'].shape[0])
        num_minibatches = min(int(self.config['num_minibatches']), batch_size)
        minibatch_size = max(1, batch_size // max(1, num_minibatches))

        network = self.network
        repr_state = self.repr_state
        sf_state = self.sf_state
        alpha_state = self.alpha_state
        rng = self.rng
        target_repr_params = self.target_repr_params
        target_sf_params = self.target_sf_params
        metrics = []
        stop_early = False
        repr_only_epochs = int(self.config.get('repr_update_epochs', self.config['update_epochs']))
        repr_extra_updates = int(self.config.get('repr_extra_updates', 0))

        for _ in range(int(self.config['update_epochs'])):
            rng, perm_rng = jax.random.split(rng)
            permutation = np.asarray(jax.random.permutation(perm_rng, batch_size))
            for start in range(0, batch_size, minibatch_size):
                mb_inds = permutation[start:start + minibatch_size]
                minibatch = jax.tree_util.tree_map(lambda array: array[mb_inds], batch)
                rng, mb_rng = jax.random.split(rng)
                network, repr_state, sf_state, alpha_state, target_repr_params, target_sf_params, info = self._update_minibatch(
                    network,
                    repr_state,
                    sf_state,
                    alpha_state,
                    target_repr_params,
                    target_sf_params,
                    minibatch,
                    mb_rng,
                )
                info_np = _to_float_metrics(info)
                metrics.append(info_np)
                if self.config['target_kl'] is not None and info_np['approx_kl'] > self.config['target_kl']:
                    stop_early = True
                    break
                for _ in range(repr_extra_updates):
                    rng, extra_repr_rng = jax.random.split(rng)
                    repr_state, repr_info = self._update_repr_minibatch(repr_state, minibatch, extra_repr_rng)
                    target_repr_params = _update_target_params(
                        repr_state.params,
                        target_repr_params,
                        self.config['tau'],
                    )
                    repr_info_np = _to_float_metrics(repr_info)
                    extra_metric = dict(info_np)
                    extra_metric.update(repr_info_np)
                    extra_metric['ppo/loss'] = 0.0
                    extra_metric['policy_loss'] = 0.0
                    extra_metric['value_loss'] = 0.0
                    extra_metric['entropy'] = 0.0
                    extra_metric['old_approx_kl'] = 0.0
                    extra_metric['approx_kl'] = 0.0
                    extra_metric['clipfrac'] = 0.0
                    extra_metric['std'] = 0.0
                    extra_metric['entropy_coef'] = 0.0
                    extra_metric['alpha/loss'] = 0.0
                    extra_metric['alpha/alpha'] = 0.0
                    extra_metric['alpha/log_alpha'] = 0.0
                    extra_metric['alpha/entropy'] = 0.0
                    extra_metric['loss'] = (
                        extra_metric['repr/repr_loss'] + extra_metric['sf/critic_loss']
                    )
                    metrics.append(extra_metric)
            if stop_early:
                break

        extra_repr_epochs = max(repr_only_epochs - int(self.config['update_epochs']), 0)
        zero_batch_metrics = None
        for _ in range(extra_repr_epochs):
            rng, perm_rng = jax.random.split(rng)
            permutation = np.asarray(jax.random.permutation(perm_rng, batch_size))
            for start in range(0, batch_size, minibatch_size):
                mb_inds = permutation[start:start + minibatch_size]
                minibatch = jax.tree_util.tree_map(lambda array: array[mb_inds], batch)
                rng, extra_repr_rng = jax.random.split(rng)
                repr_state, repr_info = self._update_repr_minibatch(repr_state, minibatch, extra_repr_rng)
                target_repr_params = _update_target_params(
                    repr_state.params,
                    target_repr_params,
                    self.config['tau'],
                )
                repr_info_np = _to_float_metrics(repr_info)
                if zero_batch_metrics is None:
                    zero_batch_metrics = {
                        'ppo/loss': 0.0,
                        'policy_loss': 0.0,
                        'value_loss': 0.0,
                        'entropy': 0.0,
                        'old_approx_kl': 0.0,
                        'approx_kl': 0.0,
                        'clipfrac': 0.0,
                        'std': 0.0,
                        'entropy_coef': 0.0,
                        'alpha/loss': 0.0,
                        'alpha/alpha': 0.0,
                        'alpha/log_alpha': 0.0,
                        'alpha/entropy': 0.0,
                        'sf/critic_loss': 0.0,
                        'sf/q_mean': 0.0,
                        'sf/q_max': 0.0,
                        'sf/q_min': 0.0,
                        'sf/target_q_mean': 0.0,
                        'sf/grad/max': 0.0,
                        'sf/grad/min': 0.0,
                        'sf/grad/norm': 0.0,
                    }
                extra_metric = dict(zero_batch_metrics)
                extra_metric.update(repr_info_np)
                extra_metric['loss'] = extra_metric['repr/repr_loss']
                metrics.append(extra_metric)

        aggregate = _default_update_metrics()
        if metrics:
            for key in metrics[0]:
                aggregate[key] = float(np.mean([metric[key] for metric in metrics]))

        y_pred = np.asarray(batch['values'])
        y_true = np.asarray(batch['returns'])
        var_y = float(np.var(y_true))
        aggregate['explained_variance'] = float('nan') if var_y == 0.0 else 1.0 - float(np.var(y_true - y_pred) / var_y)
        aggregate['num_minibatches'] = float(len(metrics))
        aggregate['stopped_early'] = float(stop_early)
        aggregate['intrinsic_reward_mean'] = float(np.asarray(batch['intrinsic_rewards']).mean())
        aggregate['advantages_mean'] = float(np.asarray(batch['advantages']).mean())
        aggregate['returns_mean'] = float(np.asarray(batch['returns']).mean())

        return self.replace(
            network=network,
            repr_state=repr_state,
            sf_state=sf_state,
            alpha_state=alpha_state,
            target_repr_params=target_repr_params,
            target_sf_params=target_sf_params,
            rng=rng,
        ), aggregate

    def _update_separated(
        self,
        rollout_batch,
        *,
        repr_batches,
        sf_batches,
        run_ppo: bool,
        replay_size: int,
        replay_unique_bin_count: int,
        warm_start_steps_completed: int,
    ):
        network = self.network
        repr_state = self.repr_state
        sf_state = self.sf_state
        alpha_state = self.alpha_state
        target_repr_params = self.target_repr_params
        target_sf_params = self.target_sf_params
        rng = self.rng
        metric_lists = {}
        stop_early = False

        def record(info):
            for key, value in info.items():
                metric_lists.setdefault(key, []).append(float(value))

        if run_ppo:
            if rollout_batch is None:
                raise ValueError('`rollout_batch` is required when `run_ppo=True`.')
            batch_size = int(rollout_batch['observations'].shape[0])
            num_minibatches = min(int(self.config['num_minibatches']), batch_size)
            minibatch_size = max(1, batch_size // max(1, num_minibatches))
            for _ in range(int(self.config['update_epochs'])):
                rng, perm_rng = jax.random.split(rng)
                permutation = np.asarray(jax.random.permutation(perm_rng, batch_size))
                for start in range(0, batch_size, minibatch_size):
                    mb_inds = permutation[start:start + minibatch_size]
                    minibatch = jax.tree_util.tree_map(lambda array: array[mb_inds], rollout_batch)
                    rng, mb_rng = jax.random.split(rng)
                    network, alpha_state, ppo_info, alpha_info = self._update_ppo_minibatch(
                        network,
                        alpha_state,
                        minibatch,
                        mb_rng,
                    )
                    ppo_metrics = _to_float_metrics(ppo_info)
                    ppo_metrics['ppo/loss'] = ppo_metrics['loss']
                    record(ppo_metrics)
                    if alpha_info:
                        record(_to_float_metrics(alpha_info))
                    if self.config['target_kl'] is not None and ppo_metrics['approx_kl'] > self.config['target_kl']:
                        stop_early = True
                        break
                if stop_early:
                    break

        for repr_batch in repr_batches:
            rng, repr_rng = jax.random.split(rng)
            repr_state, repr_info = self._update_repr_minibatch(repr_state, repr_batch, repr_rng)
            target_repr_params = _update_target_params(
                repr_state.params,
                target_repr_params,
                self.config['tau'],
            )
            record(_to_float_metrics(repr_info))

        for sf_batch in sf_batches:
            rng, sf_rng = jax.random.split(rng)
            sf_state, target_sf_params, sf_info = self._update_sf_minibatch(
                network,
                repr_state,
                sf_state,
                target_repr_params,
                target_sf_params,
                sf_batch,
                sf_rng,
            )
            record(_to_float_metrics(sf_info))

        aggregate = _default_update_metrics()
        for key, values in metric_lists.items():
            aggregate[key] = float(np.mean(values))
        aggregate['loss'] = (
            aggregate.get('ppo/loss', 0.0)
            + aggregate.get('repr/repr_loss', 0.0)
            + aggregate.get('sf/critic_loss', 0.0)
        )
        if run_ppo:
            y_pred = np.asarray(rollout_batch['values'])
            y_true = np.asarray(rollout_batch['returns'])
            var_y = float(np.var(y_true))
            aggregate['explained_variance'] = (
                float('nan') if var_y == 0.0 else 1.0 - float(np.var(y_true - y_pred) / var_y)
            )
            aggregate['intrinsic_reward_mean'] = float(np.asarray(rollout_batch.get('intrinsic_rewards', 0.0)).mean())
            aggregate['advantages_mean'] = float(np.asarray(rollout_batch['advantages']).mean())
            aggregate['returns_mean'] = float(np.asarray(rollout_batch['returns']).mean())
        aggregate['num_minibatches'] = float(
            (len(metric_lists.get('ppo/loss', [])) if run_ppo else 0)
            + len(repr_batches)
            + len(sf_batches)
        )
        aggregate['stopped_early'] = float(stop_early)
        aggregate['replay/size'] = float(replay_size)
        aggregate['replay/unique_bin_count'] = float(replay_unique_bin_count)
        aggregate['aux/repr_updates_run'] = float(len(repr_batches))
        aggregate['aux/sf_updates_run'] = float(len(sf_batches))
        aggregate['warm_start/steps_completed'] = float(warm_start_steps_completed)

        return self.replace(
            network=network,
            repr_state=repr_state,
            sf_state=sf_state,
            alpha_state=alpha_state,
            target_repr_params=target_repr_params,
            target_sf_params=target_sf_params,
            rng=rng,
        ), aggregate

    def update(
        self,
        batch=None,
        *,
        repr_batches=None,
        sf_batches=None,
        run_ppo: bool = True,
        replay_size: int = 0,
        replay_unique_bin_count: int = 0,
        warm_start_steps_completed: int = 0,
    ):
        repr_batches = list(repr_batches or [])
        sf_batches = list(sf_batches or [])
        if (
            self.config.get('aux_replay_mode', 'none') == 'none'
            and run_ppo
            and not repr_batches
            and not sf_batches
        ):
            return self._update_joint_rollout_batch(batch)
        return self._update_separated(
            batch,
            repr_batches=repr_batches,
            sf_batches=sf_batches,
            run_ppo=run_ppo,
            replay_size=replay_size,
            replay_unique_bin_count=replay_unique_bin_count,
            warm_start_steps_completed=warm_start_steps_completed,
        )

    @partial(jax.jit, static_argnames=('batch_size',))
    def sample_latents(self, batch_size, seed):
        latents = jax.random.normal(seed, shape=(batch_size, self.config['latent_dim']))
        return _unit_normalize(latents)

    @classmethod
    def create(cls, seed, example_batch, config):
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng)

        observations = example_batch['observations']
        actions = example_batch['actions']
        latents = jnp.zeros((observations.shape[0], config['latent_dim']), dtype=jnp.float32)
        action_dim = int(actions.shape[-1])
        config = dict(config)
        config['action_dim'] = action_dim

        encoders = {}
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            encoders['repr'] = encoder_module()
            encoders['sf'] = GCEncoder(state_encoder=encoder_module())
            encoders['actor'] = GCEncoder(state_encoder=encoder_module())
            encoders['value'] = GCEncoder(state_encoder=encoder_module())

        network_def = ModuleDict(
            {
                'actor': GoalConditionedPPOActor(
                    hidden_dims=tuple(config['actor_hidden_dims']),
                    action_dim=action_dim,
                    gc_encoder=encoders.get('actor'),
                ),
                'value': GoalConditionedPPOValue(
                    hidden_dims=tuple(config['value_hidden_dims']),
                    gc_encoder=encoders.get('value'),
                ),
            }
        )
        repr_def = PPORepresentation(
            hidden_dims=tuple(config['repr_hidden_dims']),
            latent_dim=int(config['latent_dim']),
            encoder=encoders.get('repr'),
        )
        sf_def = GoalConditionedPPOSuccessorFeature(
            hidden_dims=tuple(config['sf_hidden_dims']),
            latent_dim=int(config['latent_dim']),
            num_ensembles=2,
            gc_encoder=encoders.get('sf'),
        )
        network_args = {
            'actor': (observations, latents, True),
            'value': (observations, latents, True),
        }

        if config.get('anneal_lr', True) and config.get('total_minibatch_updates'):
            learning_rate = optax.linear_schedule(
                init_value=float(config['lr']),
                end_value=0.0,
                transition_steps=max(int(config['total_minibatch_updates']), 1),
            )
        else:
            learning_rate = float(config['lr'])

        network_tx = optax.chain(
            optax.clip_by_global_norm(float(config['max_grad_norm'])),
            optax.adam(learning_rate=learning_rate, eps=float(config['adam_eps'])),
        )
        repr_tx = optax.chain(
            optax.clip_by_global_norm(float(config['max_grad_norm'])),
            optax.adam(learning_rate=float(config.get('repr_lr', config['lr'])), eps=float(config['adam_eps'])),
        )
        sf_tx = optax.chain(
            optax.clip_by_global_norm(float(config['max_grad_norm'])),
            optax.adam(learning_rate=float(config.get('sf_lr', config['lr'])), eps=float(config['adam_eps'])),
        )
        alpha_tx = optax.adam(learning_rate=float(config['lr']), eps=float(config['adam_eps']))

        alpha_def = ScalarParam(init_value=float(jnp.log(config['alpha_init'])))
        if config.get('target_entropy') is None:
            config['target_entropy'] = float(-action_dim * config.get('target_entropy_multiplier', 0.5))

        rng, network_rng, repr_rng, sf_rng, alpha_rng = jax.random.split(rng, 5)
        network_params = network_def.init(network_rng, **network_args)['params']
        repr_params = repr_def.init(repr_rng, observations)['params']
        sf_params = sf_def.init(sf_rng, observations, latents, actions, True)['params']
        alpha_params = alpha_def.init(alpha_rng)['params']

        network = TrainState.create(network_def, network_params, tx=network_tx)
        repr_state = TrainState.create(repr_def, repr_params, tx=repr_tx)
        sf_state = TrainState.create(sf_def, sf_params, tx=sf_tx)
        alpha_state = TrainState.create(alpha_def, alpha_params, tx=alpha_tx)

        return cls(
            rng=rng,
            network=network,
            repr_state=repr_state,
            sf_state=sf_state,
            alpha_state=alpha_state,
            target_repr_params=repr_params,
            target_sf_params=sf_params,
            config=_freeze_config(config),
        )


def get_config():
    return ml_collections.ConfigDict(
        dict(
            agent_name='csf_ppo',
            lr=3e-4,
            adam_eps=1e-5,
            actor_hidden_dims=(64, 64),
            value_hidden_dims=(64, 64),
            repr_hidden_dims=(1024, 1024),
            sf_hidden_dims=(1024, 1024),
            num_skill_rollouts=8,
            rollout_horizon=200,
            num_minibatches=32,
            update_epochs=10,
            anneal_lr=True,
            discount=0.99,
            gae_lambda=0.95,
            clip_coef=0.2,
            clip_vloss=True,
            ent_coef=0.0,
            use_csf_entropy_bonus=True,
            vf_coef=0.5,
            max_grad_norm=0.5,
            normalize_advantages=True,
            target_kl=ml_collections.config_dict.placeholder(float),
            normalize_rewards=True,
            clip_rewards=10.0,
            normalize_observations=True,
            clip_observations=10.0,
            observation_normalizer_mode='online',
            tau=0.005,
            latent_dim=2,
            q_agg='min',
            logsumexp_coef=5.0,
            normalize_repr=False,
            num_negative_z=256,
            sample_new_z=True,
            repr_lr=3e-4,
            sf_lr=3e-4,
            repr_extra_updates=0,
            repr_update_epochs=10,
            aux_replay_mode='none',
            aux_replay_size=100000,
            aux_replay_batch_size=256,
            aux_replay_min_size=4096,
            aux_replay_priority_alpha=0.5,
            aux_replay_priority_epsilon=1.0,
            aux_repr_updates_per_rollout=0,
            aux_sf_updates_per_rollout=0,
            warm_start_steps=0,
            warm_start_policy='random',
            turn_off_dones=True,
            use_csf_skill_treatment=False,
            alpha_init=0.01,
            target_entropy=ml_collections.config_dict.placeholder(float),
            target_entropy_multiplier=0.5,
            encoder=ml_collections.config_dict.placeholder(str),
            ant_legacy_reward_override=False,
        )
    )
