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


def _module_params(module_name, params):
    return {f'modules_{module_name}': params}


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
    target_repr_params: Any
    target_sf_params: Any
    config: Any = nonpytree_field()

    def _representation_delta(self, observations, next_observations, params=None):
        state_reprs = self.network.select('repr')(observations, params=params)
        next_state_reprs = self.network.select('repr')(next_observations, params=params)
        if self.config['normalize_repr']:
            state_reprs = _unit_normalize(state_reprs)
            next_state_reprs = _unit_normalize(next_state_reprs)
        return state_reprs, next_state_reprs, next_state_reprs - state_reprs

    def _target_representation_delta(self, observations, next_observations, target_repr_params=None):
        if target_repr_params is None:
            target_repr_params = self.target_repr_params
        state_reprs = self.network.select('repr')(
            observations,
            params=_module_params('repr', target_repr_params),
        )
        next_state_reprs = self.network.select('repr')(
            next_observations,
            params=_module_params('repr', target_repr_params),
        )
        if self.config['normalize_repr']:
            state_reprs = _unit_normalize(state_reprs)
            next_state_reprs = _unit_normalize(next_state_reprs)
        return next_state_reprs - state_reprs

    def repr_loss(self, batch, grad_params):
        _, _, delta_reprs = self._representation_delta(
            batch['observations'],
            batch['next_observations'],
            params=grad_params,
        )
        latents = batch['latents']

        positive_scores = jnp.sum(delta_reprs * latents, axis=-1)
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

    def sf_loss(self, batch, grad_params, actor_params, target_repr_params, target_sf_params, rng):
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
        target_next_sf = self.network.select('sf')(
            batch['next_observations'],
            batch['latents'],
            next_actions,
            goal_encoded=True,
            params=_module_params('sf', target_sf_params),
        )
        target_next_sf, target_q, _ = _aggregate_successor_features(
            target_next_sf,
            batch['latents'],
            self.config['q_agg'],
        )
        target_sf = target_delta_reprs + self.config['discount'] * batch['masks'][:, None] * target_next_sf

        successor_features = self.network.select('sf')(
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
    def _update_minibatch(self, network, target_repr_params, target_sf_params, batch, rng):
        sf_rng, _ = jax.random.split(rng)

        def loss_fn(grad_params):
            repr_loss, repr_info = self.repr_loss(batch, grad_params)
            sf_loss, sf_info = self.sf_loss(
                batch,
                grad_params,
                network.params,
                target_repr_params,
                target_sf_params,
                sf_rng,
            )

            dist = network.select('actor')(batch['observations'], batch['latents'], goal_encoded=True, params=grad_params)
            new_log_probs = dist.log_prob(batch['actions'])
            entropy = dist.entropy()
            new_values = network.select('value')(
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

            entropy_loss = entropy.mean()
            ppo_loss = policy_loss - self.config['ent_coef'] * entropy_loss + self.config['vf_coef'] * value_loss
            loss = ppo_loss + repr_loss + sf_loss

            old_approx_kl = (-log_ratio).mean()
            approx_kl = ((ratio - 1.0) - log_ratio).mean()
            clipfrac = jnp.mean(jnp.abs(ratio - 1.0) > self.config['clip_coef'])

            info = {
                'loss': loss,
                'policy_loss': policy_loss,
                'value_loss': value_loss,
                'entropy': entropy_loss,
                'old_approx_kl': old_approx_kl,
                'approx_kl': approx_kl,
                'clipfrac': clipfrac,
                'std': dist.stddev().mean(),
            }
            info.update(repr_info)
            info.update(sf_info)
            return loss, info

        new_network, info = network.apply_loss_fn(loss_fn)
        new_target_repr_params = _update_target_params(
            new_network.params['modules_repr'],
            target_repr_params,
            self.config['tau'],
        )
        new_target_sf_params = _update_target_params(
            new_network.params['modules_sf'],
            target_sf_params,
            self.config['tau'],
        )
        return new_network, new_target_repr_params, new_target_sf_params, info

    def update(self, batch):
        batch_size = int(batch['observations'].shape[0])
        num_minibatches = min(int(self.config['num_minibatches']), batch_size)
        minibatch_size = max(1, batch_size // max(1, num_minibatches))

        network = self.network
        rng = self.rng
        target_repr_params = self.target_repr_params
        target_sf_params = self.target_sf_params
        metrics = []
        stop_early = False

        for _ in range(int(self.config['update_epochs'])):
            rng, perm_rng = jax.random.split(rng)
            permutation = np.asarray(jax.random.permutation(perm_rng, batch_size))
            for start in range(0, batch_size, minibatch_size):
                mb_inds = permutation[start:start + minibatch_size]
                minibatch = jax.tree_util.tree_map(lambda array: array[mb_inds], batch)
                rng, mb_rng = jax.random.split(rng)
                network, target_repr_params, target_sf_params, info = self._update_minibatch(
                    network,
                    target_repr_params,
                    target_sf_params,
                    minibatch,
                    mb_rng,
                )
                info_np = {key: float(np.asarray(value)) for key, value in info.items()}
                metrics.append(info_np)
                if self.config['target_kl'] is not None and info_np['approx_kl'] > self.config['target_kl']:
                    stop_early = True
                    break
            if stop_early:
                break

        if metrics:
            aggregate = {
                key: float(np.mean([metric[key] for metric in metrics]))
                for key in metrics[0]
            }
        else:
            aggregate = {
                'loss': 0.0,
                'policy_loss': 0.0,
                'value_loss': 0.0,
                'entropy': 0.0,
                'old_approx_kl': 0.0,
                'approx_kl': 0.0,
                'clipfrac': 0.0,
                'std': 0.0,
                'grad/max': 0.0,
                'grad/min': 0.0,
                'grad/norm': 0.0,
                'repr/repr_loss': 0.0,
                'repr/inner': 0.0,
                'repr/log_sum_exp': 0.0,
                'sf/critic_loss': 0.0,
                'sf/q_mean': 0.0,
                'sf/q_max': 0.0,
                'sf/q_min': 0.0,
                'sf/target_q_mean': 0.0,
            }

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
            target_repr_params=target_repr_params,
            target_sf_params=target_sf_params,
            rng=rng,
        ), aggregate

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

        networks = ModuleDict(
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
                'repr': PPORepresentation(
                    hidden_dims=tuple(config['repr_hidden_dims']),
                    latent_dim=int(config['latent_dim']),
                    encoder=encoders.get('repr'),
                ),
                'sf': GoalConditionedPPOSuccessorFeature(
                    hidden_dims=tuple(config['sf_hidden_dims']),
                    latent_dim=int(config['latent_dim']),
                    num_ensembles=2,
                    gc_encoder=encoders.get('sf'),
                ),
            }
        )
        network_args = {
            'actor': (observations, latents, True),
            'value': (observations, latents, True),
            'repr': (observations,),
            'sf': (observations, latents, actions, True),
        }

        if config.get('anneal_lr', True) and config.get('total_minibatch_updates'):
            learning_rate = optax.linear_schedule(
                init_value=float(config['lr']),
                end_value=0.0,
                transition_steps=max(int(config['total_minibatch_updates']), 1),
            )
        else:
            learning_rate = float(config['lr'])

        tx = optax.chain(
            optax.clip_by_global_norm(float(config['max_grad_norm'])),
            optax.adam(learning_rate=learning_rate, eps=float(config['adam_eps'])),
        )
        params = networks.init(init_rng, **network_args)['params']
        network = TrainState.create(networks, params, tx=tx)

        return cls(
            rng=rng,
            network=network,
            target_repr_params=params['modules_repr'],
            target_sf_params=params['modules_sf'],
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
            repr_hidden_dims=(64, 64),
            sf_hidden_dims=(64, 64),
            num_skill_rollouts=8,
            rollout_horizon=256,
            num_minibatches=32,
            update_epochs=10,
            anneal_lr=True,
            discount=0.99,
            gae_lambda=0.95,
            clip_coef=0.2,
            clip_vloss=True,
            ent_coef=0.0,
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
            encoder=ml_collections.config_dict.placeholder(str),
            ant_legacy_reward_override=False,
        )
    )
