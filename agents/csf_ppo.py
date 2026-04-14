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
from utils.flax_utils import TrainState, nonpytree_field
from utils.networks import GCValue, Value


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
    return successor_features, values


class CSFPPOAgent(flax.struct.PyTreeNode):
    uses_latents = True
    needs_next_actions = False
    is_on_policy = True

    rng: Any
    repr_state: TrainState
    sf_state: TrainState
    target_repr_params: Any
    target_sf_params: Any
    actor_state: TrainState
    config: Any = nonpytree_field()

    def _representation_delta(self, observations, next_observations, repr_params=None):
        state_reprs = self.repr_state(observations, params=repr_params)
        next_state_reprs = self.repr_state(next_observations, params=repr_params)
        if self.config['normalize_repr']:
            state_reprs = _unit_normalize(state_reprs)
            next_state_reprs = _unit_normalize(next_state_reprs)
        return state_reprs, next_state_reprs, next_state_reprs - state_reprs

    def _target_representation_delta(self, observations, next_observations):
        state_reprs = self.repr_state(observations, params=self.target_repr_params)
        next_state_reprs = self.repr_state(next_observations, params=self.target_repr_params)
        if self.config['normalize_repr']:
            state_reprs = _unit_normalize(state_reprs)
            next_state_reprs = _unit_normalize(next_state_reprs)
        return next_state_reprs - state_reprs

    def _estimate_expected_successor_features(
        self,
        observations,
        latents,
        *,
        actor_params=None,
        sf_params=None,
        seed,
    ):
        dist = self.actor_state(
            observations,
            latents,
            goal_encoded=True,
            params=actor_params,
        )
        sampled_actions = dist.sample(seed=seed, sample_shape=(int(self.config['vpsi_num_action_samples']),))
        sampled_actions = jnp.clip(sampled_actions, -1, 1)

        num_samples = sampled_actions.shape[0]
        batch_size = observations.shape[0]

        flat_observations = jnp.repeat(observations[None], num_samples, axis=0).reshape(
            (num_samples * batch_size, *observations.shape[1:])
        )
        flat_latents = jnp.repeat(latents[None], num_samples, axis=0).reshape((num_samples * batch_size, latents.shape[-1]))
        flat_actions = sampled_actions.reshape((num_samples * batch_size, sampled_actions.shape[-1]))

        successor_features = self.sf_state(
            flat_observations,
            flat_latents,
            flat_actions,
            goal_encoded=True,
            params=sf_params,
        )
        successor_features, values = _aggregate_successor_features(
            successor_features,
            flat_latents,
            self.config['q_agg'],
        )
        successor_features = successor_features.reshape((num_samples, batch_size, -1)).mean(axis=0)
        values = values.reshape((num_samples, batch_size)).mean(axis=0)
        return successor_features, values

    def repr_loss(self, batch, grad_params, rng):
        _, _, delta_reprs = self._representation_delta(
            batch['observations'],
            batch['next_observations'],
            repr_params=grad_params,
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
            'repr_loss': loss,
            'inner': positive_scores.mean(),
            'log_sum_exp': log_sum_exp.mean(),
        }

    def sf_loss(self, batch, grad_params, rng):
        target_delta_reprs = self._target_representation_delta(
            batch['observations'],
            batch['next_observations'],
        )
        next_sf, next_values = self._estimate_expected_successor_features(
            batch['next_observations'],
            batch['latents'],
            actor_params=self.actor_state.params,
            sf_params=self.target_sf_params,
            seed=rng,
        )

        target_sf = target_delta_reprs + self.config['discount'] * batch['masks'][:, None] * next_sf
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
            'critic_loss': loss,
            'q_mean': qs.mean(),
            'q_max': qs.max(),
            'q_min': qs.min(),
            'target_q_mean': next_values.mean(),
        }

    def actor_loss(self, batch, grad_params, rng):
        dist = self.actor_state(
            batch['observations'],
            batch['latents'],
            goal_encoded=True,
            params=grad_params,
        )
        new_log_probs = dist.log_prob(batch['actions'])
        entropy = dist.entropy()

        advantages = batch['advantages']
        if self.config['normalize_advantages']:
            advantages = (advantages - advantages.mean()) / jnp.maximum(advantages.std(), 1e-8)

        log_ratio = new_log_probs - batch['log_probs']
        ratio = jnp.exp(log_ratio)
        pg_loss_1 = -advantages * ratio
        pg_loss_2 = -advantages * jnp.clip(
            ratio,
            1.0 - self.config['clip_coef'],
            1.0 + self.config['clip_coef'],
        )
        policy_loss = jnp.maximum(pg_loss_1, pg_loss_2).mean()
        entropy_loss = entropy.mean()
        loss = policy_loss - self.config['ent_coef'] * entropy_loss

        old_approx_kl = (-log_ratio).mean()
        approx_kl = ((ratio - 1.0) - log_ratio).mean()
        clipfrac = jnp.mean(jnp.abs(ratio - 1.0) > self.config['clip_coef'])

        return loss, {
            'actor_loss': loss,
            'policy_loss': policy_loss,
            'entropy': entropy_loss,
            'old_approx_kl': old_approx_kl,
            'approx_kl': approx_kl,
            'clipfrac': clipfrac,
            'std': dist.stddev().mean(),
        }

    @jax.jit
    def compute_intrinsic_rewards(self, observations, next_observations, latents):
        _, _, delta_reprs = self._representation_delta(observations, next_observations)
        return jnp.sum(delta_reprs * latents, axis=-1)

    @jax.jit
    def sample_actions(
        self,
        observations,
        latents=None,
        seed=None,
        temperature=1.0,
    ):
        scaled_temperature = jnp.maximum(jnp.asarray(temperature), 1e-6)
        dist = self.actor_state(
            observations,
            latents,
            goal_encoded=True,
            temperature=scaled_temperature,
        )
        actions = _sample_or_mode(dist, seed=seed, temperature=temperature)
        return jnp.clip(actions, -1, 1)

    @jax.jit
    def sample_actions_and_values(self, observations, latents, seed):
        action_rng, value_rng = jax.random.split(seed)
        dist = self.actor_state(observations, latents, goal_encoded=True)
        actions = dist.sample(seed=action_rng)
        actions = jnp.clip(actions, -1, 1)
        log_probs = dist.log_prob(actions)
        _, values = self._estimate_expected_successor_features(
            observations,
            latents,
            actor_params=self.actor_state.params,
            sf_params=self.sf_state.params,
            seed=value_rng,
        )
        return actions, log_probs, values

    @jax.jit
    def get_values(self, observations, latents, seed):
        _, values = self._estimate_expected_successor_features(
            observations,
            latents,
            actor_params=self.actor_state.params,
            sf_params=self.sf_state.params,
            seed=seed,
        )
        return values

    def update(self, batch):
        rollout_batch_size = int(batch['observations'].shape[0])
        minibatch_size = min(int(self.config['batch_size']), rollout_batch_size)
        num_minibatches = max(1, int(np.ceil(rollout_batch_size / max(minibatch_size, 1))))
        target_updates = max(1, int(self.config['gradient_updates_per_batch']))
        full_epochs, remainder_updates = divmod(target_updates, num_minibatches)

        repr_state = self.repr_state
        sf_state = self.sf_state
        actor_state = self.actor_state
        target_repr_params = self.target_repr_params
        target_sf_params = self.target_sf_params
        rng = self.rng
        metrics = []
        stop_early = False
        completed_minibatches = 0

        def apply_minibatch(mb_inds, working_rng):
            nonlocal repr_state, sf_state, actor_state, target_repr_params, target_sf_params, stop_early, completed_minibatches
            repr_rng, sf_rng, actor_rng = jax.random.split(working_rng, 3)
            minibatch = jax.tree_util.tree_map(lambda array: array[mb_inds], batch)
            working_agent = self.replace(
                rng=rng,
                repr_state=repr_state,
                sf_state=sf_state,
                actor_state=actor_state,
                target_repr_params=target_repr_params,
                target_sf_params=target_sf_params,
            )

            repr_state, repr_info = repr_state.apply_loss_fn(
                loss_fn=lambda grad_params: working_agent.repr_loss(minibatch, grad_params, repr_rng)
            )
            working_agent = working_agent.replace(repr_state=repr_state)

            sf_state, sf_info = sf_state.apply_loss_fn(
                loss_fn=lambda grad_params: working_agent.sf_loss(minibatch, grad_params, sf_rng)
            )
            working_agent = working_agent.replace(sf_state=sf_state)

            actor_state, actor_info = actor_state.apply_loss_fn(
                loss_fn=lambda grad_params: working_agent.actor_loss(minibatch, grad_params, actor_rng)
            )

            target_repr_params = _update_target_params(
                repr_state.params,
                target_repr_params,
                self.config['tau'],
            )
            target_sf_params = _update_target_params(
                sf_state.params,
                target_sf_params,
                self.config['tau'],
            )

            info = {}
            info.update({f'repr/{key}': value for key, value in repr_info.items()})
            info.update({f'sf/{key}': value for key, value in sf_info.items()})
            info.update({f'actor/{key}': value for key, value in actor_info.items()})

            info_np = {key: float(np.asarray(value)) for key, value in info.items()}
            metrics.append(info_np)
            completed_minibatches += 1
            if self.config['target_kl'] is not None and info_np['actor/approx_kl'] > self.config['target_kl']:
                stop_early = True

        for _ in range(full_epochs):
            rng, perm_rng = jax.random.split(rng)
            permutation = np.asarray(jax.random.permutation(perm_rng, rollout_batch_size))
            for start in range(0, rollout_batch_size, minibatch_size):
                mb_inds = permutation[start:start + minibatch_size]
                if len(mb_inds) == 0:
                    continue
                rng, mb_rng = jax.random.split(rng)
                apply_minibatch(mb_inds, mb_rng)
                if stop_early:
                    break
            if stop_early:
                break

        if not stop_early and remainder_updates > 0:
            rng, perm_rng = jax.random.split(rng)
            permutation = np.asarray(jax.random.permutation(perm_rng, rollout_batch_size))
            for update_idx in range(remainder_updates):
                start = update_idx * minibatch_size
                end = min(start + minibatch_size, rollout_batch_size)
                if start >= rollout_batch_size:
                    break
                mb_inds = permutation[start:end]
                if len(mb_inds) == 0:
                    continue
                rng, mb_rng = jax.random.split(rng)
                apply_minibatch(mb_inds, mb_rng)
                if stop_early:
                    break

        if metrics:
            aggregate = {key: float(np.mean([metric[key] for metric in metrics])) for key in metrics[0]}
        else:
            aggregate = {}

        aggregate['num_minibatches'] = float(completed_minibatches)
        aggregate['stopped_early'] = float(stop_early)
        aggregate['intrinsic_reward_mean'] = float(np.asarray(batch['intrinsic_rewards']).mean())
        aggregate['advantages_mean'] = float(np.asarray(batch['advantages']).mean())
        aggregate['returns_mean'] = float(np.asarray(batch['returns']).mean())

        return self.replace(
            rng=rng,
            repr_state=repr_state,
            sf_state=sf_state,
            actor_state=actor_state,
            target_repr_params=target_repr_params,
            target_sf_params=target_sf_params,
        ), aggregate

    @partial(jax.jit, static_argnames=('batch_size',))
    def sample_latents(self, batch_size, seed):
        latents = jax.random.normal(seed, shape=(batch_size, self.config['latent_dim']))
        return _unit_normalize(latents)

    @classmethod
    def create(cls, seed, example_batch, config):
        rng = jax.random.PRNGKey(seed)
        rng, repr_rng, sf_rng, actor_rng = jax.random.split(rng, 4)

        ex_observations = example_batch['observations']
        ex_actions = example_batch['actions']
        ex_latents = jnp.zeros((ex_observations.shape[0], config['latent_dim']), dtype=jnp.float32)
        action_dim = ex_actions.shape[-1]
        config = dict(config)

        encoders = {}
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            encoders['repr'] = encoder_module()
            encoders['sf'] = GCEncoder(state_encoder=encoder_module())
            encoders['actor'] = GCEncoder(state_encoder=encoder_module())

        repr_def = Value(
            value_dim=config['latent_dim'],
            hidden_dims=config['repr_hidden_dims'],
            layer_norm=config['repr_layer_norm'],
            num_ensembles=1,
            encoder=encoders.get('repr'),
            activations=config['repr_activation'],
        )
        sf_def = GCValue(
            value_dim=config['latent_dim'],
            hidden_dims=config['sf_hidden_dims'],
            layer_norm=config['sf_layer_norm'],
            num_ensembles=2,
            gc_encoder=encoders.get('sf'),
            activations=config['sf_activation'],
        )
        actor_def = GoalConditionedPPOActor(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            gc_encoder=encoders.get('actor'),
        )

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
        repr_params = repr_def.init(repr_rng, ex_observations)['params']
        repr_state = TrainState.create(repr_def, repr_params, tx=tx)

        sf_params = sf_def.init(sf_rng, ex_observations, ex_latents, ex_actions, True)['params']
        sf_state = TrainState.create(sf_def, sf_params, tx=tx)

        actor_params = actor_def.init(actor_rng, ex_observations, ex_latents, True)['params']
        actor_state = TrainState.create(actor_def, actor_params, tx=tx)

        return cls(
            rng=rng,
            repr_state=repr_state,
            sf_state=sf_state,
            target_repr_params=repr_params,
            target_sf_params=sf_params,
            actor_state=actor_state,
            config=_freeze_config(config),
        )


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


def get_config():
    return ml_collections.ConfigDict(
        dict(
            agent_name='csf_ppo',
            lr=1e-4,
            batch_size=256,
            gradient_updates_per_batch=50,
            num_skill_rollouts=8,
            rollout_horizon=200,
            vpsi_num_action_samples=8,
            anneal_lr=True,
            adam_eps=1e-5,
            repr_hidden_dims=(1024, 1024),
            sf_hidden_dims=(1024, 1024),
            actor_hidden_dims=(1024, 1024),
            repr_layer_norm=False,
            sf_layer_norm=False,
            actor_layer_norm=False,
            repr_activation='relu',
            sf_activation='relu',
            actor_activation='tanh',
            discount=0.99,
            gae_lambda=0.95,
            clip_coef=0.2,
            ent_coef=0.0,
            max_grad_norm=0.5,
            target_kl=ml_collections.config_dict.placeholder(float),
            normalize_advantages=True,
            normalize_rewards=True,
            clip_rewards=10.0,
            tau=0.005,
            tanh_squash=False,
            state_dependent_std=False,
            actor_fc_scale=0.01,
            normalize_repr=False,
            latent_dim=2,
            q_agg='min',
            logsumexp_coef=5.0,
            encoder=ml_collections.config_dict.placeholder(str),
            normalize_observations=True,
            observation_normalizer_mode='online',
            ant_legacy_reward_override=False,
        )
    )
