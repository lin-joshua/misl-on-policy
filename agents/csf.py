from functools import partial
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.encoders import GCEncoder, encoder_modules
from utils.flax_utils import TrainState, nonpytree_field
from utils.networks import GCActor, GCValue, ScalarParam, Value


def _freeze_config(config):
    if hasattr(config, 'to_dict'):
        return flax.core.freeze(config.to_dict())
    return flax.core.freeze(dict(config))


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


def _select_min_successor_features(successor_features, latents):
    qs = jnp.einsum('ebd,bd->eb', successor_features, latents)
    min_indices = jnp.argmin(qs, axis=0)[None, :, None]
    min_successor_features = jnp.take_along_axis(successor_features, min_indices, axis=0).squeeze(axis=0)
    return min_successor_features, qs


class CSFAgent(flax.struct.PyTreeNode):
    """Contrastive Successor Features (CSF) agent."""

    uses_latents = True
    needs_next_actions = False

    rng: Any
    repr_state: TrainState
    sf_state: TrainState
    target_sf_params: Any
    actor_state: TrainState
    alpha_state: TrainState
    config: Any = nonpytree_field()

    def _representation_delta(self, observations, next_observations, repr_params=None):
        state_reprs = self.repr_state(observations, params=repr_params)
        next_state_reprs = self.repr_state(next_observations, params=repr_params)
        if self.config['normalize_repr']:
            state_reprs = _unit_normalize(state_reprs)
            next_state_reprs = _unit_normalize(next_state_reprs)
        return state_reprs, next_state_reprs, next_state_reprs - state_reprs

    def _alpha(self):
        return jnp.exp(self.alpha_state())

    def repr_loss(self, batch, grad_params, rng):
        _, _, delta_reprs = self._representation_delta(
            batch['observations'],
            batch['next_observations'],
            repr_params=grad_params,
        )
        latents = batch['latents']

        positive_scores = jnp.sum(delta_reprs * latents, axis=-1)
        if self.config['sample_new_z']:
            negative_latents = self.sample_latents(self.config['num_negative_z'], seed=rng)
            negative_scores = delta_reprs @ negative_latents.T
        else:
            negative_scores = delta_reprs @ latents.T
            negative_scores = jnp.where(
                jnp.eye(negative_scores.shape[0], dtype=bool),
                -jnp.inf,
                negative_scores,
            )

        log_sum_exp = jax.nn.logsumexp(negative_scores, axis=-1)
        loss = -(positive_scores - self.config['logsumexp_coef'] * log_sum_exp).mean()

        return loss, {
            'repr_loss': loss,
            'inner': positive_scores.mean(),
            'log_sum_exp': log_sum_exp.mean(),
        }

    def sf_loss(self, batch, grad_params, rng):
        rng, action_rng = jax.random.split(rng)
        latents = batch['latents']
        masks = jnp.ones_like(batch['masks']) if self.config['turn_off_dones'] else batch['masks']

        next_dist = self.actor_state(
            batch['next_observations'],
            latents,
            goal_encoded=True,
        )
        next_actions, next_log_probs = next_dist.sample_and_log_prob(seed=action_rng)
        next_actions = jnp.clip(next_actions, -1, 1)

        _, _, delta_reprs = self._representation_delta(batch['observations'], batch['next_observations'])
        target_next_sf = self.sf_state.model_def.apply(
            {'params': self.target_sf_params},
            batch['next_observations'],
            latents,
            next_actions,
            goal_encoded=True,
        )
        if self.config['q_agg'] == 'min':
            target_next_sf, next_qs = _select_min_successor_features(target_next_sf, latents)
        elif self.config['q_agg'] == 'mean':
            next_qs = jnp.einsum('ebd,bd->eb', target_next_sf, latents)
            target_next_sf = target_next_sf.mean(axis=0)
        else:
            raise NotImplementedError(f'Unsupported q_agg `{self.config["q_agg"]}`.')

        target_sf = delta_reprs + self.config['discount'] * masks[:, None] * target_next_sf
        if self.config['backup_entropy']:
            target_sf = target_sf - (
                self.config['discount']
                * masks[:, None]
                * next_log_probs[:, None]
                * self._alpha()
                * latents
            )

        successor_features = self.sf_state(
            batch['observations'],
            latents,
            batch['actions'],
            goal_encoded=True,
            params=grad_params,
        )
        loss = jnp.square(successor_features - target_sf[None]).mean()
        qs = jnp.einsum('ebd,bd->eb', successor_features, latents)

        return loss, {
            'critic_loss': loss,
            'q_mean': qs.mean(),
            'q_max': qs.max(),
            'q_min': qs.min(),
            'target_q_mean': next_qs.mean(),
        }

    def actor_loss(self, batch, grad_params, rng):
        dist = self.actor_state(
            batch['observations'],
            batch['latents'],
            goal_encoded=True,
            params=grad_params,
        )
        actions, log_probs = dist.sample_and_log_prob(seed=rng)
        actions = jnp.clip(actions, -1, 1)

        successor_features = self.sf_state(
            batch['observations'],
            batch['latents'],
            actions,
            goal_encoded=True,
        )
        qs = jnp.einsum('ebd,bd->eb', successor_features, batch['latents'])
        if self.config['q_agg'] == 'min':
            q = qs.min(axis=0)
        elif self.config['q_agg'] == 'mean':
            q = qs.mean(axis=0)
        else:
            raise NotImplementedError(f'Unsupported q_agg `{self.config["q_agg"]}`.')

        q_term = -q.mean()
        if self.config['normalize_q_loss']:
            q_term = q_term * jax.lax.stop_gradient(1.0 / jnp.maximum(jnp.abs(q).mean(), 1e-6))

        alpha = self._alpha()
        entropy_term = (alpha * log_probs).mean()
        loss = entropy_term + q_term

        return loss, {
            'actor_loss': loss,
            'entropy_loss': entropy_term,
            'q_loss': q_term,
            'alpha': alpha,
            'entropy': -log_probs.mean(),
            'q': q.mean(),
            'std': dist._distribution.stddev().mean() if self.config['tanh_squash'] else dist.stddev().mean(),
        }

    def alpha_loss(self, batch, grad_params, rng):
        dist = self.actor_state(batch['observations'], batch['latents'], goal_encoded=True)
        _, log_probs = dist.sample_and_log_prob(seed=rng)

        log_alpha = self.alpha_state(params=grad_params)
        loss = -(log_alpha * jax.lax.stop_gradient(log_probs + self.config['target_entropy'])).mean()

        return loss, {
            'alpha_loss': loss,
            'alpha': jnp.exp(log_alpha),
            'log_alpha': log_alpha,
            'entropy': -log_probs.mean(),
        }

    @jax.jit
    def update(self, batch):
        new_rng, rng = jax.random.split(self.rng)
        repr_rng, sf_rng, actor_rng, alpha_rng = jax.random.split(rng, 4)

        repr_state, repr_info = self.repr_state.apply_loss_fn(
            loss_fn=lambda grad_params: self.repr_loss(batch, grad_params, repr_rng)
        )
        repr_agent = self.replace(repr_state=repr_state)

        sf_state, sf_info = repr_agent.sf_state.apply_loss_fn(
            loss_fn=lambda grad_params: repr_agent.sf_loss(batch, grad_params, sf_rng)
        )
        critic_agent = repr_agent.replace(sf_state=sf_state)

        actor_state, actor_info = critic_agent.actor_state.apply_loss_fn(
            loss_fn=lambda grad_params: critic_agent.actor_loss(batch, grad_params, actor_rng)
        )
        actor_agent = critic_agent.replace(actor_state=actor_state)

        alpha_state, alpha_info = actor_agent.alpha_state.apply_loss_fn(
            loss_fn=lambda grad_params: actor_agent.alpha_loss(batch, grad_params, alpha_rng)
        )

        target_sf_params = _update_target_params(
            sf_state.params,
            self.target_sf_params,
            self.config['tau'],
        )

        info = {}
        info.update({f'repr/{key}': value for key, value in repr_info.items()})
        info.update({f'sf/{key}': value for key, value in sf_info.items()})
        info.update({f'actor/{key}': value for key, value in actor_info.items()})
        info.update({f'alpha/{key}': value for key, value in alpha_info.items()})

        return actor_agent.replace(
            alpha_state=alpha_state,
            target_sf_params=target_sf_params,
            rng=new_rng,
        ), info

    @partial(jax.jit, static_argnames=('batch_size',))
    def sample_latents(self, batch_size, seed):
        latents = jax.random.normal(seed, shape=(batch_size, self.config['latent_dim']))
        return _unit_normalize(latents)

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
    def estimate_replay_priorities(self, batch):
        """Estimate replay priorities from current SF Q-head disagreement."""
        successor_features = self.sf_state(
            batch['observations'],
            batch['latents'],
            batch['actions'],
            goal_encoded=True,
        )
        qs = jnp.einsum('ebd,bd->eb', successor_features, batch['latents'])
        return jnp.std(qs, axis=0)

    @classmethod
    def create(cls, seed, example_batch, config):
        rng = jax.random.PRNGKey(seed)
        rng, repr_rng, sf_rng, actor_rng, alpha_rng = jax.random.split(rng, 5)

        ex_observations = example_batch['observations']
        ex_actions = example_batch['actions']
        ex_latents = jnp.zeros((ex_observations.shape[0], config['latent_dim']), dtype=jnp.float32)
        action_dim = ex_actions.shape[-1]

        if config['target_entropy'] is None:
            config['target_entropy'] = -config['target_entropy_multiplier'] * action_dim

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
        actor_def = GCActor(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            layer_norm=config['actor_layer_norm'],
            tanh_squash=config['tanh_squash'],
            state_dependent_std=config['state_dependent_std'],
            const_std=False,
            final_fc_init_scale=config['actor_fc_scale'],
            gc_encoder=encoders.get('actor'),
            activations=config['actor_activation'],
        )
        alpha_def = ScalarParam(init_value=float(jnp.log(config['alpha_init'])))

        tx = optax.adam(learning_rate=config['lr'])
        repr_params = repr_def.init(repr_rng, ex_observations)['params']
        repr_state = TrainState.create(repr_def, repr_params, tx=tx)

        sf_params = sf_def.init(sf_rng, ex_observations, ex_latents, ex_actions, True)['params']
        sf_state = TrainState.create(sf_def, sf_params, tx=tx)

        actor_params = actor_def.init(actor_rng, ex_observations, ex_latents, True)['params']
        actor_state = TrainState.create(actor_def, actor_params, tx=tx)

        alpha_params = alpha_def.init(alpha_rng)['params']
        alpha_state = TrainState.create(alpha_def, alpha_params, tx=tx)

        return cls(
            rng=rng,
            repr_state=repr_state,
            sf_state=sf_state,
            target_sf_params=sf_params,
            actor_state=actor_state,
            alpha_state=alpha_state,
            config=_freeze_config(config),
        )


def get_config():
    return ml_collections.ConfigDict(
        dict(
            agent_name='csf',
            lr=1e-4,
            batch_size=256,
            repr_hidden_dims=(1024, 1024),
            sf_hidden_dims=(1024, 1024),
            actor_hidden_dims=(1024, 1024),
            repr_layer_norm=False,
            sf_layer_norm=False,
            actor_layer_norm=False,
            discount=0.99,
            tau=0.005,
            tanh_squash=True,
            state_dependent_std=True,
            actor_fc_scale=0.01,
            alpha_init=0.01,
            normalize_repr=False,
            latent_dim=2,
            q_agg='min',
            logsumexp_coef=5.0,
            num_negative_z=256,
            sample_new_z=True,
            target_entropy=ml_collections.config_dict.placeholder(float),
            target_entropy_multiplier=0.5,
            backup_entropy=False,
            normalize_q_loss=False,
            turn_off_dones=True,
            random_action_warmup=False,
            replay_priority_mode='uniform',
            replay_priority_uniform_prob=0.75,
            replay_priority_epsilon=1e-6,
            replay_priority_cap=10.0,
            replay_priority_initial=1.0,
            replay_priority_update_period=64,
            encoder=ml_collections.config_dict.placeholder(str),
            repr_activation='relu',
            sf_activation='relu',
            actor_activation='tanh',
        )
    )
