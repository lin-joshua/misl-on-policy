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


class METRAAgent(flax.struct.PyTreeNode):
    """Metric-Aware Abstraction (METRA) agent."""

    uses_latents = True
    needs_next_actions = False

    rng: Any
    repr_state: TrainState
    critic_state: TrainState
    target_critic_params: Any
    actor_state: TrainState
    alpha_state: TrainState
    dual_lam_state: TrainState
    config: Any = nonpytree_field()

    def _alpha(self):
        return jnp.exp(self.alpha_state())

    def _repr_outputs(self, observations, next_observations, repr_params=None):
        cur_z = self.repr_state(observations, params=repr_params)
        next_z = self.repr_state(next_observations, params=repr_params)
        if self.config['normalize_repr']:
            cur_z = _unit_normalize(cur_z)
            next_z = _unit_normalize(next_z)
        target_z = cur_z if self.config['no_diff_in_rep'] else (next_z - cur_z)
        return cur_z, next_z, target_z

    def _intrinsic_rewards(self, batch, repr_params=None):
        cur_z, next_z, target_z = self._repr_outputs(
            batch['observations'],
            batch['next_observations'],
            repr_params=repr_params,
        )

        if self.config['discrete_latents']:
            denom = max(self.config['latent_dim'] - 1, 1)
            masks = (
                (batch['latents'] - batch['latents'].mean(axis=1, keepdims=True))
                * self.config['latent_dim']
                / denom
            )
            rewards = jnp.sum(target_z * masks, axis=-1)
        else:
            rewards = jnp.sum(target_z * batch['latents'], axis=-1)

        cst_penalty = 1.0 - jnp.square(next_z - cur_z).sum(axis=-1)
        cst_penalty = jnp.minimum(cst_penalty, self.config['dual_slack'])

        info = {
            'pure_reward_mean': rewards.mean(),
            'pure_reward_std': rewards.std(),
            'cst_penalty': cst_penalty.mean(),
            'phi_diff_l2': jnp.square(next_z - cur_z).sum(axis=-1).mean(),
            'phi_l2': jnp.square(cur_z).sum(axis=-1).mean(),
        }
        return rewards, cst_penalty, info

    def repr_loss(self, batch, grad_params):
        rewards, cst_penalty, info = self._intrinsic_rewards(batch, repr_params=grad_params)

        if self.config['dual_reg']:
            te_obj = rewards + jax.lax.stop_gradient(jnp.exp(self.dual_lam_state())) * cst_penalty
            info['dual_lam'] = jnp.exp(self.dual_lam_state())
        else:
            te_obj = rewards
            info['dual_lam'] = 0.0

        loss = -te_obj.mean()
        info.update(
            {
                'repr_loss': loss,
                'te_obj': te_obj.mean(),
            }
        )
        return loss, info

    def dual_lam_loss(self, cst_penalty_mean, grad_params):
        log_dual_lam = self.dual_lam_state(params=grad_params)
        loss = log_dual_lam * cst_penalty_mean
        return loss, {
            'dual_lam_loss': loss,
            'dual_lam': jnp.exp(log_dual_lam),
            'log_dual_lam': log_dual_lam,
        }

    def critic_loss(self, batch, grad_params, rng):
        rewards, _, reward_info = self._intrinsic_rewards(batch)
        rewards = rewards * self.config['reward_scale']
        masks = jnp.ones_like(batch['masks']) if self.config['turn_off_dones'] else batch['masks']

        next_dist = self.actor_state(
            batch['next_observations'],
            batch['latents'],
            goal_encoded=True,
        )
        next_actions, next_log_probs = next_dist.sample_and_log_prob(seed=rng)
        next_actions = jnp.clip(next_actions, -1, 1)

        target_qs = self.critic_state.model_def.apply(
            {'params': self.target_critic_params},
            batch['next_observations'],
            batch['latents'],
            next_actions,
            goal_encoded=True,
        )
        target_q = target_qs.min(axis=0)
        target_q = rewards + self.config['discount'] * masks * (target_q - self._alpha() * next_log_probs)

        critic_qs = self.critic_state(
            batch['observations'],
            batch['latents'],
            batch['actions'],
            goal_encoded=True,
            params=grad_params,
        )
        loss = 0.5 * jnp.square(critic_qs - target_q[None]).mean()

        info = dict(reward_info)
        info.update(
            {
                'critic_loss': loss,
                'q_mean': critic_qs.mean(),
                'q_max': critic_qs.max(),
                'q_min': critic_qs.min(),
                'target_q_mean': target_q.mean(),
            }
        )
        return loss, info

    def actor_loss(self, batch, grad_params, rng):
        dist = self.actor_state(
            batch['observations'],
            batch['latents'],
            goal_encoded=True,
            params=grad_params,
        )
        actions, log_probs = dist.sample_and_log_prob(seed=rng)
        actions = jnp.clip(actions, -1, 1)

        critic_qs = self.critic_state(
            batch['observations'],
            batch['latents'],
            actions,
            goal_encoded=True,
        )
        q = critic_qs.min(axis=0)
        alpha = self._alpha()
        loss = (alpha * log_probs - q).mean()

        return loss, {
            'actor_loss': loss,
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
        repr_rng, critic_rng, actor_rng, alpha_rng = jax.random.split(rng, 4)

        repr_state, repr_info = self.repr_state.apply_loss_fn(
            loss_fn=lambda grad_params: self.repr_loss(batch, grad_params)
        )
        repr_agent = self.replace(repr_state=repr_state)

        dual_lam_state = self.dual_lam_state
        dual_info = {}
        if self.config['dual_reg']:
            dual_lam_state, dual_info = self.dual_lam_state.apply_loss_fn(
                loss_fn=lambda grad_params: self.dual_lam_loss(repr_info['cst_penalty'], grad_params)
            )
            repr_agent = repr_agent.replace(dual_lam_state=dual_lam_state)

        critic_state, critic_info = repr_agent.critic_state.apply_loss_fn(
            loss_fn=lambda grad_params: repr_agent.critic_loss(batch, grad_params, critic_rng)
        )
        critic_agent = repr_agent.replace(critic_state=critic_state)

        actor_state, actor_info = critic_agent.actor_state.apply_loss_fn(
            loss_fn=lambda grad_params: critic_agent.actor_loss(batch, grad_params, actor_rng)
        )
        actor_agent = critic_agent.replace(actor_state=actor_state)

        alpha_state, alpha_info = actor_agent.alpha_state.apply_loss_fn(
            loss_fn=lambda grad_params: actor_agent.alpha_loss(batch, grad_params, alpha_rng)
        )

        target_critic_params = _update_target_params(
            critic_state.params,
            self.target_critic_params,
            self.config['tau'],
        )

        info = {}
        info.update({f'repr/{key}': value for key, value in repr_info.items()})
        info.update({f'dual/{key}': value for key, value in dual_info.items()})
        info.update({f'critic/{key}': value for key, value in critic_info.items()})
        info.update({f'actor/{key}': value for key, value in actor_info.items()})
        info.update({f'alpha/{key}': value for key, value in alpha_info.items()})

        return actor_agent.replace(
            alpha_state=alpha_state,
            dual_lam_state=dual_lam_state,
            target_critic_params=target_critic_params,
            rng=new_rng,
        ), info

    @partial(jax.jit, static_argnames=('batch_size',))
    def sample_latents(self, batch_size, seed):
        if self.config['discrete_latents']:
            indices = jax.random.randint(seed, shape=(batch_size,), minval=0, maxval=self.config['latent_dim'])
            return jax.nn.one_hot(indices, self.config['latent_dim'], dtype=jnp.float32)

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

    @classmethod
    def create(cls, seed, example_batch, config):
        rng = jax.random.PRNGKey(seed)
        rng, repr_rng, critic_rng, actor_rng, alpha_rng, dual_rng = jax.random.split(rng, 6)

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
            encoders['critic'] = GCEncoder(state_encoder=encoder_module())
            encoders['actor'] = GCEncoder(state_encoder=encoder_module())

        repr_def = Value(
            value_dim=config['latent_dim'],
            hidden_dims=config['repr_hidden_dims'],
            layer_norm=config['repr_layer_norm'],
            num_ensembles=1,
            encoder=encoders.get('repr'),
            activations=config['repr_activation'],
        )
        critic_def = GCValue(
            value_dim=1,
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['value_layer_norm'],
            num_ensembles=2,
            gc_encoder=encoders.get('critic'),
            activations=config['value_activation'],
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
        dual_lam_def = ScalarParam(init_value=float(jnp.log(config['dual_lam'])))

        tx = optax.adam(learning_rate=config['lr'])
        repr_params = repr_def.init(repr_rng, ex_observations)['params']
        repr_state = TrainState.create(repr_def, repr_params, tx=tx)

        critic_params = critic_def.init(critic_rng, ex_observations, ex_latents, ex_actions, True)['params']
        critic_state = TrainState.create(critic_def, critic_params, tx=tx)

        actor_params = actor_def.init(actor_rng, ex_observations, ex_latents, True)['params']
        actor_state = TrainState.create(actor_def, actor_params, tx=tx)

        alpha_params = alpha_def.init(alpha_rng)['params']
        alpha_state = TrainState.create(alpha_def, alpha_params, tx=tx)

        dual_lam_params = dual_lam_def.init(dual_rng)['params']
        dual_lam_state = TrainState.create(dual_lam_def, dual_lam_params, tx=tx)

        return cls(
            rng=rng,
            repr_state=repr_state,
            critic_state=critic_state,
            target_critic_params=critic_params,
            actor_state=actor_state,
            alpha_state=alpha_state,
            dual_lam_state=dual_lam_state,
            config=_freeze_config(config),
        )


def get_config():
    return ml_collections.ConfigDict(
        dict(
            agent_name='metra',
            lr=1e-4,
            batch_size=256,
            repr_hidden_dims=(1024, 1024),
            value_hidden_dims=(1024, 1024),
            actor_hidden_dims=(1024, 1024),
            repr_layer_norm=False,
            value_layer_norm=False,
            actor_layer_norm=False,
            discount=0.99,
            tau=0.005,
            tanh_squash=True,
            state_dependent_std=True,
            actor_fc_scale=0.01,
            alpha_init=0.01,
            target_entropy=ml_collections.config_dict.placeholder(float),
            target_entropy_multiplier=0.5,
            reward_scale=1.0,
            latent_dim=2,
            discrete_latents=False,
            dual_reg=True,
            dual_lam=30.0,
            dual_slack=1e-3,
            normalize_repr=False,
            no_diff_in_rep=False,
            turn_off_dones=True,
            random_action_warmup=False,
            encoder=ml_collections.config_dict.placeholder(str),
            repr_activation='relu',
            value_activation='relu',
            actor_activation='tanh',
        )
    )
