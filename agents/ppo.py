import collections
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.encoders import encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import Actor, Value


class PPOAgent(flax.struct.PyTreeNode):
    """Proximal Policy Optimization (PPO) agent for continuous control.

    This implementation uses a tanh-squashed Gaussian actor and a state-value
    function, matching the action interface used by the rest of the codebase.
    """

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    def actor_loss(self, batch, grad_params):
        """Compute the PPO clipped policy loss."""
        dist = self.network.select('actor')(batch['observations'], params=grad_params)
        log_probs = dist.log_prob(batch['actions'])

        log_ratio = log_probs - batch['log_probs']
        ratio = jnp.exp(log_ratio)

        unclipped_objective = ratio * batch['advantages']
        clipped_ratio = jnp.clip(
            ratio,
            1.0 - self.config['clip_coef'],
            1.0 + self.config['clip_coef'],
        )
        clipped_objective = clipped_ratio * batch['advantages']

        actor_loss = -jnp.minimum(unclipped_objective, clipped_objective).mean()
        entropy = -log_probs.mean()
        approx_kl = ((ratio - 1.0) - log_ratio).mean()
        clip_frac = jnp.mean(jnp.abs(ratio - 1.0) > self.config['clip_coef'])

        if self.config['tanh_squash']:
            action_std = dist._distribution.stddev().mean()
        else:
            action_std = dist.stddev().mean()

        return actor_loss, {
            'actor_loss': actor_loss,
            'entropy': entropy,
            'approx_kl': approx_kl,
            'clip_frac': clip_frac,
            'ratio': ratio.mean(),
            'std': action_std,
        }

    def value_loss(self, batch, grad_params):
        """Compute the value loss, optionally with PPO-style value clipping."""
        values = self.network.select('value')(batch['observations'], params=grad_params)
        returns = batch['returns']

        if self.config['clip_vloss']:
            values_old = batch['values']
            values_clipped = values_old + jnp.clip(
                values - values_old,
                -self.config['clip_coef'],
                self.config['clip_coef'],
            )
            value_loss_unclipped = jnp.square(values - returns)
            value_loss_clipped = jnp.square(values_clipped - returns)
            value_loss = 0.5 * jnp.maximum(value_loss_unclipped, value_loss_clipped).mean()
        else:
            value_loss = 0.5 * jnp.square(values - returns).mean()

        value_mean = values.mean()
        value_var = jnp.var(values)

        return value_loss, {
            'value_loss': value_loss,
            'value_mean': value_mean,
            'value_var': value_var,
        }

    @jax.jit
    def total_loss(self, batch, grad_params):
        """Compute the total PPO loss."""
        info = {}

        actor_loss, actor_info = self.actor_loss(batch, grad_params)
        for k, v in actor_info.items():
            info[f'actor/{k}'] = v

        value_loss, value_info = self.value_loss(batch, grad_params)
        for k, v in value_info.items():
            info[f'value/{k}'] = v

        entropy_bonus = info['actor/entropy']
        loss = actor_loss + self.config['vf_coef'] * value_loss - self.config['ent_coef'] * entropy_bonus
        info['loss/total'] = loss

        return loss, info

    @jax.jit
    def update(self, batch):
        """Apply one PPO minibatch update."""
        new_rng, _ = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def sample_actions(
        self,
        observations,
        seed=None,
        temperature=1.0,
    ):
        """Sample actions from the actor.

        When temperature is zero, return the policy mode for deterministic
        evaluation.
        """
        dist = self.network.select('actor')(observations, temperature=temperature)

        def sample_fn(_):
            return dist.sample(seed=seed)

        def mode_fn(_):
            return dist.mode()

        actions = jax.lax.cond(
            jnp.asarray(temperature) > 0,
            sample_fn,
            mode_fn,
            operand=None,
        )
        actions = jnp.clip(actions, -1, 1)
        return actions

    @jax.jit
    def sample_actions_log_probs_and_values(
        self,
        observations,
        seed=None,
        temperature=1.0,
    ):
        """Sample training-time actions together with their log-probs and values."""
        dist = self.network.select('actor')(observations, temperature=temperature)
        actions = dist.sample(seed=seed)
        log_probs = dist.log_prob(actions)
        actions = jnp.clip(actions, -1, 1)
        values = self.network.select('value')(observations)
        return actions, log_probs, values

    @jax.jit
    def get_values(self, observations):
        """Return value estimates for the observations."""
        return self.network.select('value')(observations)

    @classmethod
    def create(
        cls,
        seed,
        example_batch,
        config,
    ):
        """Create a new PPO agent.

        Args:
            seed: Random seed.
            example_batch: Example batch containing observations and actions.
            config: Configuration dictionary.
        """
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_observations = example_batch['observations']
        ex_actions = example_batch['actions']
        action_dim = ex_actions.shape[-1]

        encoders = dict()
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            encoders['actor'] = encoder_module()
            encoders['value'] = encoder_module()

        actor_def = Actor(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            layer_norm=config['actor_layer_norm'],
            tanh_squash=config['tanh_squash'],
            state_dependent_std=config['state_dependent_std'],
            const_std=False,
            final_fc_init_scale=config['actor_fc_scale'],
            encoder=encoders.get('actor'),
        )
        value_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['value_layer_norm'],
            num_ensembles=1,
            encoder=encoders.get('value'),
        )

        network_info = dict(
            actor=(actor_def, (ex_observations,)),
            value=(value_def, (ex_observations,)),
        )
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.chain(
            optax.clip_by_global_norm(config['max_grad_norm']),
            optax.adam(learning_rate=config['lr'], eps=config['adam_eps']),
        )
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx)

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name='ppo',  # Agent name.
            lr=3e-4,  # Learning rate.
            batch_size=256,  # PPO minibatch size.
            actor_hidden_dims=(512, 512, 512, 512),  # Actor network hidden dimensions.
            value_hidden_dims=(512, 512, 512, 512),  # Value network hidden dimensions.
            actor_layer_norm=True,  # Whether to use layer normalization for the actor.
            value_layer_norm=True,  # Whether to use layer normalization for the value network.
            discount=0.99,  # Discount factor.
            gae_lambda=0.95,  # GAE lambda.
            clip_coef=0.2,  # PPO clipping coefficient.
            clip_vloss=True,  # Whether to clip the value loss.
            vf_coef=0.5,  # Value loss coefficient.
            ent_coef=0.0,  # Entropy bonus coefficient.
            max_grad_norm=0.5,  # Global gradient clipping norm.
            adam_eps=1e-5,  # Adam epsilon.
            tanh_squash=True,  # Whether to squash actions with tanh.
            state_dependent_std=True,  # Whether to use state-dependent standard deviations for actor.
            actor_fc_scale=0.01,  # Final layer initialization scale for actor.
            normalize_advantages=True,  # Whether to normalize advantages before PPO updates.
            target_kl=ml_collections.config_dict.placeholder(float),  # Optional KL early-stopping threshold.
            encoder=ml_collections.config_dict.placeholder(str),  # Visual encoder name (None, 'impala_small', etc.)
        )
    )
    return config
