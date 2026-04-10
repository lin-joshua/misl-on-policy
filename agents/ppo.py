from typing import Any

import distrax
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import ml_collections
import numpy as np
import optax

from utils.flax_utils import ModuleDict, TrainState, nonpytree_field


def _freeze_config(config):
    if hasattr(config, 'to_dict'):
        return flax.core.freeze(config.to_dict())
    return flax.core.freeze(dict(config))


def _orthogonal_init(scale):
    return jax.nn.initializers.orthogonal(scale)


class PPOActor(nn.Module):
    hidden_dims: tuple[int, ...]
    action_dim: int

    @nn.compact
    def __call__(self, observations, temperature=1.0):
        x = observations.astype(jnp.float32)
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


class PPOValue(nn.Module):
    hidden_dims: tuple[int, ...]

    @nn.compact
    def __call__(self, observations):
        x = observations.astype(jnp.float32)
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


class PPOAgent(flax.struct.PyTreeNode):
    uses_latents = False
    needs_next_actions = False
    is_on_policy = True

    rng: Any
    network: TrainState
    config: Any = nonpytree_field()

    @jax.jit
    def sample_actions(self, observations, latents=None, seed=None, temperature=1.0):
        del latents
        dist = self.network.select('actor')(observations, temperature=temperature)
        sampled_actions = dist.sample(seed=seed)
        mode_actions = dist.mean()
        return jnp.where(jnp.asarray(temperature) <= 0, mode_actions, sampled_actions)

    @jax.jit
    def sample_actions_and_values(self, observations, seed):
        dist = self.network.select('actor')(observations)
        actions = dist.sample(seed=seed)
        log_probs = dist.log_prob(actions)
        values = self.network.select('value')(observations)
        return actions, log_probs, values

    @jax.jit
    def get_values(self, observations):
        return self.network.select('value')(observations)

    @jax.jit
    def _update_minibatch(self, network, batch):
        def loss_fn(grad_params):
            dist = network.select('actor')(batch['observations'], params=grad_params)
            new_log_probs = dist.log_prob(batch['actions'])
            entropy = dist.entropy()
            new_values = network.select('value')(batch['observations'], params=grad_params)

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
            loss = policy_loss - self.config['ent_coef'] * entropy_loss + self.config['vf_coef'] * value_loss

            old_approx_kl = (-log_ratio).mean()
            approx_kl = ((ratio - 1.0) - log_ratio).mean()
            clipfrac = jnp.mean(jnp.abs(ratio - 1.0) > self.config['clip_coef'])

            return loss, {
                'loss': loss,
                'policy_loss': policy_loss,
                'value_loss': value_loss,
                'entropy': entropy_loss,
                'old_approx_kl': old_approx_kl,
                'approx_kl': approx_kl,
                'clipfrac': clipfrac,
                'std': dist.stddev().mean(),
            }

        new_network, info = network.apply_loss_fn(loss_fn)
        return new_network, info

    def update(self, batch):
        batch_size = int(batch['observations'].shape[0])
        num_minibatches = min(int(self.config['num_minibatches']), batch_size)
        minibatch_size = max(1, batch_size // max(1, num_minibatches))

        network = self.network
        rng = self.rng
        metrics = []
        stop_early = False

        for _ in range(int(self.config['update_epochs'])):
            rng, perm_rng = jax.random.split(rng)
            permutation = np.asarray(jax.random.permutation(perm_rng, batch_size))
            for start in range(0, batch_size, minibatch_size):
                mb_inds = permutation[start:start + minibatch_size]
                minibatch = jax.tree_util.tree_map(lambda array: array[mb_inds], batch)
                network, info = self._update_minibatch(network, minibatch)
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
            }

        y_pred = np.asarray(batch['values'])
        y_true = np.asarray(batch['returns'])
        var_y = float(np.var(y_true))
        aggregate['explained_variance'] = float('nan') if var_y == 0.0 else 1.0 - float(np.var(y_true - y_pred) / var_y)
        aggregate['num_minibatches'] = float(len(metrics))
        aggregate['stopped_early'] = float(stop_early)

        return self.replace(network=network, rng=rng), aggregate

    @classmethod
    def create(cls, seed, example_batch, config):
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng)

        observations = example_batch['observations']
        action_dim = int(example_batch['actions'].shape[-1])
        config = dict(config)
        config['action_dim'] = action_dim

        networks = ModuleDict(
            {
                'actor': PPOActor(
                    hidden_dims=tuple(config['actor_hidden_dims']),
                    action_dim=action_dim,
                ),
                'value': PPOValue(hidden_dims=tuple(config['value_hidden_dims'])),
            }
        )
        network_args = {
            'actor': (observations,),
            'value': (observations,),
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

        return cls(rng=rng, network=network, config=_freeze_config(config))


def get_config():
    return ml_collections.ConfigDict(
        dict(
            agent_name='ppo',
            lr=3e-4,
            adam_eps=1e-5,
            actor_hidden_dims=(64, 64),
            value_hidden_dims=(64, 64),
            rollout_steps=256,
            num_envs=8,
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
            normalize_observations=True,
            clip_observations=10.0,
            normalize_rewards=True,
            clip_rewards=10.0,
        )
    )
