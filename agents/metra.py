import copy
from functools import partial
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax
from utils.encoders import GCEncoder, encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import GCActor, GCValue, Value, LogParam


class METRAAgent(flax.struct.PyTreeNode):
    """Metric-Aware Abstraction (METRA) agent."""

    uses_latents = True
    needs_next_actions = False

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    def repr_loss(self, batch, grad_params):
        """Compute the state representation loss."""
        observations = batch['observations']
        next_observations = batch['next_observations']
        latents = batch['latents']

        state_reprs = self.network.select('repr')(observations, params=grad_params)
        next_state_reprs = self.network.select('repr')(next_observations, params=grad_params)
        if self.config['normalize_repr']:
            state_reprs = state_reprs / jnp.linalg.norm(
                state_reprs, axis=-1, keepdims=True) * jnp.sqrt(self.config['latent_dim'])
            next_state_reprs = next_state_reprs / jnp.linalg.norm(
                next_state_reprs, axis=-1, keepdims=True) * jnp.sqrt(self.config['latent_dim'])

        logits = jnp.einsum('ik,jk->ij', next_state_reprs - state_reprs, latents)
        inners = jnp.diag(logits)
        log_sum_exps = jax.nn.logsumexp(logits, axis=-1)

        repr_loss = -(inners - self.config['logsumexp_coef'] * log_sum_exps).mean()

        return repr_loss, {
            'repr_loss': repr_loss,
            'inner': inners.mean(),
            'log_sum_exp': log_sum_exps.mean(),
        }

    def critic_loss(self, batch, grad_params, rng):
        """Compute the successor feature loss."""
        rng, sample_rng = jax.random.split(rng)

        observations = batch['observations']
        next_observations = batch['next_observations']
        actions = batch['actions']
        masks = batch['masks']
        latents = batch['latents']

        next_dist = self.network.select('actor')(
            next_observations, latents, goal_encoded=True)
        next_actions, next_log_probs = next_dist.sample_and_log_prob(
            seed=sample_rng)
        next_actions = jnp.clip(next_actions, -1, 1)

        state_reprs = self.network.select('repr')(observations)
        next_state_reprs = self.network.select('repr')(next_observations)
        if self.config['normalize_repr']:
            state_reprs = state_reprs / jnp.linalg.norm(state_reprs) * jnp.sqrt(self.config['latent_dim'])
            next_state_reprs = next_state_reprs / jnp.linalg.norm(next_state_reprs) * jnp.sqrt(self.config['latent_dim'])

        next_sf = self.network.select('target_critic')(
            next_observations, latents, next_actions, goal_encoded=True)

        next_qs = jnp.einsum('ijk,jk->ij', next_sf, latents)
        if self.config['q_agg'] == 'min':
            min_idxs = next_qs.argmin(axis=0)
            next_sf = next_sf[jnp.arange(2), min_idxs]
        elif self.config['q_agg'] == 'mean':
            next_sf = next_sf.mean(axis=0)
        else:
            raise NotImplementedError

        target_sf = (next_state_reprs - state_reprs) + self.config['discount'] * masks[..., None] * next_sf
        if self.config['backup_entropy']:
            # Add the entropy term to the target Q value.
            target_sf = (
                target_sf - self.config['discount'] * (masks * next_log_probs * self.network.select('alpha')())[..., None] * latents
            )

        sf = self.network.select('critic')(
            observations, latents, actions,
            goal_encoded=True, params=grad_params,
        )
        critic_loss = jnp.square(sf - target_sf[None]).mean()

        # for logging
        q = jnp.einsum('ijk,jk->ij', sf, latents)

        return critic_loss, {
            'critic_loss': critic_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),  # over ensembles and batch
        }

    def actor_loss(self, batch, grad_params, rng):
        """Compute the actor loss (reparameterized policy gradients)."""
        observations = batch['observations']
        latents = batch['latents']

        dist = self.network.select('actor')(
            observations, latents, goal_encoded=True,
            params=grad_params
        )
        actions, log_probs = dist.sample_and_log_prob(seed=rng)
        actions = jnp.clip(actions, -1, 1)

        # Actor loss.
        sfs = self.network.select('critic')(observations, latents, actions, goal_encoded=True)
        qs = jnp.einsum('ijk,jk->ij', sfs, latents)
        if self.config['q_agg'] == 'min':
            q = qs.min(axis=0)
        elif self.config['q_agg'] == 'mean':
            q = qs.mean(axis=0)
        else:
            raise NotImplementedError

        q_loss = -q.mean()
        if self.config['normalize_q_loss']:
            lam = jax.lax.stop_gradient(1 / jnp.abs(q).mean())
            q_loss = lam * q_loss

        entropy_loss = (log_probs * self.network.select('alpha')()).mean()
        actor_loss = entropy_loss + q_loss

        # Entropy loss.
        alpha = self.network.select('alpha')(params=grad_params)
        entropy = -jax.lax.stop_gradient(log_probs).mean()
        alpha_loss = (alpha * (entropy - self.config['target_entropy'])).mean()

        total_loss = actor_loss + alpha_loss

        if self.config['tanh_squash']:
            action_std = dist._distribution.stddev()
        else:
            action_std = dist.stddev().mean()

        return total_loss, {
            'total_loss': total_loss,
            'q_loss': q_loss,
            'entropy_loss': entropy_loss,
            'actor_loss': actor_loss,
            'alpha_loss': alpha_loss,
            'alpha': alpha,
            'entropy': -log_probs.mean(),
            'std': action_std.mean(),
            'q': q.mean(),
        }
    
    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Compute the total loss."""
        info = {}
        rng = rng if rng is not None else self.rng
        rng, critic_rng, actor_rng = jax.random.split(rng, 3)

        repr_loss, repr_info = self.repr_loss(batch, grad_params)
        for k, v in repr_info.items():
            info[f'repr/{k}'] = v

        critic_loss, critic_info = self.critic_loss(batch, grad_params, critic_rng)
        for k, v in critic_info.items():
            info[f'critic/{k}'] = v

        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        for k, v in actor_info.items():
            info[f'actor/{k}'] = v

        loss = repr_loss + critic_loss + actor_loss

        return loss, info

    def target_update(self, network, module_name):
        """Update the target network."""
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @jax.jit
    def update(self, batch):
        """Update the agent and return a new agent with information dictionary."""
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network, 'critic')

        return self.replace(network=new_network, rng=new_rng), info

    @partial(jax.jit, static_argnames=('batch_size', ))
    def sample_latents(self, batch_size, seed):
        latents = jax.random.normal(seed, shape=(batch_size, self.config['latent_dim']))
        latents = latents / jnp.linalg.norm(
            latents, axis=-1, keepdims=True) * jnp.sqrt(self.config['latent_dim'])

        return latents

    @jax.jit
    def sample_actions(
        self,
        observations,
        latents=None,
        seed=None,
        temperature=1.0,
    ):
        """Sample actions from the actor."""
        dist = self.network.select('actor')(
            observations, latents,
            goal_encoded=True,
            temperature=temperature,
        )
        actions = dist.sample(seed=seed)
        actions = jnp.clip(actions, -1, 1)
        return actions

    @classmethod
    def create(
        cls,
        seed,
        example_batch,
        config,
    ):
        """Create a new agent.

        Args:
            seed: Random seed.
            example_batch: Example batch.
            config: Configuration dictionary.
        """
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_observations = example_batch['observations']
        ex_actions = example_batch['actions']
        action_dim = ex_actions.shape[-1]
        ex_latents = jnp.zeros((ex_observations.shape[0], config['latent_dim']))

        if config['target_entropy'] is None:
            config['target_entropy'] = -config['target_entropy_multiplier'] * action_dim

        # Define encoders.
        encoders = dict()
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            encoders['repr'] = encoder_module()
            encoders['critic'] = GCEncoder(state_encoder=encoder_module())
            encoders['actor'] = GCEncoder(state_encoder=encoder_module())

        # state representation
        repr_def = Value(
            value_dim=config['latent_dim'],
            hidden_dims=config['repr_hidden_dims'],
            layer_norm=config['repr_layer_norm'],
            num_ensembles=1,
            encoder=encoders.get('repr'),
            activations=config['repr_activation'],
        )

        # critic
        critic_def = GCValue(
            value_dim=config['latent_dim'],
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['value_layer_norm'],
            num_ensembles=2,
            gc_encoder=encoders.get('critic'),
            activations=config['value_activation'],
        )

        # actor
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

        # constraint coefficient
        lam_def = LogParam()

        # entropy coefficient
        alpha_def = LogParam()

        network_info = dict(
            repr=(repr_def, (ex_observations, )),
            critic=(critic_def, (ex_observations, ex_latents, ex_actions, True)),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, ex_latents, ex_actions, True)),
            actor=(actor_def, (ex_observations, ex_latents, True)),
            lam=(lam_def, ()),
            alpha=(alpha_def, ()),
        )

        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config['lr'])
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx)
        
        params = network_params
        params['modules_target_critic'] = params['modules_critic']

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            # agent hyperparameters
            agent_name='metra',  # Agent name.
            lr=3e-4,  # Learning rate.
            batch_size=256,  # Batch size.
            repr_hidden_dims=(1024,),  # State representation network hidden dimensions.
            value_hidden_dims=(1024,),  # Successor feature network hidden dimensions.
            actor_hidden_dims=(1024,),  # Actor network hidden dimensions.
            repr_layer_norm=True,  # Whether to use layer normalization for the state representations.
            value_layer_norm=True,  # Whether to use layer normalization for the successor features.
            actor_layer_norm=True,  # Whether to use layer normalization for the actor.
            discount=0.99,  # Discount factor.
            tau=0.005,  # Target network update rate.
            tanh_squash=True,  # Whether to squash actions with tanh.
            state_dependent_std=True,  # Whether to use state-dependent standard deviations for actor.
            actor_fc_scale=0.01,  # Final layer initialization scale for actor.
            normalize_repr=False,  # Whether to normalize the state representation.
            latent_dim=2,  # Latent dimension.
            q_agg='mean',  # Aggregation function for the Q values.
            logsumexp_coef=1.0,  # Coefficient for the logsumexp term.
            target_entropy=ml_collections.config_dict.placeholder(float),  # Target entropy (None for automatic tuning).
            target_entropy_multiplier=0.5,  # Multiplier to dim(A) for target entropy.
            backup_entropy=False,  # Whether to back up entropy in the critic loss.
            normalize_q_loss=False,  # Whether to normalize the Q loss.
            encoder=ml_collections.config_dict.placeholder(str),  # visual encoder name (None, 'impala_small', etc.)
            repr_activation='relu',  # Activation for the state representation network.
            value_activation='relu',  # Activation for the successor feature network.
            actor_activation='tanh',  # Activation for the actor network.
        )
    )
    return config
