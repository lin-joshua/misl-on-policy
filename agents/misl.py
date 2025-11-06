import copy
from typing import Any

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import ml_collections
import optax
from utils.encoders import encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import MLP, Actor, Value, LogParam, ensemblize


class MISLAgent(flax.struct.PyTreeNode):
    """skill sf agent (skill-based RL w/ successor features)
    where z is a skill vector sampled from unit hypersphere
    uses SAC for actor and twin Q networks for critic
    """

    rng: Any
    network: Any
    config: Any = nonpytree_field()


    def sf_loss(self, batch, grad_params):
        """successor feature loss w/ twin Q networks"""
        batch_size = batch['observations'].shape[0]
        skills = batch['skills']
        obs = batch['observations']
        next_obs = batch['next_observations']
        next_skills = batch['next_skills']
        actions = batch['actions']
        dones = batch.get('terminals', jnp.zeros(batch_size))

        # get traj embeddings for s and s'
        # traj_encoder always exists (either visual encoder or MLP projection)
        obs_cat = jnp.concatenate([obs, next_obs], axis=0)  # along B dimension
        phi_cat = self.network.select('traj_encoder')(obs_cat)
        phi, next_phi = jnp.split(phi_cat, 2, axis=0)  # split back into phis

        # phi: (B, d), next_phi: (B, d), skills: (B, skill_dim)

        ###### SAC w/ twin-Q to learn sfs ######

        # get s' actions from policy for SAC
        next_obs_skills = jnp.concatenate([next_obs, next_skills], axis=-1)
        next_action_dist = self.network.select('actor')(next_obs_skills)
        next_actions = jnp.clip(next_action_dist.sample(seed=self.rng), -1, 1)

        # get current sf
        sf_input = jnp.concatenate([obs, actions], axis=-1)
        sfs = self.network.select('sf')(sf_input, params=grad_params)  # (2, B, skill_dim)

        # get target sfs
        next_sf_input = jnp.concatenate([next_obs, next_actions], axis=-1)
        next_sfs = self.network.select('target_sf')(next_sf_input)  # (2, B, skill_dim)

        #sf --> q vals, linear in skills
        qfs = jnp.sum(sfs * skills[None, :, :], axis=-1)  # (2, B)
        next_qfs = jnp.sum(next_sfs * skills[None, :, :], axis=-1)  # (2, B)

        # "twin Q" w/ ensembles
        next_qfs_min_idxs = jnp.argmin(next_qfs, axis=0)  # get which network is min
        next_sfs_for_target = next_sfs[next_qfs_min_idxs, jnp.arange(batch_size)]  # (B, skill_dim)

        # get target for TD error
        one_step = next_phi - phi
        masks = 1.0 - dones  # (B,)
        sf_targets = one_step + self.config['discount'] * masks[:, None] * next_sfs_for_target  # (B, skill_dim)

        # mean over ensembled critic losses
        critic_loss = jnp.square(sfs - jax.lax.stop_gradient(sf_targets[None, ...])).mean()  # (2, B, skill_dim) from broadcastings

        return critic_loss, {
            'critic_loss': critic_loss,
            'q_mean': qfs.mean(),
            'q_max': qfs.max(),
            'q_min': qfs.min(),  # over ensembles and batch
        }

    def actor_loss(self, batch, grad_params, rng):
        """SAC actor loss w/ twin Q networks"""
        obs = batch['observations']
        skills = batch['skills']

        # get traj embeddings (representations)
        # traj_encoder always exists (either visual encoder or MLP projection)
        # phi = self.network.select('traj_encoder')(obs, params=grad_params)

        # get actions from policy, actor takes concat(phi, skills) as input
        obs_skills = jnp.concatenate([obs, skills], axis=-1)
        dist = self.network.select('actor')(obs_skills, params=grad_params)
        actions, log_probs = dist.sample_and_log_prob(seed=rng)
        actions = jnp.clip(actions, -1, 1)

        # compute sf using phi and actions
        sf_input = jnp.concatenate([obs, actions], axis=-1)
        sfs = self.network.select('sf')(sf_input, params=grad_params)  # (2, B, skill_dim)

        # get q values
        qfs = jnp.sum(sfs * skills[None, :, :], axis=-1)  # (2, B)
        qfs = jnp.min(qfs, axis=0)  # twin Q, take min over ensembles

        # get alpha (temperature parameter)
        alpha = self.network.select('alpha')(params=grad_params)

        # actor loss w/ max ent: maximize Q - alpha * log_prob
        actor_loss = (alpha * log_probs - qfs).mean()

        # alpha loss: adjust temperature to match target entropy
        entropy = -log_probs.mean()
        alpha_loss = (alpha * jax.lax.stop_gradient(entropy - self.config['target_entropy'])).mean()

        total_loss = actor_loss + alpha_loss
        if self.config['tanh_squash']:
            action_std = dist._distribution.stddev()
        else:
            action_std = dist.stddev()

        return total_loss, {
            'total_loss': total_loss,
            'actor_loss': actor_loss,
            'alpha_loss': alpha_loss,
            'alpha': alpha,
            'entropy': entropy,
            'std': action_std.mean(),
            'q': qfs.mean(),
        }

    def encoder_loss(self, batch, grad_params):
        """compute encoder loss"""
        obs = batch['observations']
        skills = batch['skills']
        next_obs = batch['next_observations']
        phi = self.network.select('traj_encoder')(obs, params=grad_params)
        next_phi = self.network.select('traj_encoder')(next_obs, params=grad_params)
        inner_prod_arg = next_phi - phi  # (B, d)

        # TODO: add temp parameter
        logits = inner_prod_arg @ skills.T               # (B,B)
        pos    = jnp.diag(logits)                 # (B,)
        log_sum_exp  = jax.nn.logsumexp(logits, axis=-1) # (B,)

        encoder_loss = -(pos - self.config['infonce_lam'] * log_sum_exp).mean()

        return encoder_loss, {
            'encoder_loss': encoder_loss,
            'log_sum_exp': log_sum_exp.mean(),
        }

    
    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Compute the total loss."""
        info = {}
        rng = rng if rng is not None else self.rng

        critic_loss, critic_info = self.sf_loss(batch, grad_params)
        for k, v in critic_info.items():
            info[f'critic/{k}'] = v

        rng, actor_rng = jax.random.split(rng)
        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        for k, v in actor_info.items():
            info[f'actor/{k}'] = v

        encoder_loss, encoder_info = self.encoder_loss(batch, grad_params)
        for k, v in encoder_info.items():
            info[f'encoder/{k}'] = v
        loss = critic_loss + actor_loss + encoder_loss

        return loss, info

    def target_update(self, network, module_name):
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config["tau"] + tp * (1 - self.config["tau"]),
            self.network.params[f"modules_{module_name}"],
            self.network.params[f"modules_target_{module_name}"],
        )
        network.params[f"modules_target_{module_name}"] = new_target_params

    @jax.jit
    def update(self, batch):
        """update agent and return new agent with info dict"""
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network, 'sf')

        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def sample_actions(
        self,
        observations,
        skills=None,
        seed=None,
        temperature=1.0,
    ):
        """sample actions from the actor"""
        # if skills not provided, use zero skills
        if skills is None:
            if len(observations.shape) == 1:
                # single observation 
                skills = jnp.zeros(self.config['skill_dim'])
            else:
                # batched observations
                skills = jnp.zeros((observations.shape[0], self.config['skill_dim']))

        obs_skills = jnp.concatenate([observations, skills], axis=-1)
        dist = self.network.select('actor')(obs_skills, temperature=temperature)
        actions = dist.sample(seed=seed)
        actions = jnp.clip(actions, -1, 1)
        return actions

    @classmethod
    def create(
        cls,
        seed,
        ex_observations,
        ex_actions,
        config,
    ):
        """Create a new agent.

        Args:
            seed: Random seed.
            ex_observations: Example batch of observations.
            ex_actions: Example batch of actions.
            config: Configuration dictionary.
        """
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        action_dim = ex_actions.shape[-1]
        skill_dim = config['skill_dim']
        ex_skills = jnp.zeros((ex_observations.shape[0], skill_dim))

        # set target_entropy to -action_dim 
        # TODO: does this make sense??
        config = dict(config)
        if config['target_entropy'] is None:
            config['target_entropy'] = -action_dim
        config = ml_collections.FrozenConfigDict(config)

        # three networks:
        # 1. traj_encoder
        # 2. sf networks
        # 3. actor

        # network 1: phi encoder (shared by sf and actor)
        # TODO: check visual encoder?
        encoders = dict()
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            encoders['traj_encoder'] = encoder_module()
        else:
            encoders['traj_encoder'] = MLP(hidden_dims=(*config.encoder_hidden_dims, skill_dim), 
                                           activate_final=False, 
                                           layer_norm=config['layer_norm'])

        # network 1: traj encoder
        traj_encoder_def = encoders['traj_encoder']

        # network 2: sf networks (twin q for successor features)
        nn_class = MLP
        nn_class = ensemblize(nn_class, num_qs=2)

        sf_net_def = nn_class(
            (*config['value_hidden_dims'], skill_dim),
            activate_final=False,
            layer_norm=config['layer_norm'],
        )

        # network 3: no encoder
        actor_def = Actor(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            layer_norm=config['layer_norm'],
            state_dependent_std=False,
            const_std=config['const_std'],
            tanh_squash=config['tanh_squash'],
            encoder=None, # no encoder 
        )

        # learnable temperature parameter
        alpha_def = LogParam(init_value=config['alpha_init'])

        # dummy inputs with correct shape for network init
        ex_obs = ex_observations
        ex_sf_input = jnp.concatenate([ex_obs, ex_actions], axis=-1)
        ex_actor_input = jnp.concatenate([ex_obs, ex_skills], axis=-1)

        network_info = dict(
            traj_encoder=(traj_encoder_def, (ex_obs,)),
            sf=(sf_net_def, (ex_sf_input,)),
            target_sf=(copy.deepcopy(sf_net_def), (ex_sf_input,)),
            actor=(actor_def, (ex_actor_input,)),
            alpha=(alpha_def, ()),
        )

        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config['lr'])
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx)
        
        params = network_params
        params['modules_target_sf'] = params['modules_sf']

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            # agent hyperparameters
            agent_name='MISL',  # agent name
            lr=3e-4,  # learning rate
            batch_size=1024,  # batch size
            actor_hidden_dims=(512, 512, 512),  # actor network hidden dimensions
            value_hidden_dims=(512, 512, 512),  # value network hidden dimensions
            encoder_hidden_dims=(512, 512, 512),  # encoder network hidden dimensions
            layer_norm=True,  # whether to use layer normalization
            discount=0.99,  # discount factor
            tau=0.005,  # target network update rate
            alpha_init=1.0,  # initial temperature value
            target_entropy=None,  # target entropy (set to -action_dim if None)
            const_std=True,  # whether to use constant standard deviation for the actor
            tanh_squash=True,  # whether to use tanh squashing for actions
            encoder=ml_collections.config_dict.placeholder(str),  # visual encoder name (None, 'impala_small', etc.)
            skill_dim=2,  # skill dimension
            # dataset hyperparameters
            dataset_class='Dataset',  # dataset class name
            p_aug=0.0,  # probability of applying image augmentation
            frame_stack=ml_collections.config_dict.placeholder(int),  # number of frames to stack
            infonce_lam=1.0,  # weight for infonce loss
        )
    )
    return config
