from dataclasses import dataclass, field
import importlib
from typing import Any

from agents import agents as agent_classes


@dataclass(frozen=True)
class AgentSpec:
    agent_id: str
    label: str
    module: str
    default_overrides: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EnvSpec:
    env_id: str
    label: str
    max_episode_steps: int
    buffer_size: int
    primary_metric: str
    primary_label: str
    frame_stack: int | None = None
    encoder: str | None = None
    secondary_metrics: tuple[str, ...] = ()
    secondary_labels: tuple[str, ...] = ()
    latent_dims: dict[str, int] = field(default_factory=dict)
    agent_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    trajectories_per_collection_round: int = 8
    gradient_updates_per_round: int = 50
    parallel_workers: int = 8
    vectorization_mode: str = 'async'


AGENT_SPECS = {
    'csf': AgentSpec('csf', 'CSF', 'agents.csf'),
    'csf_ppo': AgentSpec('csf_ppo', 'CSF-PPO', 'agents.csf_ppo'),
    'metra': AgentSpec('metra', 'METRA', 'agents.metra'),
    'fql': AgentSpec('fql', 'FQL', 'agents.fql'),
    'ifql': AgentSpec('ifql', 'IFQL', 'agents.ifql'),
    'iql': AgentSpec('iql', 'IQL', 'agents.iql'),
    'ppo': AgentSpec('ppo', 'PPO', 'agents.ppo'),
    'rebrac': AgentSpec('rebrac', 'ReBRAC', 'agents.rebrac'),
    'sac': AgentSpec('sac', 'SAC', 'agents.sac'),
}

ENV_SPECS = {
    'ant': EnvSpec(
        env_id='ant',
        label='Ant',
        max_episode_steps=200,
        buffer_size=1_000_000,
        primary_metric='evaluation/pretraining.num_unique_states',
        primary_label='Unique states',
        latent_dims={'csf': 2, 'csf_ppo': 2, 'metra': 2},
    ),
    'half_cheetah': EnvSpec(
        env_id='half_cheetah',
        label='HalfCheetah',
        max_episode_steps=200,
        buffer_size=1_000_000,
        primary_metric='evaluation/pretraining.num_unique_states',
        primary_label='Unique states',
        latent_dims={'csf': 2, 'csf_ppo': 2, 'metra': 16},
        agent_overrides={'metra': {'discrete_latents': True}},
    ),
    'quadruped': EnvSpec(
        env_id='quadruped',
        label='Quadruped',
        max_episode_steps=200,
        buffer_size=300_000,
        primary_metric='evaluation/pretraining.num_unique_states',
        primary_label='Unique states',
        frame_stack=3,
        encoder='impala_small',
        latent_dims={'csf': 4, 'metra': 4},
        gradient_updates_per_round=200,
    ),
    'humanoid': EnvSpec(
        env_id='humanoid',
        label='Humanoid',
        max_episode_steps=200,
        buffer_size=300_000,
        primary_metric='evaluation/pretraining.num_unique_states',
        primary_label='Unique states',
        frame_stack=3,
        encoder='impala_small',
        latent_dims={'csf': 8, 'metra': 2},
        gradient_updates_per_round=200,
    ),
    'kitchen': EnvSpec(
        env_id='kitchen',
        label='Kitchen',
        max_episode_steps=50,
        buffer_size=100_000,
        primary_metric='evaluation/pretraining.kitchen.total_completed_tasks',
        primary_label='Completed tasks',
        frame_stack=3,
        encoder='impala_small',
        latent_dims={'csf': 4, 'metra': 24},
        agent_overrides={'metra': {'discrete_latents': True}},
        gradient_updates_per_round=100,
    ),
    'robobin': EnvSpec(
        env_id='robobin',
        label='RoboBin',
        max_episode_steps=200,
        buffer_size=300_000,
        primary_metric='evaluation/pretraining.num_unique_states',
        primary_label='Unique states',
        frame_stack=3,
        encoder='impala_small',
        secondary_metrics=('evaluation/pretraining.success_rate',),
        secondary_labels=('Success rate',),
        latent_dims={'csf': 9, 'metra': 9},
        trajectories_per_collection_round=10,
        gradient_updates_per_round=100,
        parallel_workers=10,
    ),
}

DEFAULT_AGENTS = ('csf', 'metra')
DEFAULT_SUITE = ('ant', 'half_cheetah', 'quadruped', 'humanoid', 'kitchen', 'robobin')

ENV_SUITES = {
    'default': DEFAULT_SUITE,
    'full': DEFAULT_SUITE,
    'locomotion': ('ant', 'half_cheetah', 'quadruped', 'humanoid'),
    'manipulation': ('kitchen', 'robobin'),
}


def _dedupe(items):
    deduped = []
    for item in items:
        if item not in deduped:
            deduped.append(item)
    return deduped


def parse_csv_list(raw_value):
    if raw_value is None or raw_value == '':
        return []
    return [item.strip() for item in raw_value.split(',') if item.strip()]


def parse_seed_list(raw_value):
    return [int(item) for item in parse_csv_list(raw_value)]


def resolve_agents(agent_arg: str | None):
    agent_ids = parse_csv_list(agent_arg) or list(DEFAULT_AGENTS)
    for agent_id in agent_ids:
        if agent_id not in AGENT_SPECS:
            supported = ', '.join(sorted(AGENT_SPECS))
            raise ValueError(f'Unsupported benchmark agent `{agent_id}`. Supported: {supported}.')
    return _dedupe(agent_ids)


def resolve_envs(suite: str | None, env_arg: str | None):
    if env_arg:
        env_ids = parse_csv_list(env_arg)
    else:
        suite_name = suite or 'default'
        if suite_name not in ENV_SUITES:
            supported = ', '.join(sorted(ENV_SUITES))
            raise ValueError(f'Unsupported benchmark suite `{suite_name}`. Supported: {supported}.')
        env_ids = list(ENV_SUITES[suite_name])

    for env_id in env_ids:
        if env_id not in ENV_SPECS:
            supported = ', '.join(sorted(ENV_SPECS))
            raise ValueError(f'Unsupported benchmark environment `{env_id}`. Supported: {supported}.')
    return _dedupe(env_ids)


def apply_overrides(config, overrides: dict[str, Any]):
    for key, value in overrides.items():
        config[key] = value
    return config


def build_agent_config(agent_id: str, env_id: str, overrides: dict[str, Any] | None = None):
    agent_spec = AGENT_SPECS[agent_id]
    env_spec = ENV_SPECS[env_id]
    module = importlib.import_module(agent_spec.module)
    config = module.get_config()

    apply_overrides(config, agent_spec.default_overrides)
    apply_overrides(config, env_spec.agent_overrides.get(agent_id, {}))

    agent_class = agent_classes[agent_id]
    if getattr(agent_class, 'is_on_policy', False) and env_spec.encoder is not None:
        raise ValueError(
            f'Agent `{agent_id}` currently supports only vector-observation environments, '
            f'but `{env_id}` uses encoder `{env_spec.encoder}`.'
        )
    if agent_class.uses_latents and 'latent_dim' in config and agent_id in env_spec.latent_dims:
        config['latent_dim'] = env_spec.latent_dims[agent_id]
    if getattr(agent_class, 'is_on_policy', False) and 'num_envs' in config:
        config['num_envs'] = env_spec.parallel_workers
    if 'encoder' in config:
        config['encoder'] = env_spec.encoder
    if overrides:
        apply_overrides(config, overrides)
    return config


def get_collection_round_steps(env_id: str) -> int:
    env_spec = ENV_SPECS[env_id]
    return env_spec.max_episode_steps * env_spec.trajectories_per_collection_round


def get_updates_per_env_step(env_id: str) -> float:
    env_spec = ENV_SPECS[env_id]
    return env_spec.gradient_updates_per_round / get_collection_round_steps(env_id)
