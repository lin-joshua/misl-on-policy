"""Utilities for sampling and handling skills during online data collection.

Skills are latent vectors sampled from the unit hypersphere that condition the policy.
Each episode uses a single fixed skill for all timesteps.
"""

import numpy as np


def sample_skill_for_episode(current_skill, skill_dim: int, coupon_collected: bool, flip_prob: float = 0.1):
    """Sample skill vector w/ bernoulli r.v. masking.

    Masks the skill to zero vector until first time bernoulli r.v. flips to 1.
    """
    if coupon_collected:
        # keep same skill once collected 
        return current_skill, coupon_collected
    else:
        # flip coin
        if np.random.rand() < flip_prob:
            # collect coupon --> sample skill from unit sphere
            coupon_collected = True
            skill = np.random.randn(skill_dim)
            skill = skill / np.linalg.norm(skill)
            skill = skill.astype(np.float32)
        else:
            skill = np.zeros(skill_dim, dtype=np.float32)

    return skill, coupon_collected
