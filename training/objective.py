"""Terminal GRPO over actual chosen response tokens. No observation or padding loss."""

from collections import defaultdict
import numpy as np
import torch
from omegaconf import OmegaConf
from verl.trainer.ppo.core_algos import (
    compute_grpo_outcome_advantage,
    compute_policy_loss_vanilla,
)

CLIP = 0.2
EPS = 1e-6
PPO = OmegaConf.create(
    dict(clip_ratio=CLIP, clip_ratio_low=CLIP, clip_ratio_high=CLIP, clip_ratio_c=3.0)
)


def advantages(groups, lengths, outcomes):
    if (
        not groups
        or not len(groups) == len(lengths) == len(outcomes)
        or min(lengths) <= 0
    ):
        raise ValueError("Each sample must have a group, actual decisions, and reward")
    mask = (
        torch.arange(max(lengths))[None, :] < torch.tensor(lengths)[:, None]
    ).float()
    scores = torch.zeros_like(mask)
    by_id = defaultdict(list)
    for i, g in enumerate(groups):
        by_id[g].append(i)
        scores[i, lengths[i] - 1] = outcomes[i]
    # Upstream estimator broadcasts normalized trajectory scores over response tokens.
    broadcast, _ = compute_grpo_outcome_advantage(
        scores, mask, np.asarray(groups), epsilon=EPS
    )
    for ids in by_id.values():
        # Explicitly suppress singleton groups (upstream convention differs).
        if len(ids) == 1 or len({scores[i].sum().item() for i in ids}) == 1:
            broadcast[ids] = 0
    adv = [broadcast[i, :n].tolist() for i, n in enumerate(lengths)]

    return adv


def pg_loss(current, old, advantages, mask):
    loss, clipfrac, kl, _ = compute_policy_loss_vanilla(
        old, current, advantages, mask, config=PPO
    )
    return loss, clipfrac.detach(), kl.detach()
