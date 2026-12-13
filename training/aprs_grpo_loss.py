"""Token-level GRPO terms and the trajectory/group weighting used by EXP009."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Terms:
    policy: torch.Tensor
    kl: torch.Tensor
    ratio: torch.Tensor

    def loss(self, beta):
        return self.policy + beta * self.kl


def grpo_terms(current, old, reference, advantage, clip):
    """Use detached old/reference log probabilities and sampled-token KL (k3)."""
    ratio = (current - old.detach()).exp()
    clipped = ratio.clamp(1 - clip, 1 + clip)
    policy = -torch.minimum(ratio * advantage, clipped * advantage)
    delta = reference.detach() - current
    kl = delta.expm1() - delta
    return Terms(policy, kl, ratio)


def decision_loss(terms, beta, trajectory_tokens, group_size):
    return terms.loss(beta).sum() / (trajectory_tokens * group_size)
