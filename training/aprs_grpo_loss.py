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


def behavior_statistics(decisions):
    """Summarize log ratios under the same token weights as the group loss."""
    log_ratio = torch.cat([values.detach().double() for values, _ in decisions])
    weights = torch.cat([torch.full_like(values, weight, dtype=torch.float64) for values, weight in decisions])
    weights /= weights.sum()
    # Weighted quantiles of r and Kish ESS relative to the original token weights.
    order = log_ratio.argsort()
    cumulative = weights[order].cumsum(0)
    quantiles = torch.searchsorted(cumulative, torch.tensor([0.05, 0.5, 0.95], dtype=cumulative.dtype,
                                                            device=cumulative.device))
    ratios = log_ratio[order[quantiles]].exp().tolist()
    scaled_ratio = (log_ratio - log_ratio.max()).exp()
    ess = (weights @ scaled_ratio).square() / (weights @ scaled_ratio.square())
    return {"ratio_p05": ratios[0], "ratio_p50": ratios[1], "ratio_p95": ratios[2],
            "behavior_to_current_kl": (weights @ (log_ratio.expm1() - log_ratio)).item(),
            "effective_sample_fraction": min(1.0, ess.item())}
