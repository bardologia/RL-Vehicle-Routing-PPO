"""Proximal Policy Optimization objective and GAE hyperparameter configuration."""

from dataclasses import dataclass


@dataclass
class PPOConfig:
    """Clipped PPO objective and generalised advantage estimation.

    Attributes:
        gamma                   : Discount factor; 1.0 makes the return the plan's total cost, the objective of the finite-horizon task.
        gae_lambda              : GAE trade-off between one-step TD errors (0) and Monte Carlo returns (1).
        clip_ratio              : Half-width of the probability-ratio clip interval.
        value_loss_coef         : Weight of the critic's squared error in the total loss.
        gradient_clip_max_norm  : Global L2 norm the gradients are clipped to before every optimizer step.
        kl_divergence_threshold : Mean approximate KL to the rollout policy, in nats, above which an update stops after the current epoch.
    """

    gamma      : float = 1.0
    gae_lambda : float = 0.95

    clip_ratio              : float = 0.2
    value_loss_coef         : float = 0.5
    gradient_clip_max_norm  : float = 3.0
    kl_divergence_threshold : float = 0.015
