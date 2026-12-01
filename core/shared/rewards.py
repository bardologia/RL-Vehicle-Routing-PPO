"""Reward of the assignment-v1 task: route cost growth in scaled hours plus a fixed penalty per job that did not fit."""

from configuration.reward import RewardConfig
from .state               import RoutingState


class RewardCalculator:
    """Turns route cost changes into rewards; the episode return equals minus the plan's route hours minus the penalty per unassigned job.

    Attributes:
        cost_scale_seconds : Route cost that counts as one reward unit, in seconds of travel.
        unassigned_penalty : Reward subtracted for every job that fits no route.
    """

    def __init__(self, reward_config: RewardConfig) -> None:
        """Keep the reward scale and the unassigned penalty."""
        self.cost_scale_seconds = float(reward_config.cost_scale_seconds)
        self.unassigned_penalty = float(reward_config.unassigned_penalty)

    def step(self, cost_increase: float, fitted: bool) -> float:
        """Return the reward of one assignment step.

        Args:
            cost_increase : Route cost after the step minus route cost before it, in seconds.
            fitted        : Whether the job joined the chosen vehicle's route.

        Returns:
            -cost_increase / cost_scale_seconds, minus the unassigned penalty when the job did not fit.
        """
        penalty = 0.0 if fitted else self.unassigned_penalty
        return -float(cost_increase) / self.cost_scale_seconds - penalty

    def plan_return(self, plan: RoutingState) -> float:
        """Return the episode return a plan earns: minus its route cost in scaled units, minus the penalty per unassigned job."""
        return -float(plan.cost) / self.cost_scale_seconds - self.unassigned_penalty * len(plan.unassigned_ids)
