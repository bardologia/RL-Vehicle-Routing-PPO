"""Per-step reward scaling and penalty configuration."""

from dataclasses import dataclass


@dataclass
class RewardConfig:
    """Per-step reward of the assignment-v1 task.

    Attributes:
        cost_scale_seconds : Route cost that counts as one reward unit, in seconds of travel.
        unassigned_penalty : Reward subtracted when the current job fits no route of the chosen vehicle.
    """

    cost_scale_seconds : float = 3600.0
    unassigned_penalty : float = 2.0
