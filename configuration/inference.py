"""Single-episode inference configuration."""

from dataclasses import dataclass


@dataclass
class InferenceConfig:
    """One recorded episode of a run's policy on a sampled scenario.

    Attributes:
        seed   : Seed of the scenario and of the model's samples when it does not play greedily.
        greedy : Whether the model takes its most probable vehicle instead of sampling one.
    """

    seed   : int  = 2_000_000
    greedy : bool = True
