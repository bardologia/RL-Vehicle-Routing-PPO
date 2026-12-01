"""Held-out evaluation configuration."""

from dataclasses import dataclass


@dataclass
class EvaluationConfig:
    """Held-out evaluation of a run against the four reference agents.

    Attributes:
        episodes : Number of held-out scenarios; scenario i is sampled with seed `seed + i` and every agent plays it.
        seed     : First seed of the evaluation band; the band must not overlap the run's training seeds.
        greedy   : Whether the model agent takes its most probable vehicle instead of sampling one.
        workers  : Scenarios evaluated concurrently, each on its own environment and VROOM client.
    """

    episodes : int  = 200
    seed     : int  = 1_000_000
    greedy   : bool = True
    workers  : int  = 8
