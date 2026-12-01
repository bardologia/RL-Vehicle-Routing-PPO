"""Learning rate and entropy bonus schedule configurations."""

from dataclasses import dataclass


@dataclass
class LearningRate:
    """Per-module learning rates and their schedule over the PPO updates: linear warmup from 10% of each rate, then cosine decay to `lr_min` at the last update.

    Attributes:
        lr_vehicle_actor   : Peak learning rate of the vehicle actor.
        lr_critic          : Peak learning rate of the critic.
        lr_embedding       : Peak learning rate of the shared graph encoder.
        lr_min             : Learning rate every module reaches at the last update.
        lr_warmup_fraction : Fraction of the updates spent warming up.
    """

    lr_vehicle_actor : float = 1e-3
    lr_critic        : float = 1.5e-3
    lr_embedding     : float = 6e-4

    lr_min             : float = 1e-5
    lr_warmup_fraction : float = 0.05


@dataclass
class Entropy:
    """Weight of the normalised policy entropy bonus, annealed linearly over the PPO updates.

    Attributes:
        entropy_start           : Coefficient at the first update.
        entropy_end             : Coefficient once the anneal is over.
        entropy_anneal_fraction : Fraction of the updates the anneal lasts.
    """

    entropy_start           : float = 0.02
    entropy_end             : float = 0.001
    entropy_anneal_fraction : float = 0.6
