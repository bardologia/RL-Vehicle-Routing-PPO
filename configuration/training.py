"""PPO training loop and rollout worker configuration."""

from dataclasses import dataclass


@dataclass
class TrainingConfig:
    """PPO training loop: how many updates run, how many episodes feed each, and how the rollouts are collected.

    Attributes:
        device              : Torch device the policy runs on, for rollouts and updates alike.
        num_updates         : Number of PPO updates of a run.
        episodes_per_update : Episodes collected with the current policy before every update.
        minibatch_size      : Decisions per optimizer step.
        num_epochs          : Passes over the collected decisions per update, unless the KL early stop ends the update sooner.
        workers             : Episodes played in lockstep, each on its own environment: one batched forward pass picks for all of them and their VROOM commits run concurrently.
    """

    device              : str = "cuda"
    num_updates         : int = 80
    episodes_per_update : int = 64
    minibatch_size      : int = 64
    num_epochs          : int = 10
    workers             : int = 12
