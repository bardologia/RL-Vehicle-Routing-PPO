"""Schedules of the PPO training loop, each a pure function of the update index, and the KL early stop of an update."""

import math
from dataclasses import dataclass

from torch.optim import Optimizer


@dataclass(frozen=True)
class LRSchedulerSpec:
    """Fixed shape constants of the warmup-and-cosine learning-rate schedule.

    Attributes:
        warmup_start_fraction : Initial warmup multiplier applied to each group's peak rate at update 0.
        warmup_span_fraction  : Linear gain across warmup so the multiplier reaches 1.0 at `warmup_steps`.
        cosine_scale          : Half-amplitude factor of the cosine decay envelope.
    """

    warmup_start_fraction : float = 0.1
    warmup_span_fraction  : float = 0.9
    cosine_scale          : float = 0.5


class LRScheduler:
    """Sets every optimizer group's learning rate for an update: linear warmup from 10% of the group's peak, then cosine decay to `lr_min` at the last update.

    Attributes:
        optimizer    : Optimizer whose groups are scheduled.
        warmup_steps : Number of warmup updates.
        total_steps  : Number of updates of the run.
        lr_min       : Learning rate at the last update.
        spec         : LRSchedulerSpec defining warmup and cosine envelope constants.
        peaks        : Peak learning rate of every group, captured at construction.
    """

    def __init__(self, optimizer: Optimizer, warmup_steps: int, total_steps: int, lr_min: float, spec: LRSchedulerSpec = LRSchedulerSpec()) -> None:
        """Capture each group's configured rate as its peak."""
        self.optimizer    = optimizer
        self.warmup_steps = max(int(warmup_steps), 1)
        self.total_steps  = max(int(total_steps), 1)
        self.lr_min       = float(lr_min)
        self.spec         = spec
        self.peaks        = [float(group["lr"]) for group in optimizer.param_groups]

    def rate(self, peak: float, step: int) -> float:
        """Return the learning rate of a group with peak `peak` at update `step` (0-based)."""
        if step < self.warmup_steps:
            return peak * (self.spec.warmup_start_fraction + self.spec.warmup_span_fraction * step / self.warmup_steps)

        decay    = max(self.total_steps - 1 - self.warmup_steps, 1)
        progress = min(1.0, (step - self.warmup_steps) / decay)
        return self.lr_min + self.spec.cosine_scale * (peak - self.lr_min) * (1.0 + math.cos(math.pi * progress))

    def apply(self, step: int) -> float:
        """Set every group's learning rate for update `step` and return the first group's."""
        for group, peak in zip(self.optimizer.param_groups, self.peaks):
            group["lr"] = self.rate(peak, step)
        return float(self.optimizer.param_groups[0]["lr"])


class EntropyScheduler:
    """Anneals the entropy coefficient linearly from `start_coef` to `end_coef` over `anneal_steps` updates, then holds it.

    Attributes:
        start_coef   : Coefficient at update 0.
        end_coef     : Coefficient once the anneal is over.
        anneal_steps : Number of updates the anneal lasts.
    """

    def __init__(self, start_coef: float, end_coef: float, anneal_steps: int) -> None:
        """Keep the anneal endpoints and length."""
        self.start_coef   = float(start_coef)
        self.end_coef     = float(end_coef)
        self.anneal_steps = max(int(anneal_steps), 1)

    def coef(self, step: int) -> float:
        """Return the entropy coefficient at update `step` (0-based)."""
        progress = min(1.0, step / self.anneal_steps)
        return self.start_coef + (self.end_coef - self.start_coef) * progress


class EpochEarlyStopping:
    """Ends a PPO update once an epoch's mean KL to the rollout policy exceeds the threshold.

    Attributes:
        threshold : KL in nats above which the update stops.
    """

    def __init__(self, threshold: float) -> None:
        """Keep the KL threshold."""
        self.threshold = float(threshold)

    def should_stop(self, kl_divergence: float) -> bool:
        """Return whether the KL is strictly above the threshold."""
        return kl_divergence > self.threshold
