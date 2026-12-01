"""TensorBoard telemetry of an assignment-v1 training run: per-episode outcomes and one row of rollout and PPO statistics per update."""

from collections.abc import Iterable, Mapping
from dataclasses     import dataclass

from tools.tracker import Tracker


@dataclass(frozen=True)
class TelemetryTags:
    """TensorBoard tag prefixes and per-episode metric keys written by `PPOTelemetry`.

    Attributes:
        episode_prefix : Prefix for per-episode scalar metrics.
        rollout_prefix : Prefix for per-update rollout summary metrics.
        ppo_prefix     : Prefix for per-update PPO optimization metrics.
        return_key     : Key name for episode total return.
        hours_key      : Key name for episode total route hours.
        unassigned_key : Key name for episode unassigned job count.
    """

    episode_prefix : str = "episode"
    rollout_prefix : str = "rollout"
    ppo_prefix     : str = "ppo"
    return_key     : str = "return"
    hours_key      : str = "route_hours"
    unassigned_key : str = "unassigned"


telemetry_tags = TelemetryTags()


class PPOTelemetry:
    """Writes the training scalars through a Tracker.

    Tags written:
        episode/return, episode/route_hours, episode/unassigned at step = global episode index.
        rollout/return, rollout/route_hours, rollout/unassigned, rollout/decisions, rollout/seconds at step = update index; the first three are means over the update's episodes.
        ppo/policy_loss, ppo/value_loss, ppo/entropy, ppo/kl, ppo/clip_fraction, ppo/grad_norm, ppo/explained_variance, ppo/epochs, ppo/learning_rate, ppo/entropy_coefficient, ppo/seconds at step = update index.

    Attributes:
        tracker : Tracker the scalars go to.
    """

    def __init__(self, tracker: Tracker) -> None:
        """Stores the tracker receiving telemetry scalars."""
        self.tracker = tracker

    def episodes(self, episodes: Iterable[object]) -> None:
        """Writes the return, route hours and unassigned job count of every episode at its global episode index."""
        for episode in episodes:
            metrics = {
                telemetry_tags.return_key     : episode.episode_return,
                telemetry_tags.hours_key      : episode.route_hours,
                telemetry_tags.unassigned_key : episode.unassigned,
            }
            self.tracker.log_metrics(telemetry_tags.episode_prefix, metrics, episode.index)

    def update(self, update_index: int, rollout: Mapping[str, float], ppo: Mapping[str, float]) -> None:
        """Writes one update's rollout summary under rollout/ and its PPO statistics under ppo/."""
        self.tracker.log_metrics(telemetry_tags.rollout_prefix, rollout, update_index)
        self.tracker.log_metrics(telemetry_tags.ppo_prefix, ppo, update_index)
