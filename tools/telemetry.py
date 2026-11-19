"""TensorBoard telemetry of an assignment-v1 training run: per-episode outcomes and one row of rollout and PPO statistics per update."""

from typing import Dict, Iterable


class PPOTelemetry:
    """Writes the training scalars through a Tracker.

    Tags written:
        episode/return, episode/route_hours, episode/unassigned at step = global episode index.
        rollout/return, rollout/route_hours, rollout/unassigned, rollout/decisions, rollout/seconds at step = update index; the first three are means over the update's episodes.
        ppo/policy_loss, ppo/value_loss, ppo/entropy, ppo/kl, ppo/clip_fraction, ppo/grad_norm, ppo/explained_variance, ppo/epochs, ppo/learning_rate, ppo/entropy_coefficient, ppo/seconds at step = update index.

    Attributes:
        tracker : Tracker the scalars go to.
    """

    EPISODE_KEYS = ("return", "route_hours", "unassigned")

    def __init__(self, tracker):
        """Keep the tracker."""
        self.tracker = tracker

    def episodes(self, episodes: Iterable) -> None:
        """Write the return, route hours and unassigned job count of every episode at its global episode index."""
        for episode in episodes:
            self.tracker.log_metrics("episode", {"return": episode.episode_return, "route_hours": episode.route_hours, "unassigned": episode.unassigned}, episode.index)

    def update(self, update_index: int, rollout: Dict[str, float], ppo: Dict[str, float]) -> None:
        """Write one update's rollout summary under rollout/ and its PPO statistics under ppo/."""
        self.tracker.log_metrics("rollout", rollout, update_index)
        self.tracker.log_metrics("ppo", ppo, update_index)
