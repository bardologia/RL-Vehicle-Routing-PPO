from types import SimpleNamespace

from tools.telemetry import PPOTelemetry
from tests.conftest  import RecordingTracker


def test_episodes_are_written_at_their_global_index():
    tracker  = RecordingTracker()
    episodes = [SimpleNamespace(index=40, episode_return=-4.5, route_hours=4.5, unassigned=0), SimpleNamespace(index=41, episode_return=-7.0, route_hours=5.0, unassigned=1)]

    PPOTelemetry(tracker).episodes(episodes)

    assert tracker.metrics == [
        ("episode", {"return": -4.5, "route_hours": 4.5, "unassigned": 0}, 40),
        ("episode", {"return": -7.0, "route_hours": 5.0, "unassigned": 1}, 41),
    ]


def test_update_writes_rollout_and_ppo_rows_at_the_update_index():
    tracker = RecordingTracker()
    rollout = {"return": -5.0, "route_hours": 4.8, "unassigned": 0.1, "decisions": 830, "seconds": 11.0}
    ppo     = {"entropy": 0.9, "kl": 0.004, "value_loss": 0.3, "explained_variance": 0.7}

    PPOTelemetry(tracker).update(7, rollout, ppo)

    assert tracker.metrics == [("rollout", rollout, 7), ("ppo", ppo, 7)]
