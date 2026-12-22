import pytest

from core.training      import RolloutCollector
from model.policy_model import Policy


def build_collector(cpu_config, workers):
    cpu_config.training.workers = workers
    return RolloutCollector(cpu_config, Policy(cpu_config.model).eval())


def outcome(episode):
    return (episode.index, episode.seed, episode.actions, episode.rewards, episode.route_hours, episode.unassigned)


def test_collect_returns_one_record_per_episode_in_request_order(cpu_config, seeded, fake_vroom):
    collector = build_collector(cpu_config, workers=3)
    episodes  = collector.collect([4, 1, 7, 2, 0])
    collector.close()

    assert [episode.index for episode in episodes] == [4, 1, 7, 2, 0]
    assert [episode.seed for episode in episodes] == [cpu_config.env.scenario_seed + index for index in (4, 1, 7, 2, 0)]


def test_every_job_gets_one_decision_and_the_return_matches_the_plan(cpu_config, seeded, fake_vroom, environment):
    collector = build_collector(cpu_config, workers=2)
    episodes  = collector.collect([0, 1, 2])
    collector.close()

    for episode in episodes:
        scenario = environment.sample_episode(episode.seed)
        fleet    = len(scenario.vehicles)

        assert len(episode.actions) == len(episode.graphs) == len(episode.rewards) == len(episode.log_probs) == len(episode.values) == len(scenario.jobs)
        assert all(0 <= action < fleet for action in episode.actions)
        assert episode.episode_return == pytest.approx(sum(episode.rewards))
        assert episode.episode_return == pytest.approx(-episode.route_hours * 3600 / cpu_config.reward.cost_scale_seconds - cpu_config.reward.unassigned_penalty * episode.unassigned)


def test_episodes_do_not_depend_on_the_worker_count_or_the_batch_they_ran_in(cpu_config, seeded, fake_vroom):
    single = build_collector(cpu_config, workers=1)
    alone  = [outcome(episode) for episode in single.collect([3, 5])]
    single.close()

    cpu_config.training.workers = 4
    parallel                    = RolloutCollector(cpu_config, single.policy)
    together                    = [outcome(episode) for episode in parallel.collect([5, 0, 3, 8])]
    parallel.close()

    assert together[0] == alone[1]
    assert together[2] == alone[0]


def test_the_policy_is_not_trained_by_collection(cpu_config, seeded, fake_vroom):
    collector = build_collector(cpu_config, workers=2)
    before    = {name: value.clone() for name, value in collector.policy.state_dict().items()}

    collector.collect([0, 1])
    collector.close()

    assert all((before[name] == value).all() for name, value in collector.policy.state_dict().items())
