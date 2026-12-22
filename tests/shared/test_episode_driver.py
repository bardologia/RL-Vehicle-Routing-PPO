import pytest

from core.shared    import EpisodeDriver
from tests.conftest import make_scenario


def test_episode_yields_one_step_per_job_in_order(environment):
    steps = []
    infos = []

    for step in EpisodeDriver(environment).episode(3):
        assert step.graph["job"].current.nonzero().flatten().tolist() == [step.index]
        steps.append((step.index, step.job.id))
        infos.append(step.commit(0)[1])

    jobs = len(environment.scenario.jobs)
    assert steps == [(index, index) for index in range(jobs)]
    assert [info["job_id"] for info in infos] == list(range(jobs))
    assert environment.done


def test_summed_step_rewards_match_the_final_plan(environment):
    rewards = [step.commit(step.index % environment.num_vehicles)[0] for step in EpisodeDriver(environment).episode(8)]

    assert sum(rewards) == pytest.approx(environment.reward.plan_return(environment.plan))


def test_steps_run_on_a_loaded_scenario(environment):
    driver = EpisodeDriver(environment)
    for step in driver.episode(1):
        step.commit(0)

    environment.load(make_scenario(num_jobs=2, num_vehicles=1))
    committed = []
    for step in driver.steps():
        reward, info = step.commit(0)
        assert (step.reward, step.info) == (reward, info)
        committed.append(info["job_id"])

    assert committed == [0, 1]


def test_resuming_without_a_commit_raises(environment):
    environment.load(make_scenario(num_jobs=2, num_vehicles=1))
    steps = EpisodeDriver(environment).steps()
    next(steps)

    with pytest.raises(RuntimeError, match="not committed"):
        next(steps)


def test_a_step_commits_only_once(environment):
    environment.load(make_scenario(num_jobs=2, num_vehicles=1))
    step = next(EpisodeDriver(environment).steps())
    step.commit(0)

    with pytest.raises(RuntimeError, match="already committed"):
        step.commit(0)
