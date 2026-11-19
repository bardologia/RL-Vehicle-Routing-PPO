import pytest

from core.shared import EpisodeDriver
from tests.conftest import make_scenario


def test_episode_yields_one_step_per_job_in_order(environment):
    driver = EpisodeDriver(environment)
    steps  = []

    for step in driver.episode(3):
        assert step.graph["job"].current.nonzero().flatten().tolist() == [step.index]
        steps.append((step.index, step.job.id))
        step.commit(0)

    jobs = len(environment.scenario.jobs)
    assert steps == [(index, index) for index in range(jobs)]
    assert [record["job_id"] for record in driver.records] == list(range(jobs))
    assert environment.done


def test_episode_return_matches_the_final_plan(environment):
    driver = EpisodeDriver(environment)

    for step in driver.episode(8):
        step.commit(step.index % environment.num_vehicles)

    assert driver.episode_return == pytest.approx(environment.reward.plan_return(environment.plan))
    assert driver.episode_return == pytest.approx(sum(record["reward"] for record in driver.records))


def test_steps_run_on_a_loaded_scenario_and_restart_the_records(environment):
    driver = EpisodeDriver(environment)
    for step in driver.episode(1):
        step.commit(0)

    environment.load(make_scenario(num_jobs=2, num_vehicles=1))
    for step in driver.steps():
        reward, info = step.commit(0)
        assert (step.reward, step.info) == (reward, info)

    assert len(driver.records) == 2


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
