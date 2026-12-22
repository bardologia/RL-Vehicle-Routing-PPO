import pytest

from core.inference import AgentNames, AgentRoster, Choice, GreedyInsertionAgent, JointAgent, ModelAgent, NearestAgent, RandomAgent
from core.shared    import Job, Scenario, Vehicle
from tests.conftest import FAKE_DEPOT, ScriptedPolicy, make_scenario


def play(environment, agent, scenario, seed=0):
    environment.load(scenario)
    return agent.play(environment, seed)


def spread_scenario(job_locations):
    vehicles = [Vehicle(id=0, start=(-46.70, -23.55), capacity=5), Vehicle(id=1, start=(-46.63, -23.62), capacity=5), Vehicle(id=2, start=(-46.56, -23.55), capacity=5)]
    jobs     = [Job(id=index, location=location, service=300) for index, location in enumerate(job_locations)]
    return Scenario(depot=FAKE_DEPOT, vehicles=vehicles, jobs=jobs, shift_seconds=28_800, depot_service=120)


def test_random_agent_reproduces_its_picks_for_a_seed_and_covers_the_fleet(environment):
    scenario = make_scenario(num_jobs=10, num_vehicles=3)
    first    = [choice.vehicle for choice in play(environment, RandomAgent(), scenario, seed=5).choices]
    second   = [choice.vehicle for choice in play(environment, RandomAgent(), scenario, seed=5).choices]
    other    = [choice.vehicle for choice in play(environment, RandomAgent(), scenario, seed=6).choices]

    assert first == second
    assert first != other
    assert set(first) | set(other) == {0, 1, 2}


def test_nearest_agent_picks_the_vehicle_whose_start_is_closest(environment):
    outcome = play(environment, NearestAgent(), spread_scenario([(-46.565, -23.551)]))

    assert outcome.choices[0].vehicle == 2


def test_nearest_agent_counts_the_pickups_a_vehicle_already_serves(environment):
    outcome = play(environment, NearestAgent(), spread_scenario([(-46.60, -23.59), (-46.585, -23.575)]))

    assert [choice.vehicle for choice in outcome.choices] == [1, 1]


def test_nearest_agent_breaks_ties_on_the_lowest_index(environment):
    scenario                   = make_scenario(num_jobs=2, num_vehicles=2)
    scenario.vehicles[1].start = scenario.vehicles[0].start

    assert play(environment, NearestAgent(), scenario).choices[0].vehicle == 0


@pytest.mark.parametrize("probes, expected", [([300, None, 200, 200], 2), ([5, 5], 0), ([None, 40], 1), ([None, None], None)])
def test_greedy_insertion_pick_takes_the_smallest_growth_lowest_index_on_ties(probes, expected):
    assert GreedyInsertionAgent.pick(probes) == expected


def test_greedy_insertion_never_does_worse_than_any_single_vehicle_on_a_step(environment):
    environment.load(make_scenario(num_jobs=6, num_vehicles=3))

    for _ in range(6):
        probes = environment.probes()
        choice = GreedyInsertionAgent().choose(environment, None, None)
        assert probes[choice.vehicle] == min(increase for increase in probes if increase is not None)
        environment.step(choice.vehicle)


def test_greedy_insertion_leaves_a_job_unassigned_when_no_vehicle_fits(environment):
    outcome = play(environment, GreedyInsertionAgent(), make_scenario(num_jobs=3, num_vehicles=2, shift_seconds=60))

    assert outcome.unassigned == 3
    assert outcome.episode_return == pytest.approx(-6.0)


def test_joint_agent_solves_the_scenario_in_one_vroom_call(environment, fake_vroom):
    environment.load(make_scenario(num_jobs=6, num_vehicles=3))
    posts   = len(fake_vroom.posts)
    outcome = JointAgent().play(environment, 0)

    assert len(fake_vroom.posts) == posts + 1
    assert len(fake_vroom.posts[-1]["shipments"]) == 6 and len(fake_vroom.posts[-1]["vehicles"]) == 3
    assert outcome.choices == [] and outcome.rewards == []
    assert outcome.episode_return == pytest.approx(environment.reward.plan_return(outcome.plan))
    assert environment.cursor == 0


def test_model_agent_reports_the_policy_probabilities_and_value(environment):
    outcome = play(environment, ModelAgent(ScriptedPolicy([1, 0, 1])), make_scenario(num_jobs=4, num_vehicles=2))

    assert [choice.vehicle for choice in outcome.choices] == [1, 0, 1, 1]
    assert all(choice.probabilities == [0.5, 0.5] and choice.value == 0.0 for choice in outcome.choices)


@pytest.mark.parametrize("name", ["random", "nearest", "greedy_insertion"])
def test_a_sequential_return_equals_the_return_of_its_plan(environment, name):
    outcome = play(environment, AgentRoster().build(name), make_scenario(num_jobs=7, num_vehicles=3), seed=2)

    assert outcome.episode_return == pytest.approx(environment.reward.plan_return(outcome.plan))
    assert outcome.episode_return == pytest.approx(-outcome.route_hours - 2.0 * outcome.unassigned)
    assert len(outcome.choices) == len(outcome.rewards) == 7


def test_roster_builds_every_agent_by_name():
    names  = AgentNames().all
    agents = AgentRoster(policy=ScriptedPolicy([0]), greedy=False).build_all(names)

    assert [agent.name for agent in agents.values()] == list(names)
    assert agents["model"].greedy is False
    assert [agent.sequential for agent in agents.values()] == [True, True, True, True, False]


def test_roster_refuses_an_unknown_name_and_a_model_without_policy():
    with pytest.raises(ValueError, match="Unknown agent"):
        AgentRoster().build("teacher")
    with pytest.raises(ValueError, match="needs a policy"):
        AgentRoster().build("model")


def test_choice_defaults_carry_no_policy_output():
    assert Choice(vehicle=1) == Choice(vehicle=1, probabilities=None, value=None)
