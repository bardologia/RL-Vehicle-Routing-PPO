import pytest

from core.shared    import AssignmentEnvironment, RoutingState, Scenario
from tests.conftest import FAKE_DEPOT, make_jobs, make_scenario


def test_sample_episode_loads_the_seeded_scenario_with_an_empty_plan(environment):
    scenario = environment.sample_episode(11)

    assert scenario == environment.sampler.sample(11)
    assert environment.scenario is scenario
    assert environment.plan.routes == {}
    assert environment.cursor == 0
    assert not environment.done
    assert environment.current_job is scenario.jobs[0]


def test_default_client_is_built_from_the_service_config(cpu_config, fake_vroom):
    assert AssignmentEnvironment(cpu_config).vroom is fake_vroom


def test_load_refuses_a_scenario_without_vehicles(environment):
    with pytest.raises(ValueError, match="vehicle"):
        environment.load(Scenario(depot=FAKE_DEPOT, vehicles=[], jobs=make_jobs(2), shift_seconds=3600, depot_service=120))


def test_a_fitting_step_extends_the_route_and_charges_its_cost_growth(environment, cpu_config):
    environment.load(make_scenario(num_jobs=3, num_vehicles=2))

    first_reward, first   = environment.step(1)
    second_reward, second = environment.step(1)
    route                 = environment.plan.route_of_vehicle(1)

    assert first["fitted"] and second["fitted"]
    assert route.job_ids == [0, 1]
    assert first["cost_increase"] + second["cost_increase"] == route.cost == environment.plan.cost == second["plan_cost"]
    assert first_reward == pytest.approx(-first["cost_increase"] / cpu_config.reward.cost_scale_seconds)
    assert second_reward == second["reward"]
    assert (first["job_id"], first["vehicle_id"], second["job_id"]) == (0, 1, 1)
    assert environment.cursor == 2


def test_a_job_that_does_not_fit_is_unassigned_and_the_route_is_kept(environment, cpu_config):
    environment.load(make_scenario(num_jobs=3, num_vehicles=1, shift_seconds=1_200))

    environment.step(0)
    kept           = environment.plan.route_of_vehicle(0)
    reward, info   = environment.step(0)

    assert not info["fitted"]
    assert info["cost_increase"] == 0
    assert reward == -cpu_config.reward.unassigned_penalty
    assert environment.plan.route_of_vehicle(0) is kept
    assert environment.plan.unassigned_ids == {1}
    assert environment.graph.statuses(environment.scenario, environment.plan, environment.cursor) == ["assigned", "unassigned", "current"]


def test_a_resolve_that_drops_an_earlier_job_counts_as_not_fitting(environment, monkeypatch):
    environment.load(make_scenario(num_jobs=2, num_vehicles=1))
    environment.step(0)
    kept = environment.plan.route_of_vehicle(0)

    monkeypatch.setattr(environment.vroom, "solve", lambda scenario, vehicle_ids, job_ids, geometry=False: RoutingState(routes=[kept], unassigned_ids={0}))
    _, info = environment.step(0)

    assert not info["fitted"]
    assert environment.plan.assignment == {0: 0}
    assert environment.plan.unassigned_ids == {1}


def test_a_refused_request_leaves_the_job_unassigned(environment, monkeypatch):
    environment.load(make_scenario(num_jobs=1, num_vehicles=2))
    monkeypatch.setattr(environment.vroom, "solve", lambda scenario, vehicle_ids, job_ids, geometry=False: None)

    _, info = environment.step(1)

    assert not info["fitted"]
    assert environment.plan.routes == {}
    assert environment.plan.unassigned_ids == {0}
    assert environment.done


def test_only_the_chosen_vehicle_is_solved(environment, fake_vroom):
    environment.load(make_scenario(num_jobs=2, num_vehicles=3))
    environment.step(2)
    environment.step(2)

    assert [[vehicle["id"] for vehicle in payload["vehicles"]] for payload in fake_vroom.posts] == [[2], [2]]
    assert [[shipment["pickup"]["id"] for shipment in payload["shipments"]] for payload in fake_vroom.posts] == [[0], [0, 1]]


def test_probe_reports_the_step_cost_growth_without_changing_the_plan(environment):
    environment.load(make_scenario(num_jobs=3, num_vehicles=2))
    environment.step(0)

    probes = environment.probes()

    assert len(probes) == 2
    assert environment.cursor == 1
    assert environment.plan.assignment == {0: 0}

    _, info = environment.step(0)
    assert info["cost_increase"] == probes[0]


def test_probe_is_none_when_the_job_does_not_fit(environment):
    environment.load(make_scenario(num_jobs=2, num_vehicles=1, shift_seconds=1_200))
    environment.step(0)

    assert environment.probes() == [None]


def test_episode_return_equals_minus_route_hours_minus_the_unassigned_penalty(environment, cpu_config):
    environment.load(make_scenario(num_jobs=6, num_vehicles=2, shift_seconds=1_500))
    rewards = [environment.step(index % 2)[0] for index in range(6)]
    plan    = environment.plan
    reward  = cpu_config.reward

    assert plan.unassigned_ids
    assert sum(rewards) == pytest.approx(-plan.cost / reward.cost_scale_seconds - reward.unassigned_penalty * len(plan.unassigned_ids))
    assert sum(rewards) == pytest.approx(environment.reward.plan_return(plan))


def test_observe_and_step_refuse_a_finished_episode(environment):
    environment.load(make_scenario(num_jobs=1, num_vehicles=1))
    environment.step(0)

    assert environment.done
    with pytest.raises(RuntimeError, match="over"):
        environment.observe()
    with pytest.raises(RuntimeError, match="over"):
        environment.step(0)


def test_step_refuses_a_vehicle_outside_the_fleet(environment):
    environment.load(make_scenario(num_jobs=2, num_vehicles=2))

    with pytest.raises(IndexError):
        environment.step(2)
    with pytest.raises(IndexError):
        environment.probe(-1)


def test_joint_solve_uses_every_vehicle_and_job_in_one_request(environment, fake_vroom):
    environment.load(make_scenario(num_jobs=5, num_vehicles=2))

    plan = environment.solve_joint()

    assert len(fake_vroom.posts) == 1
    assert len(fake_vroom.posts[0]["vehicles"]) == 2
    assert set(plan.assignment) | plan.unassigned_ids == {0, 1, 2, 3, 4}
    assert environment.cursor == 0


def test_joint_solve_raises_when_vroom_refuses(environment, monkeypatch):
    environment.load(make_scenario(num_jobs=2, num_vehicles=1))
    monkeypatch.setattr(environment.vroom, "solve_joint", lambda scenario, geometry=False: None)

    with pytest.raises(RuntimeError, match="joint"):
        environment.solve_joint()


def test_geometry_environment_asks_every_solve_for_polylines(cpu_config, fake_vroom):
    environment = AssignmentEnvironment(cpu_config, vroom=fake_vroom, geometry=True)
    environment.load(make_scenario(num_jobs=2, num_vehicles=2))
    environment.step(0)

    assert all(payload["options"] == {"g": True} for payload in fake_vroom.posts)
    assert environment.plan.route_of_vehicle(0).geometry
    assert all(route.geometry for route in environment.solve_joint().routes.values())
