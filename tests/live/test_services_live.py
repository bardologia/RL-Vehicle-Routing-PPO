import socket

import polyline
import pytest

from configuration  import Config
from core.shared    import AssignmentEnvironment, RoutingState, VroomClient
from tests.conftest import make_scenario


def _service_up(port):
    with socket.socket() as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("localhost", port)) == 0


pytestmark = pytest.mark.skipif(
    not (_service_up(3000) and _service_up(5000)),
    reason="VROOM/OSRM containers not running",
)


def test_joint_solve_serves_retrievals_as_depot_shipments():
    scenario = make_scenario(num_jobs=5, num_vehicles=2)
    state    = VroomClient(Config().service).solve_joint(scenario)

    assert isinstance(state, RoutingState)
    assert set(state.assignment) | state.unassigned_ids == {0, 1, 2, 3, 4}
    assert state.cost > 0

    for route in state.routes.values():
        pickups    = [stop.job_id for stop in route.stops if stop.kind == "pickup"]
        deliveries = [stop.job_id for stop in route.stops if stop.kind == "delivery"]
        assert sorted(pickups) == sorted(deliveries)
        assert all(stop.location == scenario.depot for stop in route.stops if stop.kind == "delivery")
        assert route.end == scenario.depot
        assert route.cost == route.duration
        assert route.finish <= scenario.shift_seconds


def test_capacity_forces_a_depot_return_between_pickups():
    scenario = make_scenario(num_jobs=4, num_vehicles=1, capacity=2)
    route    = VroomClient(Config().service).solve(scenario, [0], [0, 1, 2, 3]).routes[0]

    kinds = [stop.kind for stop in route.stops]

    assert max(stop.load for stop in route.stops) <= 2
    assert kinds.count("delivery") == 4
    assert kinds.index("delivery") < len(kinds) - 1 - kinds[::-1].index("pickup")
    assert route.stops[-1].kind == "delivery"


def test_a_job_beyond_the_shift_comes_back_unassigned():
    scenario                  = make_scenario(num_jobs=3, num_vehicles=1, shift_seconds=900)
    scenario.jobs[2].location = (-46.95, -23.85)

    state = VroomClient(Config().service).solve(scenario, [0], [0, 1, 2])

    assert 2 in state.unassigned_ids
    assert all(route.finish <= 900 for route in state.routes.values())


def test_geometry_is_returned_only_when_asked():
    client   = VroomClient(Config().service)
    scenario = make_scenario(num_jobs=3, num_vehicles=1)

    plain = client.solve(scenario, [0], [0, 1, 2])
    drawn = client.solve(scenario, [0], [0, 1, 2], geometry=True)

    assert all(route.geometry is None and route.distance is None for route in plain.routes.values())
    assert all(len(polyline.decode(route.geometry)) > 2 and route.distance > 0 for route in drawn.routes.values())
    assert drawn.cost == plain.cost


def test_live_episode_return_equals_the_final_plan_return():
    environment = AssignmentEnvironment(Config())
    environment.sample_episode(7)

    total = 0.0
    while not environment.done:
        probes  = environment.probes()
        fitting = [(increase, index) for index, increase in enumerate(probes) if increase is not None]
        total  += environment.step(min(fitting)[1] if fitting else 0)[0]

    assert total == pytest.approx(environment.reward.plan_return(environment.plan))
    assert environment.solve_joint().cost > 0
