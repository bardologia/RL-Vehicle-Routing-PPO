import json

import pytest

from core.shared    import Job, RoutingState, Scenario, StateSchemas, Vehicle
from tests.conftest import FAKE_DEPOT, load_fixture, make_jobs, make_route, make_scenario, make_vehicles


def test_shipment_payload_picks_up_at_the_job_and_delivers_to_the_depot_under_one_id():
    job     = Job(id=4, location=(-46.61, -23.52), service=450)
    payload = job.shipment_payload(FAKE_DEPOT, 120)

    assert payload["amount"] == [1]
    assert payload["pickup"] == {"id": 4, "location": [-46.61, -23.52], "service": 450}
    assert payload["delivery"] == {"id": 4, "location": [FAKE_DEPOT[0], FAKE_DEPOT[1]], "service": 120}


def test_vehicle_payload_ends_at_the_depot_inside_the_shift():
    vehicle = Vehicle(id=1, start=(-46.60, -23.50), capacity=4)
    payload = vehicle.vroom_payload(FAKE_DEPOT, 21_600)

    assert payload == {"id": 1, "start": [-46.60, -23.50], "end": [FAKE_DEPOT[0], FAKE_DEPOT[1]], "capacity": [4], "time_window": [0, 21_600]}


def test_scenario_round_trips_through_its_dict():
    scenario = make_scenario(num_jobs=5, num_vehicles=3, capacity=4, shift_seconds=18_000)
    restored = Scenario.from_dict(scenario.to_dict())

    assert restored == scenario
    assert scenario.to_dict()["schema"] == StateSchemas().scenario


def test_scenario_refuses_another_schema():
    payload           = make_scenario().to_dict()
    payload["schema"] = "routing-state-v2"

    with pytest.raises(ValueError, match="schema"):
        Scenario.from_dict(payload)


def test_scenario_refuses_ids_that_differ_from_positions():
    jobs       = make_jobs(3)
    jobs[1].id = 7

    with pytest.raises(ValueError, match="Job ids"):
        Scenario(depot=FAKE_DEPOT, vehicles=make_vehicles(1), jobs=jobs, shift_seconds=3600, depot_service=120)

    vehicles       = make_vehicles(2)
    vehicles[0].id = 1

    with pytest.raises(ValueError, match="Vehicle ids"):
        Scenario(depot=FAKE_DEPOT, vehicles=vehicles, jobs=make_jobs(1), shift_seconds=3600, depot_service=120)


def test_live_solution_parses_routes_stops_and_one_entry_per_unassigned_shipment():
    fixture  = load_fixture("vroom_shipments_solution")
    solution = fixture["solution"]
    state    = RoutingState.from_vroom(solution, geometry=True)

    assert sorted(state.routes) == [route["vehicle"] for route in solution["routes"]]
    assert state.unassigned_ids == {3}
    assert state.cost == solution["summary"]["cost"]

    for raw in solution["routes"]:
        route = state.routes[raw["vehicle"]]
        steps = [step for step in raw["steps"] if step["type"] in ("pickup", "delivery")]

        assert [(stop.kind, stop.job_id) for stop in route.stops] == [(step["type"], step["id"]) for step in steps]
        assert route.finish == raw["steps"][-1]["arrival"]
        assert route.end == tuple(fixture["scenario"]["depot"])
        assert route.geometry == raw["geometry"]
        assert route.distance == raw["distance"]
        assert all(stop.location == route.end for stop in route.stops if stop.kind == "delivery")


def test_assignment_maps_every_served_job_to_its_vehicle():
    state = RoutingState.from_vroom(load_fixture("vroom_shipments_solution")["solution"], geometry=False)

    assert set(state.assignment) == {0, 1, 2, 4}
    assert all(state.routes[vehicle_id].geometry is None for vehicle_id in state.routes)
    assert all(job_id in state.routes[vehicle_id].job_ids for job_id, vehicle_id in state.assignment.items())


def test_state_payload_orders_routes_by_vehicle_and_lists_unassigned_jobs():
    vehicles = make_vehicles(2)
    jobs     = make_jobs(4)
    state    = RoutingState(routes=[make_route(vehicles[1], jobs[:2], cost=900), make_route(vehicles[0], jobs[2:3], cost=400)], unassigned_ids={3})
    payload  = json.loads(json.dumps(state.to_payload()))

    assert payload["schema"] == StateSchemas().state
    assert [route["vehicle_id"] for route in payload["routes"]] == [0, 1]
    assert [route["cost"] for route in payload["routes"]] == [400, 900]
    assert payload["routes"][0] == state.routes[0].to_dict()
    assert payload["unassigned"] == [3]


def test_copy_owns_its_route_table_and_unassigned_set():
    vehicles = make_vehicles(2)
    jobs     = make_jobs(3)
    state    = RoutingState(routes=[make_route(vehicles[0], jobs[:1])])
    copied   = state.copy()

    copied.replace_route(make_route(vehicles[1], jobs[1:2]))
    copied.mark_unassigned(2)

    assert sorted(state.routes) == [0]
    assert state.unassigned_ids == set()


def test_replace_route_swaps_one_vehicle_and_cost_sums_routes():
    vehicles = make_vehicles(2)
    jobs     = make_jobs(3)
    state    = RoutingState(routes=[make_route(vehicles[0], jobs[:1], cost=300), make_route(vehicles[1], jobs[1:2], cost=500)])

    state.replace_route(make_route(vehicles[0], jobs[:1] + jobs[2:], cost=700))

    assert state.cost == 1200
    assert state.route_of_vehicle(0).job_ids == [0, 2]
    assert state.route_of_vehicle(1).job_ids == [1]
    assert state.route_of_vehicle(5) is None


def test_route_dict_lists_its_pickups_and_depot_deliveries():
    route = make_route(make_vehicles(1)[0], make_jobs(2), cost=820)
    data  = route.to_dict()

    assert (data["vehicle_id"], data["cost"]) == (0, 820)
    assert [stop["job_id"] for stop in data["stops"] if stop["kind"] == "pickup"] == route.job_ids
    assert data["stops"] == [stop.to_dict() for stop in route.stops]
