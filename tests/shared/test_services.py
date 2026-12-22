import pytest
from requests.exceptions import ConnectionError as RequestsConnectionError

from core.shared          import RoutingState, Scenario
from core.shared.services import VroomClient, VroomClientSpec
from tests.conftest       import CapturingLogger, load_fixture, make_scenario


class FakeResponse:
    def __init__(self, status_code, payload=None, text=""):
        self.status_code = status_code
        self._payload    = payload
        self.text        = text

    def json(self):
        if self._payload is None:
            raise ValueError("no JSON body")
        return self._payload


class FakeSession:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls   = []

    def post(self, url, json=None, timeout=None):
        self.calls.append((url, json))
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer


def solved():
    return FakeResponse(200, payload=load_fixture("vroom_shipments_solution")["solution"])


def fixture_scenario():
    return Scenario.from_dict(load_fixture("vroom_shipments_solution")["scenario"])


def client_with(cpu_config, answers, logger=None):
    session                          = FakeSession(answers)
    cpu_config.service._http_session = session
    client                           = VroomClient(cpu_config.service, logger=logger, spec=VroomClientSpec(backoff_factor=0.0))
    return client, session


def test_request_carries_vehicles_ending_at_the_depot_and_shipments_sharing_ids(cpu_config):
    client, session = client_with(cpu_config, [solved()])
    scenario        = fixture_scenario()

    state = client.solve(scenario, [1, 0], [4, 0, 2], geometry=False)

    url, payload = session.calls[0]
    assert isinstance(state, RoutingState)
    assert url == cpu_config.service.vroom_url
    assert set(payload) == {"vehicles", "shipments", "options"}
    assert payload["options"] == {"g": False}
    assert [vehicle["id"] for vehicle in payload["vehicles"]] == [0, 1]
    assert all(vehicle["end"] == list(scenario.depot) and vehicle["time_window"] == [0, scenario.shift_seconds] for vehicle in payload["vehicles"])
    assert [shipment["pickup"]["id"] for shipment in payload["shipments"]] == [0, 2, 4]
    assert all(shipment["pickup"]["id"] == shipment["delivery"]["id"] for shipment in payload["shipments"])
    assert all(shipment["delivery"]["service"] == scenario.depot_service for shipment in payload["shipments"])


def test_single_vehicle_and_joint_solves_differ_only_in_their_subsets(cpu_config):
    client, session = client_with(cpu_config, [solved()])
    scenario        = fixture_scenario()

    client.solve(scenario, [1], [0, 3])
    client.solve_joint(scenario, geometry=True)

    single = session.calls[0][1]
    joint  = session.calls[1][1]
    assert [vehicle["id"] for vehicle in single["vehicles"]] == [1]
    assert [shipment["pickup"]["id"] for shipment in single["shipments"]] == [0, 3]
    assert [vehicle["id"] for vehicle in joint["vehicles"]] == [0, 1]
    assert [shipment["pickup"]["id"] for shipment in joint["shipments"]] == [0, 1, 2, 3, 4]
    assert joint["options"] == {"g": True}


def test_solve_without_jobs_sends_nothing_and_returns_an_empty_plan(cpu_config):
    client, session = client_with(cpu_config, [solved()])

    state = client.solve(make_scenario(), [0], [])

    assert session.calls == []
    assert state.routes == {}
    assert state.unassigned_ids == set()


def test_identical_requests_are_cached_and_return_independent_states(cpu_config):
    client, session = client_with(cpu_config, [solved()])
    scenario        = fixture_scenario()

    first  = client.solve(scenario, [0, 1], [0, 1, 2, 3, 4])
    first.mark_unassigned(99)
    second = client.solve(scenario, [1, 0], [4, 3, 2, 1, 0])

    assert len(session.calls) == 1
    assert 99 not in second.unassigned_ids
    assert second.to_payload() == RoutingState.from_vroom(solved().json(), geometry=False).to_payload()


def test_geometry_is_part_of_the_cache_key(cpu_config):
    client, session = client_with(cpu_config, [solved()])
    scenario        = fixture_scenario()

    client.solve(scenario, [0, 1], [0, 1])
    drawn = client.solve(scenario, [0, 1], [0, 1], geometry=True)

    assert len(session.calls) == 2
    assert all(route.geometry is not None for route in drawn.routes.values())


def test_cache_is_cleared_once_it_reaches_its_limit(cpu_config):
    cpu_config.service.solve_cache_limit = 2
    client, session = client_with(cpu_config, [solved()])
    scenario        = fixture_scenario()

    for job_ids in ([0], [1], [2], [0]):
        client.solve(scenario, [0], job_ids)

    assert len(session.calls) == 4


def test_transient_server_errors_are_retried(cpu_config):
    client, session = client_with(cpu_config, [FakeResponse(503, text="busy"), RequestsConnectionError("reset"), solved()])

    assert isinstance(client.solve(fixture_scenario(), [0], [0]), RoutingState)
    assert len(session.calls) == 3


def test_a_service_that_stays_down_raises(cpu_config):
    client, session = client_with(cpu_config, [FakeResponse(500, text="boom")])

    with pytest.raises(RuntimeError, match="VROOM unavailable"):
        client.solve(fixture_scenario(), [0], [0])

    assert len(session.calls) == client.spec.max_attempts


def test_input_and_internal_errors_raise_without_retry(cpu_config):
    for code in VroomClientSpec().permanent_codes:
        client, session = client_with(cpu_config, [FakeResponse(400, payload={"code": code, "error": "bad"}, text="bad")])

        with pytest.raises(RuntimeError, match=f"code {code}"):
            client.solve(fixture_scenario(), [0], [0])
        assert len(session.calls) == 1


def test_client_errors_without_a_vroom_code_raise_without_retry(cpu_config):
    client, session = client_with(cpu_config, [FakeResponse(404, text="not found")])

    with pytest.raises(RuntimeError, match="HTTP 404"):
        client.solve(fixture_scenario(), [0], [0])
    assert len(session.calls) == 1


def test_routing_errors_are_retried_then_return_none(cpu_config):
    logger          = CapturingLogger()
    client, session = client_with(cpu_config, [FakeResponse(500, payload={"code": 3, "error": "unroutable"}, text="unroutable")], logger=logger)

    assert client.solve(fixture_scenario(), [0], [0]) is None
    assert len(session.calls) == client.spec.max_attempts
    assert any("could not route" in message for message in logger.warnings)


def test_unroutable_requests_are_not_cached(cpu_config):
    spec            = VroomClientSpec()
    answers         = [FakeResponse(500, payload={"code": 3, "error": "unroutable"}, text="unroutable")] * spec.max_attempts + [solved()]
    client, session = client_with(cpu_config, answers)
    scenario        = fixture_scenario()

    assert client.solve(scenario, [0], [0]) is None
    assert isinstance(client.solve(scenario, [0], [0]), RoutingState)
    assert len(session.calls) == spec.max_attempts + 1
