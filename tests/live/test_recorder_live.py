import socket

import numpy as np
import polyline
import pytest

from configuration  import Config
from core.inference import EpisodeRecorder, GreedyInsertionAgent, JointAgent, NearestAgent
from core.shared    import AssignmentEnvironment


def _service_up(port):
    with socket.socket() as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("localhost", port)) == 0


pytestmark = pytest.mark.skipif(
    not (_service_up(3000) and _service_up(5000)),
    reason="VROOM/OSRM containers not running",
)


def test_recorded_routes_follow_the_road_geometry_of_vroom():
    recorder = EpisodeRecorder(Config())
    scenario = recorder.environment.sampler.sample(1_000_123)
    trace    = recorder.record(NearestAgent(), scenario, seed=1_000_123)

    routes = trace["plan"]["routes"] + trace["joint"]["routes"] + [frame["route"] for frame in trace["steps"] if frame["route"] is not None]

    assert len(trace["steps"]) == len(scenario.jobs)
    assert all(len(polyline.decode(route["geometry"])) > 2 and route["distance"] > 0 for route in routes)
    assert all(frame["probes"][frame["vehicle"]] == frame["cost_increase"] for frame in trace["steps"] if frame["fitted"])
    assert trace["summary"]["return"] == pytest.approx(-trace["summary"]["route_hours"] - 2.0 * trace["summary"]["unassigned"])


def test_greedy_insertion_has_no_one_step_regret_on_live_vroom():
    recorder = EpisodeRecorder(Config())
    trace    = recorder.record(GreedyInsertionAgent(), recorder.environment.sampler.sample(1_000_321), seed=1_000_321)

    assert trace["summary"]["regret"] == 0.0
    assert trace["summary"]["agreement"] == 1.0


def test_the_joint_plan_beats_greedy_insertion_on_average():
    environment = AssignmentEnvironment(Config())
    greedy      = []
    joint       = []

    for seed in range(1_000_500, 1_000_508):
        scenario = environment.sampler.sample(seed)
        environment.load(scenario)
        greedy.append(GreedyInsertionAgent().play(environment, seed).episode_return)
        environment.load(scenario)
        joint.append(JointAgent().play(environment, seed).episode_return)

    assert np.mean(joint) > np.mean(greedy)
