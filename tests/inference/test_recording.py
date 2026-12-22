import json

import pytest

from core.inference import AgentRoster, EpisodeRecorder, GreedyInsertionAgent, JointAgent, ModelAgent, RandomAgent, TraceFile
from core.shared    import AssignmentEnvironment, Scenario
from tests.conftest import ScriptedPolicy, make_scenario


@pytest.fixture
def recorder(cpu_config, fake_vroom):
    return EpisodeRecorder(cpu_config)


def test_trace_holds_one_frame_per_job_with_a_probe_per_vehicle(recorder):
    trace = recorder.record(GreedyInsertionAgent(), make_scenario(num_jobs=6, num_vehicles=3), seed=0)

    assert trace["schema"] == "assignment-trace-v1"
    assert (trace["agent"], trace["seed"]) == ("greedy_insertion", 0)
    assert trace["reward"] == {"cost_scale_seconds": 3600.0, "unassigned_penalty": 2.0}
    assert [frame["index"] for frame in trace["steps"]] == [frame["job_id"] for frame in trace["steps"]] == list(range(6))
    assert all(len(frame["probes"]) == 3 for frame in trace["steps"])
    assert all(frame["probabilities"] is None and frame["value"] is None for frame in trace["steps"])


def test_greedy_insertion_has_no_regret_and_agrees_with_itself(recorder):
    trace = recorder.record(GreedyInsertionAgent(), make_scenario(num_jobs=6, num_vehicles=3), seed=0)

    assert all(frame["regret"] == 0.0 and frame["best"] == frame["vehicle"] for frame in trace["steps"])
    assert trace["summary"]["agreement"] == 1.0
    assert trace["summary"]["regret"] == 0.0


def test_the_chosen_probe_is_the_committed_cost_increase(recorder):
    trace = recorder.record(ModelAgent(ScriptedPolicy([2, 0, 1, 2, 2, 1])), make_scenario(num_jobs=6, num_vehicles=3), seed=0)

    for frame in trace["steps"]:
        assert frame["probes"][frame["vehicle"]] == frame["cost_increase"]
        assert frame["reward"] == pytest.approx(-frame["cost_increase"] / 3600.0)
        assert frame["probabilities"] == pytest.approx([1 / 3] * 3) and frame["value"] == 0.0


def test_regret_is_the_gap_to_the_best_one_step_reward(recorder):
    trace = recorder.record(ModelAgent(ScriptedPolicy([2, 0, 1, 2, 2, 1])), make_scenario(num_jobs=6, num_vehicles=3), seed=0)

    for frame in trace["steps"]:
        best = min(increase for increase in frame["probes"] if increase is not None)
        assert frame["regret"] == pytest.approx((frame["cost_increase"] - best) / 3600.0)

    assert trace["summary"]["regret"] == pytest.approx(sum(frame["regret"] for frame in trace["steps"]))


def test_cumulative_hours_and_the_return_match_the_final_plan(recorder):
    trace = recorder.record(RandomAgent(), make_scenario(num_jobs=8, num_vehicles=3), seed=4)
    cost  = sum(route["cost"] for route in trace["plan"]["routes"])

    assert trace["steps"][-1]["route_hours"] == pytest.approx(cost / 3600.0)
    assert trace["summary"]["route_hours"] == pytest.approx(cost / 3600.0)
    assert trace["summary"]["return"] == pytest.approx(sum(frame["reward"] for frame in trace["steps"]))
    assert trace["summary"]["return"] == pytest.approx(-cost / 3600.0 - 2.0 * len(trace["plan"]["unassigned"]))
    assert sum(frame["cost_increase"] for frame in trace["steps"]) == cost


def test_routes_carry_their_geometry(recorder):
    trace = recorder.record(GreedyInsertionAgent(), make_scenario(num_jobs=5, num_vehicles=2), seed=0)

    assert all(route["geometry"] for route in trace["plan"]["routes"] + trace["joint"]["routes"])
    assert all(frame["route"]["geometry"] and frame["route"]["vehicle_id"] == frame["vehicle"] for frame in trace["steps"])


def test_a_job_that_fits_nowhere_has_no_route_and_pays_the_penalty(recorder):
    trace = recorder.record(GreedyInsertionAgent(), make_scenario(num_jobs=2, num_vehicles=2, shift_seconds=60), seed=0)

    for frame in trace["steps"]:
        assert (frame["fitted"], frame["route"], frame["best"], frame["probes"]) == (False, None, None, [None, None])
        assert (frame["reward"], frame["regret"]) == (-2.0, 0.0)

    assert [frame["unassigned"] for frame in trace["steps"]] == [1, 2]
    assert trace["summary"]["gap_pct"] is None


def test_the_joint_trace_has_no_steps_and_its_plan_is_the_reference(recorder):
    trace = recorder.record(JointAgent(), make_scenario(num_jobs=6, num_vehicles=3), seed=0)

    assert trace["steps"] == []
    assert trace["plan"] == trace["joint"]
    assert trace["summary"]["gap_pct"] == 0.0
    assert trace["summary"]["return"] == trace["summary"]["joint_return"]
    assert trace["summary"]["agreement"] is None and trace["summary"]["regret"] is None


def test_every_sequential_trace_ends_with_the_same_joint_plan(recorder):
    scenario = make_scenario(num_jobs=6, num_vehicles=3)
    joints   = [recorder.record(AgentRoster().build(name), scenario, seed=1)["joint"] for name in ("random", "nearest", "greedy_insertion", "vroom_joint")]

    assert all(joint == joints[0] for joint in joints)


def test_the_recorder_plays_the_same_episode_as_an_evaluation(recorder, cpu_config, fake_vroom):
    scenario    = make_scenario(num_jobs=7, num_vehicles=3)
    trace       = recorder.record(RandomAgent(), scenario, seed=9)
    environment = AssignmentEnvironment(cpu_config, vroom=fake_vroom)
    environment.load(scenario)
    outcome     = RandomAgent().play(environment, 9)

    assert [frame["vehicle"] for frame in trace["steps"]] == [choice.vehicle for choice in outcome.choices]
    assert trace["summary"]["return"] == pytest.approx(outcome.episode_return)


def test_trace_files_round_trip_and_rebuild_the_scenario_and_plans(recorder, tmp_path):
    scenario = make_scenario(num_jobs=4, num_vehicles=2)
    trace    = recorder.record(GreedyInsertionAgent(), scenario, seed=0)
    path     = TraceFile().write(str(tmp_path / "trace.json"), trace)
    loaded   = TraceFile().read(path)

    assert loaded == json.loads(json.dumps(trace))
    assert Scenario.from_dict(loaded["scenario"]) == scenario
    assert sum(route["cost"] for route in loaded["joint"]["routes"]) == round(loaded["summary"]["joint_route_hours"] * 3600)


def test_trace_file_refuses_another_schema(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"frames": []}))

    with pytest.raises(ValueError, match="not an assignment-trace-v1 trace"):
        TraceFile().read(str(path))
