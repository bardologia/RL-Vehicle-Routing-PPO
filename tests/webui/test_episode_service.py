"""Tests of the episode service on the real recorder and the fake VROOM: every source resolves to one scenario, every agent records a lane on it, lanes reproduce the evaluation report, queued lanes cancel, recordings survive a restart, and malformed requests are refused."""

import json
import threading
import time

import pytest

from checkpoint_catalog import CheckpointCatalog
from configuration      import Config
from core.shared        import ScenarioSampler
from episode_service    import EpisodeService
from project_paths      import RunLayout
from results_browser    import RunBrowser
from scenario_templates import ScenarioTemplates
from web_errors         import ApiError
from tests.conftest       import CapturingLogger
from tests.webui.conftest import save_checkpoint


ALL_AGENTS = [{"agent": "model", "run_name": "run_a"}, {"agent": "random"}, {"agent": "nearest"}, {"agent": "greedy_insertion"}, {"agent": "vroom_joint"}]


def build(paths):
    """Returns an episode service over the temporary paths with a real catalog and run browser."""
    layout  = RunLayout(paths)
    catalog = CheckpointCatalog(layout)
    return EpisodeService(paths, Config(), catalog, RunBrowser(paths, layout, catalog), CapturingLogger())


def wait_for(condition, limit=20.0):
    """Polls a condition until it holds or the limit in seconds passes."""
    started = time.time()
    while time.time() - started < limit:
        if condition():
            return
        time.sleep(0.01)
    raise AssertionError("condition not reached")


def finished(service, episode_id):
    """Returns whether no lane of a recording is queued or running."""
    return service.status(episode_id)["status"] != "running"


@pytest.fixture
def service(paths, cpu_config, fake_vroom):
    """Returns an episode service whose run_a holds a fresh checkpoint."""
    save_checkpoint(paths.run_dir("run_a"), cpu_config)
    return build(paths)


def test_a_seed_recording_plays_every_agent_on_the_sampled_scenario(service):
    created = service.create({"source": {"kind": "seed", "seed": 7}, "agents": ALL_AGENTS})

    assert created["agent_keys"] == ["model~run_a~greedy", "random", "nearest", "greedy_insertion", "vroom_joint"]
    wait_for(lambda: finished(service, created["episode_id"]))

    status   = service.status(created["episode_id"])
    scenario = ScenarioSampler(Config().env).sample(7).to_dict()

    assert (status["status"], status["source"], status["seed"]) == ("finished", {"kind": "seed", "seed": 7}, 7)
    assert (status["jobs"], status["vehicles"]) == (len(scenario["jobs"]), len(scenario["vehicles"]))
    assert service.scenario(created["episode_id"])["scenario"] == scenario

    for key, lane in status["lanes"].items():
        trace = json.loads(service.trace_path(created["episode_id"], key).read_text())
        assert (lane["status"], lane["error"], lane["summary"]) == ("finished", None, trace["summary"])
        assert trace["scenario"] == scenario

    assert (status["lanes"]["model~run_a~greedy"]["greedy"], status["lanes"]["random"]["greedy"]) == (True, None)
    assert status["lanes"]["vroom_joint"]["summary"]["gap_pct"] == 0.0


def test_an_evaluation_recording_reproduces_the_report_row(paths, evaluated_run, fake_vroom):
    service = build(paths)
    report  = json.loads((evaluated_run / "evaluation_seed1000000.json").read_text())
    created = service.create({"source": {"kind": "evaluation", "run": "run_a", "report_seed": 1_000_000, "index": 2}, "agents": ALL_AGENTS})
    wait_for(lambda: finished(service, created["episode_id"]))

    status = service.status(created["episode_id"])
    row    = report["scenarios"][2]

    assert status["source"] == {"kind": "evaluation", "run": "run_a", "report_seed": 1_000_000, "index": 2, "seed": 1_000_002}
    assert (status["jobs"], status["vehicles"]) == (row["jobs"], row["vehicles"])

    for key, agent in zip(created["agent_keys"], ("model", "random", "nearest", "greedy_insertion", "vroom_joint")):
        assert status["lanes"][key]["summary"]["return"] == pytest.approx(row["return"][agent])


def test_a_lab_scenario_records_and_reads_back(service):
    template = ScenarioTemplates(Config().env).catalog()[0]
    created  = service.create({"source": {"kind": "scenario", "name": template["title"], "scenario": template["scenario"], "seed": 3}, "agents": [{"agent": "greedy_insertion"}, {"agent": "vroom_joint"}]})
    wait_for(lambda: finished(service, created["episode_id"]))

    assert service.status(created["episode_id"])["source"] == {"kind": "scenario", "name": template["title"], "seed": 3}
    assert service.scenario(created["episode_id"]) == {"scenario": template["scenario"], "source": {"kind": "scenario", "name": template["title"], "seed": 3}, "seed": 3}
    assert [entry["episode_id"] for entry in service.list()] == [created["episode_id"]]
    assert service.list()[0]["lanes"]["vroom_joint"]["status"] == "finished"


def test_queued_lanes_cancel_and_a_busy_lane_refuses_a_second_request(service, monkeypatch):
    gate  = threading.Event()
    trace = service._trace
    monkeypatch.setattr(service, "_trace", lambda episode, lane: gate.wait(10) and trace(episode, lane))
    monkeypatch.setattr(service, "pool", type(service.pool)(max_workers=1))

    created = service.create({"source": {"kind": "seed", "seed": 1}, "agents": [{"agent": "greedy_insertion"}, {"agent": "nearest"}, {"agent": "random"}]})
    wait_for(lambda: service.status(created["episode_id"])["lanes"]["greedy_insertion"]["status"] == "running")

    with pytest.raises(ApiError) as raised:
        service.add_agents(created["episode_id"], {"agents": [{"agent": "nearest"}]})
    assert raised.value.status == 409

    with pytest.raises(ApiError) as raised:
        service.trace_path(created["episode_id"], "greedy_insertion")
    assert raised.value.status == 409

    assert service.cancel(created["episode_id"]) == {"ok": True}
    gate.set()
    wait_for(lambda: finished(service, created["episode_id"]))

    lanes = service.status(created["episode_id"])["lanes"]
    assert [lanes[key]["status"] for key in ("greedy_insertion", "nearest", "random")] == ["finished", "cancelled", "cancelled"]

    again = service.add_agents(created["episode_id"], {"agents": [{"agent": "nearest"}]})
    wait_for(lambda: finished(service, created["episode_id"]))
    assert again["agent_keys"] == ["nearest"]
    assert service.status(created["episode_id"])["lanes"]["nearest"]["status"] == "finished"


def test_a_failing_lane_reports_its_error_and_the_others_finish(service, monkeypatch):
    trace = service._trace

    def explode_nearest(episode, lane):
        if lane["agent"] == "nearest":
            raise RuntimeError("recorder exploded\nsecond line")
        return trace(episode, lane)

    monkeypatch.setattr(service, "_trace", explode_nearest)

    created = service.create({"source": {"kind": "seed", "seed": 2}, "agents": [{"agent": "nearest"}, {"agent": "vroom_joint"}]})
    wait_for(lambda: finished(service, created["episode_id"]))
    lanes = service.status(created["episode_id"])["lanes"]

    assert (lanes["nearest"]["status"], lanes["nearest"]["error"]) == ("failed", "recorder exploded")
    assert "RuntimeError" in lanes["nearest"]["traceback"]
    assert lanes["vroom_joint"]["status"] == "finished"
    assert service.status(created["episode_id"])["status"] == "finished"


def test_a_recording_survives_a_restart_with_interrupted_lanes_cancelled(service, paths, monkeypatch):
    gate  = threading.Event()
    trace = service._trace
    monkeypatch.setattr(service, "_trace", lambda episode, lane: gate.wait(10) and trace(episode, lane))

    created = service.create({"source": {"kind": "seed", "seed": 4}, "agents": [{"agent": "greedy_insertion"}]})
    wait_for(lambda: service.status(created["episode_id"])["lanes"]["greedy_insertion"]["status"] == "running")

    status = build(paths).status(created["episode_id"])
    assert status["status"] == "cancelled"
    assert "restarted" in status["lanes"]["greedy_insertion"]["error"]

    gate.set()
    wait_for(lambda: finished(service, created["episode_id"]))


def test_malformed_requests_answer_400_and_unknown_ones_404(service, cpu_config, paths):
    scenario = ScenarioTemplates(Config().env).catalog()[0]["scenario"]
    bodies   = [
        {"source": {"kind": "seed", "seed": 1}, "agents": []},
        {"source": {"kind": "seed", "seed": 1}, "agents": [{"agent": "teacher"}]},
        {"source": {"kind": "seed", "seed": 1}, "agents": [{"agent": "model"}]},
        {"source": {"kind": "seed", "seed": 1}, "agents": [{"agent": "model", "run_name": "run_a", "greedy": "yes"}]},
        {"source": {"kind": "seed", "seed": 1}, "agents": [{"agent": "random"}, {"agent": "random"}]},
        {"source": {"kind": "seed", "seed": "1"}, "agents": [{"agent": "random"}]},
        {"source": {"kind": "replay"}, "agents": [{"agent": "random"}]},
        {"source": {"kind": "scenario", "scenario": {**scenario, "schema": "dynamic-v0"}}, "agents": [{"agent": "random"}]},
        {"source": {"kind": "scenario", "scenario": {**scenario, "jobs": []}}, "agents": [{"agent": "random"}]},
        {"source": {"kind": "scenario", "scenario": scenario, "name": 7}, "agents": [{"agent": "random"}]},
    ]

    for body in bodies:
        with pytest.raises(ApiError) as raised:
            service.create(body)
        assert raised.value.status == 400, body

    save_checkpoint(paths.run_dir("broken"), cpu_config)
    (paths.run_dir("broken") / "graph_ppo_policy.pt").write_bytes(b"truncated")

    for body, status in (({"source": {"kind": "seed", "seed": 1}, "agents": [{"agent": "model", "run_name": "nope"}]}, 404), ({"source": {"kind": "seed", "seed": 1}, "agents": [{"agent": "model", "run_name": "broken"}]}, 400), ({"source": {"kind": "evaluation", "run": "run_a", "report_seed": 9, "index": 0}, "agents": [{"agent": "random"}]}, 404)):
        with pytest.raises(ApiError) as raised:
            service.create(body)
        assert raised.value.status == status, body

    for call in (lambda: service.status("missing"), lambda: service.cancel("../x"), lambda: service.scenario("missing"), lambda: service.add_agents("missing", {"agents": [{"agent": "random"}]})):
        with pytest.raises(ApiError) as raised:
            call()
        assert raised.value.status == 404
