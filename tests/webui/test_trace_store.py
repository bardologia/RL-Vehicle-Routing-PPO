"""Tests of the trace store: inference traces served as main/infer.py wrote them, lane traces located through the episode service, and the refusals for missing traces and other schemas."""

import json

import pytest

from project_paths import RunLayout
from trace_store   import TraceStore
from web_errors    import ApiError


class FixedLanes:
    """Episode service stand-in locating every lane trace under one directory."""

    def __init__(self, root):
        """Keeps the directory lane traces live in."""
        self.root = root

    def trace_path(self, episode_id, agent_key):
        """Returns the trace file of a lane."""
        return self.root / episode_id / f"{agent_key}.json"


def store(paths):
    """Returns a trace store over the temporary runs and episode directories."""
    return TraceStore(RunLayout(paths), FixedLanes(paths.episodes_dir))


def test_the_inference_trace_is_served_as_written(paths, evaluated_run):
    trace = store(paths).inference("run_a", 2_000_000)

    assert trace == json.loads((evaluated_run / "inference_seed2000000.json").read_text())
    assert trace["schema"] == "assignment-trace-v1"
    assert trace["agent"] == "model"
    assert all(step["route"] is None or isinstance(step["route"]["geometry"], str) for step in trace["steps"])
    assert all(isinstance(route["geometry"], str) for route in trace["joint"]["routes"])


def test_a_lane_trace_is_read_from_the_path_the_service_gives(paths, evaluated_run):
    lane = paths.episodes_dir / "abc" / "greedy_insertion.json"
    lane.parent.mkdir(parents=True)
    lane.write_text((evaluated_run / "inference_seed2000000.json").read_text())

    assert store(paths).lane("abc", "greedy_insertion")["seed"] == 2_000_000


def test_missing_traces_answer_404_and_other_schemas_409(paths, evaluated_run):
    (evaluated_run / "inference_seed5.json").write_text(json.dumps({"meta": {}, "frames": []}))

    for call, status in ((lambda: store(paths).inference("run_a", 7), 404), (lambda: store(paths).inference("nope", 2_000_000), 404), (lambda: store(paths).lane("abc", "model"), 404), (lambda: store(paths).inference("run_a", 5), 409)):
        with pytest.raises(ApiError) as raised:
            call()
        assert raised.value.status == status
