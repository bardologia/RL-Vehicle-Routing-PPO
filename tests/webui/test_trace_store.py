"""Tests of the trace store: lane traces located through the episode service, and the refusals for missing traces and other schemas."""

import json

import pytest

from trace_store import TraceStore
from web_errors  import ApiError


class FixedLanes:
    """Episode service stand-in locating every lane trace under one directory."""

    def __init__(self, root):
        """Keeps the directory lane traces live in."""
        self.root = root

    def trace_path(self, episode_id, agent_key):
        """Returns the trace file of a lane."""
        return self.root / episode_id / f"{agent_key}.json"


def store(paths):
    """Returns a trace store over the temporary episode directory."""
    return TraceStore(FixedLanes(paths.episodes_dir))


def test_a_lane_trace_is_served_as_the_recorder_wrote_it(paths, evaluated_run):
    lane = paths.episodes_dir / "abc" / "greedy_insertion.json"
    lane.parent.mkdir(parents=True)
    lane.write_text((evaluated_run / "inference_seed2000000.json").read_text())
    trace = store(paths).lane("abc", "greedy_insertion")

    assert trace == json.loads(lane.read_text())
    assert trace["schema"] == "assignment-trace-v1"
    assert all(step["route"] is None or isinstance(step["route"]["geometry"], str) for step in trace["steps"])
    assert all(isinstance(route["geometry"], str) for route in trace["joint"]["routes"])


def test_missing_traces_answer_404_and_other_schemas_409(paths):
    lane = paths.episodes_dir / "abc" / "random.json"
    lane.parent.mkdir(parents=True)
    lane.write_text(json.dumps({"meta": {}, "frames": []}))

    for call, status in ((lambda: store(paths).lane("abc", "model"), 404), (lambda: store(paths).lane("abc", "random"), 409)):
        with pytest.raises(ApiError) as raised:
            call()
        assert raised.value.status == status
