"""Tests of the saved Lab scenarios: the round trip through the store, replacement, and the refusals of bad names, bad scenarios and unknown names."""

import pytest

from scenario_store import ScenarioStore
from web_errors     import ApiError
from tests.conftest import make_scenario


def body(num_jobs=3):
    """Returns a request body holding an assignment-v1 scenario."""
    return {"scenario": make_scenario(num_jobs=num_jobs, num_vehicles=2).to_dict()}


def test_put_get_list_delete_round_trip(paths):
    store = ScenarioStore(paths.scenarios_dir)

    assert store.list() == []
    assert store.put("first_case", body()) == {"ok": True}

    saved = store.get("first_case")
    assert saved == {"name": "first_case", "scenario": body()["scenario"]}
    assert [(entry["name"], entry["jobs"], entry["vehicles"]) for entry in store.list()] == [("first_case", 3, 2)]

    assert store.delete("first_case") == {"ok": True}
    assert store.list() == []


def test_put_replaces_an_existing_scenario(paths):
    store = ScenarioStore(paths.scenarios_dir)
    store.put("case", body(3))
    store.put("case", body(1))

    assert len(store.get("case")["scenario"]["jobs"]) == 1


def test_bad_names_and_scenarios_answer_400(paths):
    store = ScenarioStore(paths.scenarios_dir)

    for name in ("../escape", "has space", "", "x" * 49):
        with pytest.raises(ApiError) as raised:
            store.put(name, body())
        assert raised.value.status == 400

    renumbered = body()
    renumbered["scenario"]["jobs"][0]["id"] = 9

    for broken in ({}, {"scenario": {**body()["scenario"], "schema": "dynamic-v0"}}, {"scenario": {**body()["scenario"], "depot": None}}, renumbered):
        with pytest.raises(ApiError) as raised:
            store.put("case", broken)
        assert raised.value.status == 400


def test_unknown_scenario_answers_404(paths):
    store = ScenarioStore(paths.scenarios_dir)

    for call in (store.get, store.delete):
        with pytest.raises(ApiError) as raised:
            call("missing")
        assert raised.value.status == 404
