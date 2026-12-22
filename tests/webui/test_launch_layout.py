from __future__ import annotations

import copy
import json
import sys

import pytest

from config_registry        import ConfigRegistry
from launch_layout          import LaunchLayout, LayoutError, launch_layout_spec
from project_paths          import ProjectPaths
from routers.dispatch       import HttpExchange
from routers.launch_routers import CatalogRouter
from script_config_resolver import ScriptConfigResolver

from tests.webui.conftest import FakeHandler

SCRIPTS = ("train", "evaluate", "infer")


@pytest.fixture(scope="module")
def paths():
    return ProjectPaths()


@pytest.fixture(scope="module")
def leaves(paths):
    resolved = ScriptConfigResolver(paths).resolve("train", sys.executable)
    assert resolved["ok"], resolved.get("error")
    return resolved["leaves"]


def _with_extra_field(leaves: list, section: str, name: str) -> list:
    extra = {**next(leaf for leaf in leaves if leaf["section"] == section), "path": f"{section}.{name}", "value": "1"}
    return copy.deepcopy(leaves) + [extra]


@pytest.mark.parametrize("key", SCRIPTS)
def test_every_entry_layout_builds_against_the_live_config(key, leaves):
    layout = LaunchLayout().build(key, leaves)

    assert layout["mode"] == "sections"
    assert layout["essentials"][0]["path"] == "io.run_name"
    assert all(section["panels"] for section in layout["sections"])


@pytest.mark.parametrize("key", SCRIPTS)
def test_a_new_field_in_a_shown_section_fails_until_a_layout_claims_it(key, leaves):
    with pytest.raises(LayoutError, match="leaves fields unclaimed: reward.brand_new_weight"):
        LaunchLayout().build(key, _with_extra_field(leaves, "reward", "brand_new_weight"))


def test_a_new_field_in_a_hidden_section_is_accepted(leaves):
    layout = LaunchLayout().build("evaluate", _with_extra_field(leaves, "lr", "brand_new_rate"))

    assert "lr" in layout["hidden_sections"]


def test_claiming_a_hidden_section_field_is_refused(leaves, monkeypatch):
    spec = copy.deepcopy(launch_layout_spec.layouts["evaluate"])
    spec["sections"][0]["panels"][0]["groups"].append({"title": "Stray", "fields": ["lr.lr_min"]})
    monkeypatch.setitem(launch_layout_spec.layouts, "evaluate", spec)

    with pytest.raises(LayoutError, match="claims fields of hidden sections: lr.lr_min"):
        LaunchLayout().build("evaluate", leaves)


def test_a_field_claimed_twice_and_an_unknown_field_are_both_reported(leaves, monkeypatch):
    spec = copy.deepcopy(launch_layout_spec.layouts["infer"])
    spec["sections"][0]["panels"][0]["groups"].append({"title": "Stray", "fields": ["inference.greedy", "inference.nope"]})
    monkeypatch.setitem(launch_layout_spec.layouts, "infer", spec)

    with pytest.raises(LayoutError) as caught:
        LaunchLayout().build("infer", leaves)

    assert "names unknown fields: inference.nope" in str(caught.value)
    assert "claims fields twice: inference.greedy" in str(caught.value)


def test_a_number_widget_without_bounds_is_refused(leaves, monkeypatch):
    spec                  = copy.deepcopy(launch_layout_spec.layouts["infer"])
    spec["essentials"][1] = {"path": "inference.seed", "widget": {"kind": "number", "presets": [1, 2]}}
    monkeypatch.setitem(launch_layout_spec.layouts, "infer", spec)

    with pytest.raises(LayoutError, match="number widget for inference.seed lacks min/max bounds"):
        LaunchLayout().build("infer", leaves)


@pytest.mark.parametrize("key", SCRIPTS)
def test_entries_that_load_a_checkpoint_require_the_run_name(key, leaves):
    widgets  = LaunchLayout().build(key, leaves)["widgets"]
    required = "io.run_name" in widgets and widgets["io.run_name"].get("required") is True

    assert required is (key in ("evaluate", "infer"))


def test_an_unknown_script_has_no_layout(leaves):
    with pytest.raises(LayoutError, match="no launch layout declared for nope"):
        LaunchLayout().build("nope", leaves)


class FixedLauncher:

    def preferred_interpreter(self, key: str = "") -> str:
        return sys.executable


def test_the_config_route_answers_the_layout_and_the_field_descriptions(paths):
    router   = CatalogRouter(paths, None, ScriptConfigResolver(paths), LaunchLayout(), ConfigRegistry(paths), FixedLauncher())
    handler  = FakeHandler("GET", "/api/scripts/evaluate/config")
    exchange = HttpExchange.of(handler)

    router.script_config(exchange, "evaluate")
    payload = handler.payload()

    assert handler.status == 200 and payload["ok"] is True
    assert payload["layout"]["widgets"]["evaluation.workers"]["kind"] == "number"
    assert set(payload["descriptions"]) == {leaf["path"] for leaf in payload["leaves"]}


def test_the_config_route_answers_a_layout_error_as_a_failed_result(paths, monkeypatch):
    spec = copy.deepcopy(launch_layout_spec.layouts["infer"])
    spec["essentials"].append("inference.nope")
    monkeypatch.setitem(launch_layout_spec.layouts, "infer", spec)

    router   = CatalogRouter(paths, None, ScriptConfigResolver(paths), LaunchLayout(), ConfigRegistry(paths), FixedLauncher())
    handler  = FakeHandler("GET", "/api/scripts/infer/config")
    router.script_config(HttpExchange.of(handler), "infer")

    assert handler.status == 400
    assert "inference.nope" in json.loads(handler.wfile.getvalue())["error"]
