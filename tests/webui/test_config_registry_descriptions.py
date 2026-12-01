from __future__ import annotations

import sys

import pytest

from config_registry        import ConfigRegistry, config_registry_spec
from project_paths          import ProjectPaths
from script_config_resolver import ScriptConfigResolver


@pytest.fixture(scope="module")
def registry():
    return ConfigRegistry(ProjectPaths())


@pytest.fixture(scope="module")
def groups(registry):
    return registry.collect()


def _classes(groups):
    for group in groups:
        for cls in group["classes"]:
            yield group, cls


def test_collect_covers_every_configuration_module(groups):
    assert [group["module"] for group in groups] == list(config_registry_spec.section_order)


def test_every_section_class_and_field_is_described(groups):
    for group, cls in _classes(groups):
        assert group["desc"], f"section {group['module']} is missing a description"
        assert cls["desc"], f"{cls['module']}::{cls['name']} is missing a summary"
        for field in cls["fields"]:
            assert field["desc"], f"{cls['module']}::{cls['name']}.{field['name']} has no description"


def test_no_description_outlives_its_class_or_field(registry, groups):
    parsed = {f"{cls['module']}::{cls['name']}": {field["name"] for field in cls["fields"]} for _, cls in _classes(groups)}

    assert set(registry.descriptions["configs"]) == set(parsed)
    for key, entry in registry.descriptions["configs"].items():
        assert set(entry["fields"]) == parsed[key], key
    assert set(registry.descriptions["sections"]) == {group["module"] for group in groups}


def test_an_undescribed_field_raises(registry):
    cls = {"module": "reward", "name": "RewardConfig", "fields": [{"name": "brand_new_weight"}]}

    with pytest.raises(KeyError):
        registry._attach_descriptions(cls)


def test_every_resolved_leaf_gets_its_description(registry):
    leaves       = ScriptConfigResolver(ProjectPaths()).resolve("train", sys.executable)["leaves"]
    descriptions = registry.leaf_descriptions(leaves)

    assert set(descriptions) == {leaf["path"] for leaf in leaves}
    assert descriptions["training.workers"].startswith("Episodes played in lockstep")
    assert descriptions["reward.unassigned_penalty"].startswith("Reward subtracted when the current job does not fit")


def test_descriptions_are_plain_ascii_without_dashes(registry):
    texts = list(registry.descriptions["sections"].values())
    for entry in registry.descriptions["configs"].values():
        texts.append(entry["summary"])
        texts.extend(entry["fields"].values())

    for text in texts:
        assert text.isascii(), text
        assert "--" not in text, text
