"""Tests of the Lab templates and the Lab backend: every template is a valid assignment-v1 scenario inside the Sao Paulo area, every agent can play it, and sampling by seed matches the episode sampler."""

import pytest

from configuration      import Config
from core.inference     import AgentRoster, EpisodeRecorder
from core.shared        import Scenario, ScenarioSampler
from scenario_lab       import ScenarioLab
from scenario_templates import ScenarioTemplates


LON_BOUNDS = (-47.2, -46.0)
LAT_BOUNDS = (-24.2, -23.0)


def catalog():
    """Returns the templates under the default env section."""
    return ScenarioTemplates(Config().env).catalog()


def test_templates_have_unique_keys_and_their_texts():
    templates = catalog()
    keys      = [template["key"] for template in templates]

    assert len(keys) == len(set(keys)) == 5
    assert all(template["title"] and template["description"] and template["expected"] for template in templates)
    assert all(set(template) == {"key", "title", "description", "expected", "scenario"} for template in templates)


def test_every_template_is_a_valid_scenario_inside_the_area():
    for template in catalog():
        scenario = Scenario.from_dict(template["scenario"])
        points   = [scenario.depot] + [vehicle.start for vehicle in scenario.vehicles] + [job.location for job in scenario.jobs]

        assert scenario.to_dict() == template["scenario"]
        assert scenario.jobs and scenario.vehicles
        assert all(vehicle.capacity >= 1 for vehicle in scenario.vehicles)
        assert all(LON_BOUNDS[0] <= lon <= LON_BOUNDS[1] and LAT_BOUNDS[0] <= lat <= LAT_BOUNDS[1] for lon, lat in points)
        assert scenario.depot_service == Config().env.depot_service


@pytest.mark.parametrize("name", ["random", "nearest", "greedy_insertion", "vroom_joint"])
def test_every_rule_agent_plays_every_template(cpu_config, fake_vroom, name):
    recorder = EpisodeRecorder(cpu_config)

    for template in catalog():
        trace = recorder.record(AgentRoster().build(name), Scenario.from_dict(template["scenario"]), 0)
        assert len(trace["steps"]) == (0 if name == "vroom_joint" else len(template["scenario"]["jobs"]))


def test_the_blank_scenario_takes_the_centre_shift_and_depot_service_of_the_env_section():
    env               = Config().env
    env.center        = (-46.7, -23.6)
    env.shift_seconds = 7_200
    blank             = ScenarioTemplates(env).blank()

    assert (blank["vehicles"], blank["jobs"]) == ([], [])
    assert (blank["depot"], blank["shift_seconds"], blank["depot_service"]) == ([-46.7, -23.6], 7_200, env.depot_service)
    assert blank["schema"] == "assignment-scenario-v1"


def test_sampling_matches_the_episode_sampler():
    lab = ScenarioLab(Config())

    assert lab.sample(5) == {"seed": 5, "scenario": ScenarioSampler(Config().env).sample(5).to_dict()}
    assert lab.sample(5) != lab.sample(6)
    assert len(lab.list_templates()) == 5
