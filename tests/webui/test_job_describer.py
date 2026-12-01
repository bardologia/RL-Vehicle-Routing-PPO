from __future__ import annotations

import pytest

from job_describer import JobDescriber


class StubResolver:

    def __init__(self, leaves: dict) -> None:
        self.leaves = leaves

    def resolve(self, key: str, interpreter: str) -> dict:
        return {"ok": True, "leaves": [{"path": path, "value": value} for path, value in self.leaves.items()]}


class StubPaths:

    def has_script(self, key: str) -> bool:
        return key in ("train", "evaluate", "infer")


DEFAULTS = {
    "io.run_name"                  : "",
    "io.resume_from_run"           : "",
    "training.num_updates"         : "80",
    "training.episodes_per_update" : "64",
    "evaluation.episodes"          : "200",
    "evaluation.seed"              : "1000000",
    "evaluation.greedy"            : "True",
    "inference.seed"               : "2000000",
    "inference.greedy"             : "True",
}


@pytest.fixture
def describer():
    return JobDescriber(StubPaths(), StubResolver(DEFAULTS))


def test_a_train_launch_names_where_it_starts(describer):
    assert describer.describe("train", "py", {"io.run_name": "simp_ppo"}) == "from scratch · simp_ppo · updates 80 · episodes/update 64"
    assert describer.describe("train", "py", {"io.resume_from_run": "simp_ppo"}).startswith("resume simp_ppo · updates 80")


def test_each_script_surfaces_its_own_fields(describer):
    assert describer.describe("evaluate", "py", {"io.run_name": "simp_ppo"}) == "run simp_ppo · episodes 200 · seed 1000000"
    assert describer.describe("evaluate", "py", {"io.run_name": "simp_ppo", "evaluation.greedy": "False"}).endswith("seed 1000000 · sampled")
    assert describer.describe("infer", "py", {"io.run_name": "simp_ppo", "inference.greedy": "False"}) == "run simp_ppo · seed 2000000 · sampled"


def test_overrides_no_spec_covers_trail_as_capped_extras(describer):
    overrides = {"training.device": "cpu", "env.radius": "10.0", "reward.unassigned_penalty": "3.0", "ppo.gamma": "0.9", "lr.lr_min": "1e-6"}

    text = describer.describe("infer", "py", overrides)

    assert text.endswith("training.device=cpu · env.radius=10.0 · reward.unassigned_penalty=3.0 · +2 more overrides")


def test_an_unknown_script_is_described_from_its_overrides(describer):
    assert describer.describe("adopted_tool", "py", {"x.y": "1"}) == "x.y=1"
