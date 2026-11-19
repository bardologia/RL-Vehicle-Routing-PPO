import json
import os

import numpy as np
import pytest
import torch

from core.inference import AgentRoster, EvaluationPipeline, EvaluationReport
from tools.logger import NullLogger


def evaluate(cpu_config, tmp_path):
    return EvaluationPipeline(cpu_config, repo_root=tmp_path, logger=NullLogger()).run()


def test_pipeline_writes_the_report_of_every_agent(cpu_config, tmp_path, trained_run):
    report = evaluate(cpu_config, tmp_path)
    path   = trained_run / f"evaluation_seed{cpu_config.evaluation.seed}.json"

    assert json.loads(path.read_text()) == json.loads(json.dumps(report))
    assert report["schema"] == "assignment-evaluation-v1"
    assert report["meta"]["task"] == "assignment-v1"
    assert (report["meta"]["episode_index"], report["meta"]["update_index"]) == (64, 1)
    assert report["meta"]["training_seeds"] == [42, 42 + 64]
    assert list(report["agents"]) == list(AgentRoster.NAMES)
    assert [row["seed"] for row in report["scenarios"]] == [1_000_000, 1_000_001, 1_000_002, 1_000_003]
    assert [finding["id"] for finding in report["findings"]] == ["model_vs_random", "model_vs_greedy", "unassigned", "sample_size", "critic", "confidence", "collapse"]


def test_every_return_is_minus_route_hours_minus_the_unassigned_penalty(cpu_config, tmp_path, trained_run):
    report = evaluate(cpu_config, tmp_path)

    for row in report["scenarios"]:
        for name in AgentRoster.NAMES:
            assert row["return"][name] == pytest.approx(-row["route_hours"][name] - 2.0 * row["unassigned"][name])
        assert row["gap_pct"]["vroom_joint"] == 0.0
        assert 4 <= row["jobs"] <= 8 and 2 <= row["vehicles"] <= 4


def test_agent_table_aggregates_the_scenario_rows(cpu_config, tmp_path, trained_run):
    report = evaluate(cpu_config, tmp_path)
    rows   = report["scenarios"]

    for name, line in report["agents"].items():
        assert line["episodes"] == 4
        assert line["mean_return"] == pytest.approx(np.mean([row["return"][name] for row in rows]))
        assert line["mean_route_hours"] == pytest.approx(np.mean([row["route_hours"][name] for row in rows]))
        assert line["mean_unassigned"] == pytest.approx(np.mean([row["unassigned"][name] for row in rows]))
        assert line["mean_gap_pct"] == pytest.approx(np.mean([row["gap_pct"][name] for row in rows]))

    assert report["agents"]["greedy_insertion"]["paired"] is None
    assert report["agents"]["model"]["paired"]["mean"] == pytest.approx(np.mean([row["return"]["model"] - row["return"]["greedy_insertion"] for row in rows]))


def test_model_decision_statistics_cover_every_model_step(cpu_config, tmp_path, trained_run):
    report = evaluate(cpu_config, tmp_path)
    model  = report["model"]

    assert model["decisions"] == sum(row["jobs"] for row in report["scenarios"])
    assert sum(model["vehicle_share"]) == pytest.approx(1.0)
    assert 0.0 < model["mean_chosen_probability"] <= 1.0


def test_rows_do_not_depend_on_the_worker_count(cpu_config, tmp_path, trained_run):
    cpu_config.evaluation.workers = 1
    serial = evaluate(cpu_config, tmp_path)["scenarios"]

    cpu_config.evaluation.workers = 3
    parallel = evaluate(cpu_config, tmp_path)["scenarios"]

    assert serial == parallel


def test_sampled_model_picks_are_reproducible(cpu_config, tmp_path, trained_run):
    cpu_config.evaluation.greedy = False
    first  = evaluate(cpu_config, tmp_path)["scenarios"]
    second = evaluate(cpu_config, tmp_path)["scenarios"]

    assert first == second


def test_an_evaluation_band_inside_the_training_seeds_is_refused(cpu_config, tmp_path, trained_run):
    cpu_config.evaluation.seed = cpu_config.env.scenario_seed + 10

    with pytest.raises(ValueError, match="overlap the training seeds"):
        evaluate(cpu_config, tmp_path)


def test_the_training_band_comes_from_the_checkpoint_not_the_evaluation_config(cpu_config, tmp_path, trained_run):
    cpu_config.env.scenario_seed   = 999_990
    cpu_config.evaluation.seed     = 42 + 60
    cpu_config.evaluation.episodes = 2

    with pytest.raises(ValueError, match=r"overlap the training seeds \[42, 106\)"):
        evaluate(cpu_config, tmp_path)


def test_seeds_after_the_episodes_the_checkpoint_played_are_held_out(cpu_config, tmp_path, trained_run):
    cpu_config.evaluation.seed = 42 + 64
    report                     = evaluate(cpu_config, tmp_path)

    assert report["meta"]["training_seeds"] == [42, 106]
    assert report["scenarios"][0]["seed"] == 106


def test_a_single_scenario_is_refused(cpu_config, tmp_path, trained_run):
    cpu_config.evaluation.episodes = 1

    with pytest.raises(ValueError, match="at least two scenarios"):
        evaluate(cpu_config, tmp_path)


def test_a_checkpoint_without_the_task_marker_is_refused(cpu_config, tmp_path, trained_run):
    checkpoint = torch.load(os.path.join(trained_run, cpu_config.io.checkpoint_filename), weights_only=False)
    del checkpoint["training_state"]["task"]
    torch.save(checkpoint, os.path.join(trained_run, cpu_config.io.checkpoint_filename))

    with pytest.raises(ValueError, match="not an assignment-v1 checkpoint"):
        evaluate(cpu_config, tmp_path)


def test_returns_to_go_follow_the_discount():
    assert EvaluationReport(AgentRoster.NAMES, 1.0)._returns_to_go([-1.0, -2.0, -3.0]).tolist() == [-6.0, -5.0, -3.0]
    assert EvaluationReport(AgentRoster.NAMES, 0.5)._returns_to_go([-1.0, -2.0, -4.0]).tolist() == [-3.0, -4.0, -4.0]
