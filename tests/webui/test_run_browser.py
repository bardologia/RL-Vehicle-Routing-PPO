"""Tests of the run browser over a run evaluated by the real pipeline: the run list with its progress and report KPIs, the run detail, the report as written, the schema refusal, and the fixed training-health charts."""

import json

import pytest

from checkpoint_catalog import CheckpointCatalog
from project_paths      import RunLayout
from results_browser    import RunBrowser
from web_errors         import ApiError


UPDATE_LINES = (
    "[2026-11-19 19:56:17] [INFO]   > Update 1/30: return -6.084, route hours 5.147, unassigned 0.47, entropy 1.000, KL 0.0002, value loss 1.6864, explained variance 0.022, epochs 10, rollout 19.5 s, update 9.2 s\n"
    "[2026-11-19 19:56:55] [INFO]   > Update 2/30: return -5.727, route hours 4.821, unassigned 0.45, entropy 0.992, KL 0.0076, value loss 0.9137, explained variance 0.345, epochs 10, rollout 27.8 s, update 10.3 s\n"
)


def browser(paths):
    """Returns a run browser over the temporary runs directory with a real checkpoint catalog."""
    layout = RunLayout(paths)
    return RunBrowser(paths, layout, CheckpointCatalog(layout))


def test_the_run_list_carries_checkpoint_progress_and_report_kpis(paths, evaluated_run):
    (evaluated_run / "training.log").write_text(UPDATE_LINES)
    paths.run_dir("bare").mkdir()

    runs = {run["name"]: run for run in browser(paths).list_runs()}
    run  = runs["run_a"]

    assert (run["has_checkpoint"], run["loadable"], run["update_index"], run["episode_index"]) == (True, True, 1, 64)
    assert run["progress"] == {"update": 2, "updates": 30, "return": -5.727, "route_hours": 4.821, "unassigned": 0.45, "entropy": 0.992, "complete": False}
    assert run["inference"] == [2_000_000]

    brief = run["reports"][0]
    assert (brief["seed"], brief["episodes"], brief["greedy"], brief["update_index"]) == (1_000_000, 4, True, 1)
    assert list(brief["agents"]) == ["model", "random", "nearest", "greedy_insertion", "vroom_joint"]
    assert sum(brief["findings"].values()) == 7

    assert (runs["bare"]["has_checkpoint"], runs["bare"]["progress"], runs["bare"]["reports"]) == (False, None, [])


def test_progress_reads_the_completion_marker(paths, evaluated_run):
    (evaluated_run / "training.log").write_text(UPDATE_LINES + "[2026-11-19 20:05:47] [INFO] >>> [TRAINING COMPLETE]\n")

    assert browser(paths).progress(evaluated_run)["complete"] is True


def test_the_report_is_served_as_written(paths, evaluated_run):
    report = browser(paths).report("run_a", 1_000_000)

    assert report == json.loads((evaluated_run / "evaluation_seed1000000.json").read_text())
    assert set(report) == {"schema", "meta", "agents", "model", "scenarios", "findings"}


def test_a_report_of_another_schema_is_refused(paths, evaluated_run):
    (evaluated_run / "evaluation_seed5.json").write_text(json.dumps({"meta": {"seed": 5}, "agents": {"model": {"mean_reward": 1.0}}}))

    with pytest.raises(ApiError) as raised:
        browser(paths).report("run_a", 5)

    assert raised.value.status == 409


def test_run_detail_lists_reports_inference_logs_and_files(paths, evaluated_run):
    (evaluated_run / "model_summary.md").write_text("| a | b |")
    (evaluated_run / "training.log").write_text("\x1b[32mgreen\x1b[0m line")

    detail = browser(paths).run_detail("run_a")

    assert (detail["reports"], detail["inference"], detail["loadable"]) == ([1_000_000], [2_000_000], True)
    assert detail["markdown"] == {"model_summary.md": "| a | b |"}
    assert detail["logs"] == [{"name": "training.log", "text": "green line"}]
    assert {entry["rel"] for entry in detail["files"]} == {"graph_ppo_policy.pt", "evaluation_seed1000000.json", "inference_seed2000000.json", "model_summary.md", "training.log"}


def test_unknown_runs_and_reports_answer_404(paths, evaluated_run):
    runs = browser(paths)

    for call in (lambda: runs.run_detail("nope"), lambda: runs.report("run_a", 7), lambda: runs.report("nope", 1_000_000), lambda: runs.run_curves("../etc"), lambda: runs.health("nope")):
        with pytest.raises(ApiError) as raised:
            call()
        assert raised.value.status == 404


def test_health_returns_the_fixed_charts_with_missing_tags_empty(paths, evaluated_run, monkeypatch):
    runs = browser(paths)
    monkeypatch.setattr(runs, "run_curves", lambda name: {"tags": {"rollout/return": {"steps": [0, 1], "values": [-6.0, -5.5]}, "ppo/seconds": {"steps": [0, 1], "values": [2.0, 2.1]}}})

    charts = {chart["key"]: chart for chart in runs.health("run_a")["charts"]}

    assert list(charts) == [chart["key"] for chart in RunBrowser.HEALTH]
    assert charts["return"]["series"] == [{"label": "return", "tag": "rollout/return", "steps": [0, 1], "values": [-6.0, -5.5]}]
    assert [series["label"] for series in charts["seconds"]["series"]] == ["update"]
    assert charts["entropy"]["series"] == []
    assert all(chart["unit"] and chart["title"] for chart in charts.values())
