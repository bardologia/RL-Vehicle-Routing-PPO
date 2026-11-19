"""Tests of the run findings: the report's findings passed through with evidence links, the single NO DATA finding without a report, and the checkpoint and training-curve rules the console adds."""

import os

import pytest

from checkpoint_catalog import CheckpointCatalog
from findings           import RunFindings
from project_paths      import RunLayout
from results_browser    import RunBrowser
from web_errors         import ApiError
from tests.webui.conftest import save_checkpoint


def evaluate(paths, name, curves=None, seed=None):
    """Returns the findings of a run keyed by id, with the given training curves standing in for TensorBoard."""
    layout          = RunLayout(paths)
    runs            = RunBrowser(paths, layout, CheckpointCatalog(layout))
    runs.run_curves = lambda run_name: {"tags": curves or {}}

    return {finding["id"]: finding for finding in RunFindings(runs, runs.catalog).findings(name, seed)}


def series(values):
    """Returns a curve with one point per update."""
    return {"steps": list(range(len(values))), "values": list(values)}


def test_the_report_findings_come_first_in_order_with_evidence(paths, evaluated_run):
    curves   = {"rollout/return": series([-6.0] * 10 + [-4.0] * 10), "ppo/explained_variance": series([0.1] * 10 + [0.8] * 10)}
    findings = evaluate(paths, "run_a", curves)

    assert list(findings) == ["model_vs_random", "model_vs_greedy", "unassigned", "sample_size", "critic", "confidence", "collapse", "checkpoint", "training_return", "training_critic"]
    assert all(set(finding) == {"id", "status", "title", "text", "metric", "value", "threshold", "n", "needs", "evidence"} for finding in findings.values())
    assert findings["sample_size"]["status"] == "WARN"
    assert findings["model_vs_greedy"]["evidence"] == [{"label": "Evaluation report", "hash": "#/diagnose/run_a/1000000"}]
    assert (findings["checkpoint"]["status"], findings["training_return"]["status"], findings["training_critic"]["status"]) == ("PASS", "PASS", "PASS")
    assert findings["training_return"]["value"] == pytest.approx(2.0)


def test_without_a_seed_the_findings_follow_the_newest_report(paths, evaluated_run):
    older = evaluated_run / "evaluation_seed1000000.json"
    newer = evaluated_run / "evaluation_seed5.json"
    newer.write_text(older.read_text())
    os.utime(older, (1_000, 1_000))
    os.utime(newer, (2_000, 2_000))

    assert RunLayout(paths).report_seeds(evaluated_run) == [5, 1_000_000]
    assert evaluate(paths, "run_a")["model_vs_greedy"]["evidence"] == [{"label": "Evaluation report", "hash": "#/diagnose/run_a/5"}]


def test_a_run_without_a_report_gets_one_no_data_finding(paths, cpu_config):
    save_checkpoint(paths.run_dir("fresh"), cpu_config)

    findings = evaluate(paths, "fresh")

    assert list(findings) == ["evaluation", "checkpoint", "training_return", "training_critic"]
    assert (findings["evaluation"]["status"], findings["evaluation"]["needs"]) == ("NO DATA", "report")
    assert findings["evaluation"]["evidence"] == [{"label": "Evaluate", "hash": "#/launch/evaluate?io.run_name=fresh"}]
    assert [findings[key]["needs"] for key in ("training_return", "training_critic")] == ["curves", "curves"]


def test_the_checkpoint_rule_fails_without_a_loadable_checkpoint_and_warns_on_a_stale_report(paths, evaluated_run):
    report = evaluated_run / "evaluation_seed1000000.json"
    os.utime(report, (report.stat().st_mtime - 100, report.stat().st_mtime - 100))
    assert evaluate(paths, "run_a")["checkpoint"]["status"] == "WARN"

    (evaluated_run / "graph_ppo_policy.pt").write_bytes(b"not a checkpoint")
    broken = evaluate(paths, "run_a")["checkpoint"]
    assert broken["status"] == "FAIL" and "does not load" in broken["text"]

    (evaluated_run / "graph_ppo_policy.pt").unlink()
    assert evaluate(paths, "run_a")["checkpoint"]["text"] == "The run holds no checkpoint."


def test_the_training_rules_warn_on_a_flat_return_and_a_weak_critic(paths, evaluated_run):
    findings = evaluate(paths, "run_a", {"rollout/return": series([-5.0] * 20), "ppo/explained_variance": series([0.6] * 18 + [0.1, 0.1])})

    assert findings["training_return"]["status"] == "WARN"
    assert findings["training_critic"]["status"] == "WARN"
    assert findings["training_critic"]["value"] == pytest.approx(0.1)


def test_an_unknown_run_or_report_answers_404(paths, evaluated_run):
    for name, seed in (("nope", None), ("run_a", 7)):
        with pytest.raises(ApiError) as raised:
            evaluate(paths, name, seed=seed)
        assert raised.value.status == 404
