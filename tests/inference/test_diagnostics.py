import pytest

from core.inference import PairedComparison, ReportFindings


def report(model, random, greedy, explained_variance=0.6, vehicle_share=(0.5, 0.5), chosen=0.8):
    scenarios = [{"return": {"model": mine, "random": theirs, "greedy_insertion": base}} for mine, theirs, base in zip(model, random, greedy)]
    paired    = PairedComparison().compare(model, greedy)
    agents    = {
        "model"            : {"paired": paired, "mean_unassigned": 0.1},
        "greedy_insertion" : {"paired": None, "mean_unassigned": 0.2},
    }
    decisions = {"decisions": 10 * len(model), "mean_chosen_probability": chosen, "explained_variance": explained_variance, "value_bias": 0.05, "vehicle_share": list(vehicle_share)}
    return {"agents": agents, "model": decisions, "scenarios": scenarios}


def statuses(findings):
    return {finding["id"]: finding["status"] for finding in findings}


def test_paired_comparison_uses_the_student_t_interval():
    paired = PairedComparison().compare([1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 0.0, 0.0])

    assert paired["mean"] == pytest.approx(2.5)
    assert paired["sem"] == pytest.approx(0.6454972, rel=1e-6)
    assert paired["high"] - paired["mean"] == pytest.approx(3.1824463 * 0.6454972, rel=1e-6)
    assert (paired["n"], paired["wins"], paired["ties"], paired["losses"]) == (4, 4, 0, 0)


def test_paired_comparison_counts_ties_and_losses():
    paired = PairedComparison().compare([1.0, 1.0, 0.0], [1.0, 2.0, -1.0])

    assert (paired["wins"], paired["ties"], paired["losses"]) == (1, 1, 1)


def test_paired_comparison_refuses_unequal_or_single_scenario_lists():
    with pytest.raises(ValueError):
        PairedComparison().compare([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        PairedComparison().compare([1.0], [1.0])


def test_findings_pass_for_a_model_that_beats_both_references():
    model  = [-3.0 + 0.01 * index for index in range(40)]
    found  = statuses(ReportFindings().evaluate(report(model, [value - 1.5 for value in model], [value - 0.3 + 0.001 * (index % 3) for index, value in enumerate(model)])))

    assert found == {"model_vs_random": "PASS", "model_vs_greedy": "PASS", "unassigned": "PASS", "sample_size": "PASS", "critic": "PASS", "confidence": "PASS", "collapse": "PASS"}


def test_findings_flag_a_model_no_better_than_random_and_collapsed_onto_one_vehicle():
    model = [-5.0, -4.0, -6.0, -5.5]
    found = statuses(ReportFindings().evaluate(report(model, [-4.5, -4.5, -5.0, -6.0], [-4.0, -3.5, -4.5, -4.0], explained_variance=None, vehicle_share=(0.95, 0.05), chosen=0.3)))

    assert found["model_vs_random"] == "FAIL"
    assert found["model_vs_greedy"] == "WARN"
    assert found["sample_size"] == "WARN"
    assert found["critic"] == "NO DATA"
    assert found["confidence"] == "WARN"
    assert found["collapse"] == "FAIL"


def test_every_finding_carries_the_same_fields():
    findings = ReportFindings().evaluate(report([-3.0, -2.0, -4.0], [-5.0, -4.0, -6.0], [-3.1, -2.2, -4.0]))

    assert len(findings) == 7
    assert all(set(finding) == {"id", "status", "title", "text", "metric", "value", "threshold", "n"} for finding in findings)
