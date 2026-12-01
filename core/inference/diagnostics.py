"""Statistics and findings over an assignment-v1 evaluation report: the paired comparison of two agents on the same scenarios and the fixed report rules."""

import math
from collections.abc import Mapping, Sequence
from dataclasses     import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class PairedComparisonSpec:
    """Statistical thresholds of the paired Student t comparison.

    Attributes:
        tie_tolerance : Absolute return difference at or below which two agents tie.
        confidence    : Two-sided confidence level for the Student t interval.
        min_scenarios : Minimum number of paired scenarios required for an interval.
    """

    tie_tolerance : float = 1e-9
    confidence    : float = 0.95
    min_scenarios : int   = 2


@dataclass(frozen=True)
class FindingsThresholds:
    """Rule thresholds applied to an evaluation report by `ReportFindings`.

    Attributes:
        min_episodes       : Minimum scenario count for narrow confidence intervals.
        explained_variance : Minimum held-out critic explained variance for PASS.
        chosen_probability : Minimum mean chosen-vehicle probability for PASS.
        collapse_share     : Single-vehicle pick share at or above which policy collapse fails.
    """

    min_episodes       : int   = 30
    explained_variance : float = 0.2
    chosen_probability : float = 0.5
    collapse_share     : float = 0.9


class PairedComparison:
    """Per-scenario difference of two agents' returns on the same scenarios, with a Student t 95% interval on its mean.

    A scenario counts as a win when the first agent's return is higher by more than `spec.tie_tolerance`, a loss when it is lower by more than `spec.tie_tolerance`, and a tie otherwise.
    """

    def __init__(self, spec: PairedComparisonSpec = PairedComparisonSpec()) -> None:
        """Keep the comparison tolerance and confidence level."""
        self.spec = spec

    def compare(self, mine: Sequence[float], theirs: Sequence[float]) -> dict[str, float | int]:
        """Return the paired statistics of `mine - theirs`.

        Args:
            mine   : Returns of the first agent, one per scenario.
            theirs : Returns of the second agent on the same scenarios, in the same order.

        Returns:
            {"mean", "sem", "low", "high", "n", "wins", "ties", "losses"}; low and high bound the 95% interval of the mean difference in reward units.

        Raises:
            ValueError : When the lists differ in length or hold fewer than two scenarios.
        """
        if len(mine) != len(theirs) or len(mine) < self.spec.min_scenarios:
            raise ValueError(f"A paired interval needs two equally long lists of at least two scenarios, got {len(mine)} and {len(theirs)}")

        differences = np.asarray(mine, dtype=float) - np.asarray(theirs, dtype=float)
        count       = len(differences)
        mean        = float(differences.mean())
        sem         = float(differences.std(ddof=1) / math.sqrt(count))
        half        = float(stats.t.ppf(0.5 + self.spec.confidence / 2.0, count - 1)) * sem

        return {
            "mean"   : mean,
            "sem"    : sem,
            "low"    : mean - half,
            "high"   : mean + half,
            "n"      : count,
            "wins"   : int(np.sum(differences > self.spec.tie_tolerance)),
            "ties"   : int(np.sum(np.abs(differences) <= self.spec.tie_tolerance)),
            "losses" : int(np.sum(differences < -self.spec.tie_tolerance)),
        }


class ReportFindings:
    """Fixed rules over an evaluation report; each finding carries a status PASS, WARN, FAIL or NO DATA.

    The rules are: the model must beat random with an interval above zero; the model against greedy insertion; the model's unassigned jobs against greedy insertion's; the sample size; the critic's explained variance on held-out decisions; the mean probability of the chosen vehicle; and a collapse of the picks onto one vehicle index.
    """

    def __init__(self, thresholds: FindingsThresholds = FindingsThresholds()) -> None:
        """Keep the diagnostic rule thresholds."""
        self.thresholds = thresholds

    def _against_random(self, report: Mapping[str, object]) -> dict[str, object]:
        """The model must beat random: FAIL unless the paired interval of model minus random lies above zero."""
        paired = PairedComparison().compare(self._returns(report, "model"), self._returns(report, "random"))
        text   = f"Model minus random: {paired['mean']:+.3f} per scenario, 95% interval [{paired['low']:+.3f}, {paired['high']:+.3f}], {paired['wins']} wins and {paired['losses']} losses."
        status = "PASS" if paired["low"] > 0 else "FAIL"
        return self._finding("model_vs_random", status, "Model against random", text, "paired mean return difference", paired["mean"], 0.0, int(paired["n"]))

    def _returns(self, report: Mapping[str, object], agent: str) -> list[float]:
        """Return an agent's per-scenario returns in scenario order."""
        return [row["return"][agent] for row in report["scenarios"]]

    def _against_greedy(self, report: Mapping[str, object]) -> dict[str, object]:
        """The model against greedy insertion: PASS when the paired interval lies above zero, WARN when it lies below or contains zero."""
        paired = report["agents"]["model"]["paired"]
        bounds = f"{paired['mean']:+.3f} per scenario, 95% interval [{paired['low']:+.3f}, {paired['high']:+.3f}], {paired['wins']} wins, {paired['ties']} ties and {paired['losses']} losses"

        if paired["low"] > 0:
            status, text = "PASS", f"The model beats greedy insertion: {bounds}."
        elif paired["high"] < 0:
            status, text = "WARN", f"The model is below greedy insertion: {bounds}."
        else:
            status, text = "WARN", f"Not separable at n = {paired['n']}: {bounds}."

        return self._finding("model_vs_greedy", status, "Model against greedy insertion", text, "paired mean return difference", paired["mean"], 0.0, paired["n"])

    def _unassigned(self, report: Mapping[str, object]) -> dict[str, object]:
        """The model should not leave more jobs unassigned than greedy insertion on the same scenarios."""
        model  = report["agents"]["model"]["mean_unassigned"]
        greedy = report["agents"]["greedy_insertion"]["mean_unassigned"]
        status = "WARN" if model > greedy else "PASS"
        text   = f"Mean unassigned jobs per scenario: model {model:.3f}, greedy insertion {greedy:.3f}."
        return self._finding("unassigned", status, "Unassigned jobs against greedy insertion", text, "model mean unassigned", model, greedy, len(report["scenarios"]))

    def _sample_size(self, report: Mapping[str, object]) -> dict[str, object]:
        """Intervals are wide below `thresholds.min_episodes` scenarios."""
        count  = len(report["scenarios"])
        status = "PASS" if count >= self.thresholds.min_episodes else "WARN"
        return self._finding("sample_size", status, "Evaluation sample size", f"The report holds {count} scenarios; intervals are wide below {self.thresholds.min_episodes}.", "scenarios", count, self.thresholds.min_episodes, count)

    def _critic(self, report: Mapping[str, object]) -> dict[str, object]:
        """The critic should explain at least `thresholds.explained_variance` of the return still to come on held-out decisions."""
        model = report["model"]
        if model["explained_variance"] is None:
            return self._finding("critic", "NO DATA", "Critic on held-out decisions", "The returns to go do not vary, so explained variance is undefined.", count=model["decisions"])

        status = "PASS" if model["explained_variance"] >= self.thresholds.explained_variance else "WARN"
        text   = f"Explained variance {model['explained_variance']:.2f}, bias {model['value_bias']:+.3f} over {model['decisions']} decisions."
        return self._finding("critic", status, "Critic on held-out decisions", text, "explained variance", model["explained_variance"], self.thresholds.explained_variance, model["decisions"])

    def _confidence(self, report: Mapping[str, object]) -> dict[str, object]:
        """The policy should put at least `thresholds.chosen_probability` on the vehicle it picks."""
        model  = report["model"]
        value  = model["mean_chosen_probability"]
        status = "PASS" if value >= self.thresholds.chosen_probability else "WARN"
        return self._finding("confidence", status, "Confidence of the chosen vehicle", f"Mean probability of the chosen vehicle {value:.2f} over {model['decisions']} decisions.", "mean chosen probability", value, self.thresholds.chosen_probability, model["decisions"])

    def _collapse(self, report: Mapping[str, object]) -> dict[str, object]:
        """FAIL when one vehicle index takes at least `thresholds.collapse_share` of the model's picks, a policy that ignores the state."""
        shares = report["model"]["vehicle_share"]
        index  = int(np.argmax(shares))
        status = "FAIL" if shares[index] >= self.thresholds.collapse_share else "PASS"
        text   = "Share of the model's picks per vehicle index: " + ", ".join(f"{position}: {share:.0%}" for position, share in enumerate(shares)) + "."
        return self._finding("collapse", status, "Picks spread over the fleet", text, "largest share of one vehicle index", shares[index], self.thresholds.collapse_share, report["model"]["decisions"])

    def _finding(self, identifier: str, status: str, title: str, text: str, metric: str | None = None, value: float | int | None = None, threshold: float | int | None = None, count: int | None = None) -> dict[str, object]:
        """Return one finding as a JSON-ready dict."""
        return {"id": identifier, "status": status, "title": title, "text": text, "metric": metric, "value": value, "threshold": threshold, "n": count}

    def evaluate(self, report: Mapping[str, object]) -> list[dict[str, object]]:
        """Return the findings of an evaluation report.

        Args:
            report : Report dict with "agents", "model" and "scenarios" as EvaluationReport builds it.

        Returns:
            List of {"id", "status", "title", "text", "metric", "value", "threshold", "n"}, one per rule in a fixed order.
        """
        return [
            self._against_random(report),
            self._against_greedy(report),
            self._unassigned(report),
            self._sample_size(report),
            self._critic(report),
            self._confidence(report),
            self._collapse(report),
        ]
