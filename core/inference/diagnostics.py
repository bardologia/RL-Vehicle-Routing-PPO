"""Statistics and findings over an assignment-v1 evaluation report: the paired comparison of two agents on the same scenarios and the fixed report rules."""

import math
from typing import Dict, List, Optional

import numpy as np
from scipy import stats


class PairedComparison:
    """Per-scenario difference of two agents' returns on the same scenarios, with a Student t 95% interval on its mean.

    A scenario counts as a win when the first agent's return is higher by more than `TIE`, a loss when it is lower by more than `TIE`, and a tie otherwise.
    """

    TIE        = 1e-9
    CONFIDENCE = 0.95

    def compare(self, mine: List[float], theirs: List[float]) -> Dict:
        """Return the paired statistics of `mine - theirs`.

        Args:
            mine   : Returns of the first agent, one per scenario.
            theirs : Returns of the second agent on the same scenarios, in the same order.

        Returns:
            {"mean", "sem", "low", "high", "n", "wins", "ties", "losses"}; low and high bound the 95% interval of the mean difference in reward units.

        Raises:
            ValueError : When the lists differ in length or hold fewer than two scenarios.
        """
        if len(mine) != len(theirs) or len(mine) < 2:
            raise ValueError(f"A paired interval needs two equally long lists of at least two scenarios, got {len(mine)} and {len(theirs)}")

        differences = np.asarray(mine, dtype=float) - np.asarray(theirs, dtype=float)
        count       = len(differences)
        mean        = float(differences.mean())
        sem         = float(differences.std(ddof=1) / math.sqrt(count))
        half        = float(stats.t.ppf(0.5 + self.CONFIDENCE / 2.0, count - 1)) * sem

        return {
            "mean"   : mean,
            "sem"    : sem,
            "low"    : mean - half,
            "high"   : mean + half,
            "n"      : count,
            "wins"   : int(np.sum(differences > self.TIE)),
            "ties"   : int(np.sum(np.abs(differences) <= self.TIE)),
            "losses" : int(np.sum(differences < -self.TIE)),
        }


class ReportFindings:
    """Fixed rules over an evaluation report; each finding carries a status PASS, WARN, FAIL or NO DATA.

    The rules are: the model must beat random with an interval above zero; the model against greedy insertion; the model's unassigned jobs against greedy insertion's; the sample size; the critic's explained variance on held-out decisions; the mean probability of the chosen vehicle; and a collapse of the picks onto one vehicle index.
    """

    MIN_EPISODES       = 30
    EXPLAINED_VARIANCE = 0.2
    CHOSEN_PROBABILITY = 0.5
    COLLAPSE_SHARE     = 0.9

    def _against_random(self, report: Dict) -> Dict:
        """The model must beat random: FAIL unless the paired interval of model minus random lies above zero."""
        paired = PairedComparison().compare(self._returns(report, "model"), self._returns(report, "random"))
        text   = f"Model minus random: {paired['mean']:+.3f} per scenario, 95% interval [{paired['low']:+.3f}, {paired['high']:+.3f}], {paired['wins']} wins and {paired['losses']} losses."
        status = "PASS" if paired["low"] > 0 else "FAIL"
        return self._finding("model_vs_random", status, "Model against random", text, "paired mean return difference", paired["mean"], 0.0, paired["n"])

    def _returns(self, report: Dict, agent: str) -> List[float]:
        """Return an agent's per-scenario returns in scenario order."""
        return [row["return"][agent] for row in report["scenarios"]]

    def _against_greedy(self, report: Dict) -> Dict:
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

    def _unassigned(self, report: Dict) -> Dict:
        """The model should not leave more jobs unassigned than greedy insertion on the same scenarios."""
        model  = report["agents"]["model"]["mean_unassigned"]
        greedy = report["agents"]["greedy_insertion"]["mean_unassigned"]
        status = "WARN" if model > greedy else "PASS"
        text   = f"Mean unassigned jobs per scenario: model {model:.3f}, greedy insertion {greedy:.3f}."
        return self._finding("unassigned", status, "Unassigned jobs against greedy insertion", text, "model mean unassigned", model, greedy, len(report["scenarios"]))

    def _sample_size(self, report: Dict) -> Dict:
        """Intervals are wide below `MIN_EPISODES` scenarios."""
        count  = len(report["scenarios"])
        status = "PASS" if count >= self.MIN_EPISODES else "WARN"
        return self._finding("sample_size", status, "Evaluation sample size", f"The report holds {count} scenarios; intervals are wide below {self.MIN_EPISODES}.", "scenarios", count, self.MIN_EPISODES, count)

    def _critic(self, report: Dict) -> Dict:
        """The critic should explain at least `EXPLAINED_VARIANCE` of the return still to come on held-out decisions."""
        model = report["model"]
        if model["explained_variance"] is None:
            return self._finding("critic", "NO DATA", "Critic on held-out decisions", "The returns to go do not vary, so explained variance is undefined.", count=model["decisions"])

        status = "PASS" if model["explained_variance"] >= self.EXPLAINED_VARIANCE else "WARN"
        text   = f"Explained variance {model['explained_variance']:.2f}, bias {model['value_bias']:+.3f} over {model['decisions']} decisions."
        return self._finding("critic", status, "Critic on held-out decisions", text, "explained variance", model["explained_variance"], self.EXPLAINED_VARIANCE, model["decisions"])

    def _confidence(self, report: Dict) -> Dict:
        """The policy should put at least `CHOSEN_PROBABILITY` on the vehicle it picks."""
        model  = report["model"]
        value  = model["mean_chosen_probability"]
        status = "PASS" if value >= self.CHOSEN_PROBABILITY else "WARN"
        return self._finding("confidence", status, "Confidence of the chosen vehicle", f"Mean probability of the chosen vehicle {value:.2f} over {model['decisions']} decisions.", "mean chosen probability", value, self.CHOSEN_PROBABILITY, model["decisions"])

    def _collapse(self, report: Dict) -> Dict:
        """FAIL when one vehicle index takes at least `COLLAPSE_SHARE` of the model's picks, a policy that ignores the state."""
        shares = report["model"]["vehicle_share"]
        index  = int(np.argmax(shares))
        status = "FAIL" if shares[index] >= self.COLLAPSE_SHARE else "PASS"
        text   = "Share of the model's picks per vehicle index: " + ", ".join(f"{position}: {share:.0%}" for position, share in enumerate(shares)) + "."
        return self._finding("collapse", status, "Picks spread over the fleet", text, "largest share of one vehicle index", shares[index], self.COLLAPSE_SHARE, report["model"]["decisions"])

    def _finding(self, identifier: str, status: str, title: str, text: str, metric: Optional[str] = None, value=None, threshold=None, count: Optional[int] = None) -> Dict:
        """Return one finding as a JSON-ready dict."""
        return {"id": identifier, "status": status, "title": title, "text": text, "metric": metric, "value": value, "threshold": threshold, "n": count}

    def evaluate(self, report: Dict) -> List[Dict]:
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
