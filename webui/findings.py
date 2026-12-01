"""Run findings of the assignment task: the rules main/evaluate.py wrote into the evaluation report, plus the checkpoint and training-curve rules only the console can judge."""

from collections.abc import Mapping, Sequence
from dataclasses     import dataclass

from checkpoint_catalog import CheckpointCatalog
from results_browser    import RunBrowser
from web_errors         import ApiError


@dataclass(frozen=True)
class FindingsConfig:
    """Thresholds, status labels and TensorBoard tags used by console run findings.

    Attributes:
        explained_variance_min : Minimum acceptable critic explained variance over the last tenth of updates.
        tenth_divisor          : Fraction divisor used to compute first-tenth and last-tenth window widths.
        min_return_points      : Minimum scalar points required to judge rollout return trend.
        return_tag             : TensorBoard scalar tag for rollout return.
        explained_variance_tag : TensorBoard scalar tag for critic explained variance.
        not_found_status       : HTTP status code raised for an unknown run.
        status_pass            : Status label for a passing rule.
        status_warn            : Status label for a warning rule.
        status_fail            : Status label for a failing rule.
        status_no_data         : Status label when required inputs are absent.
    """

    explained_variance_min : float = 0.2
    tenth_divisor          : int   = 10
    min_return_points      : int   = 2
    return_tag             : str   = "rollout/return"
    explained_variance_tag : str   = "ppo/explained_variance"
    not_found_status       : int   = 404
    status_pass            : str   = "PASS"
    status_warn            : str   = "WARN"
    status_fail            : str   = "FAIL"
    status_no_data         : str   = "NO DATA"


class RunFindings:
    """Collects the findings of one run and report seed, each with links to the view that shows its evidence.

    The report rules (model against random and greedy insertion, unassigned jobs, sample size, critic, confidence, collapse) come from the report as written. The console adds three: whether the checkpoint loads and is not newer than the report, whether the mean rollout return rose during training, and whether the critic explained the returns by the end of training.

    Attributes:
        runs    : RunBrowser giving reports and training curves.
        catalog : CheckpointCatalog giving the loadability verdict.
        config  : FindingsConfig holding thresholds, tag names and status labels.
    """

    def __init__(self, runs: RunBrowser, catalog: CheckpointCatalog, config: FindingsConfig | None = None) -> None:
        """Keep the run browser and the checkpoint catalog."""
        self.runs    = runs
        self.catalog = catalog
        self.config  = config or FindingsConfig()

    def _report_rules(self, name: str, seed: int | None) -> list[dict[str, object]]:
        """Return the findings of the report of a seed with their evidence links, or one NO DATA finding when there is no report."""
        if seed is None:
            return [self._finding("evaluation", self.config.status_no_data, "Evaluation report", "The run has no evaluation report; evaluate it to get the agent comparison.", needs="report", evidence=[self._link("Evaluate", f"#/launch/evaluate?io.run_name={name}")])]

        report = self.runs.report(name, seed)
        link   = f"#/diagnose/{name}/{seed}"
        return [{**finding, "needs": None, "evidence": [self._link("Evaluation report", link)]} for finding in report["findings"]]

    def _checkpoint(self, name: str, seed: int | None) -> dict[str, object]:
        """FAIL without a loadable checkpoint, WARN when the report is older than the checkpoint, else PASS."""
        run_dir = self.runs.layout.run_dir(name)
        status  = self.catalog.status(run_dir)
        title   = "Checkpoint"

        if not status["has_checkpoint"]:
            return self._finding("checkpoint", self.config.status_fail, title, "The run holds no checkpoint.")
        if not status["loadable"]:
            return self._finding("checkpoint", self.config.status_fail, title, f"The checkpoint does not load: {status['reason']}.")

        text = f"The checkpoint loads; it was saved after update {status['update_index']} and {status['episode_index']} episodes."
        if seed is not None and self.runs.layout.report_path(run_dir, seed).stat().st_mtime < status["mtime"]:
            return self._finding("checkpoint", self.config.status_warn, title, text + " The evaluation report is older than the checkpoint.", evidence=[self._link("Evaluate", f"#/launch/evaluate?io.run_name={name}")])

        return self._finding("checkpoint", self.config.status_pass, title, text)

    def _training_return(self, name: str, tags: Mapping[str, Mapping[str, Sequence[float]]]) -> dict[str, object]:
        """WARN when the mean rollout return of the last tenth of updates is not above that of the first tenth."""
        series = tags.get(self.config.return_tag)
        title  = "Return during training"
        if series is None or len(series["values"]) < self.config.min_return_points:
            return self._finding("training_return", self.config.status_no_data, title, "Needs training curves of at least two updates.", needs="curves")

        first, last = self._tenth_means(series["values"])
        status      = self.config.status_pass if last > first else self.config.status_warn
        text        = f"Mean rollout return moved from {first:.3f} in the first tenth of updates to {last:.3f} in the last."
        return self._finding("training_return", status, title, text, "return change", last - first, 0.0, len(series["values"]), evidence=[self._link("Training health", f"#/runs/{name}/health")])

    def _training_critic(self, name: str, tags: Mapping[str, Mapping[str, Sequence[float]]]) -> dict[str, object]:
        """WARN when the critic's explained variance over the last tenth of updates is below explained_variance_min."""
        series = tags.get(self.config.explained_variance_tag)
        title  = "Critic during training"
        if series is None or not series["values"]:
            return self._finding("training_critic", self.config.status_no_data, title, "Needs training curves.", needs="curves")

        _, last = self._tenth_means(series["values"])
        status  = self.config.status_warn if last < self.config.explained_variance_min else self.config.status_pass
        text    = f"Explained variance over the last tenth of updates is {last:.2f}."
        return self._finding("training_critic", status, title, text, "explained variance", last, self.config.explained_variance_min, len(series["values"]), evidence=[self._link("Training health", f"#/runs/{name}/health")])

    def _tenth_means(self, values: Sequence[float]) -> tuple[float, float]:
        """Return the means of the first and the last tenth of a series, at least one point each."""
        width = max(len(values) // self.config.tenth_divisor, 1)
        return sum(values[:width]) / width, sum(values[-width:]) / width

    def _finding(
        self,
        identifier : str,
        status     : str,
        title      : str,
        text       : str,
        metric     : str | None = None,
        value      : float | None = None,
        threshold  : float | None = None,
        count      : int | None = None,
        needs      : str | None = None,
        evidence   : Sequence[Mapping[str, str]] | None = None,
    ) -> dict[str, object]:
        """Return one finding as a JSON-ready dict."""
        return {"id": identifier, "status": status, "title": title, "text": text, "metric": metric, "value": value, "threshold": threshold, "n": count, "needs": needs, "evidence": list(evidence) if evidence else []}

    def _link(self, label: str, target: str) -> dict[str, str]:
        """Return an evidence link to a console view."""
        return {"label": label, "hash": target}

    def findings(self, name: str, seed: int | None = None) -> list[dict[str, object]]:
        """Return the findings of a run in a fixed order: the report rules, the checkpoint, then the two training rules.

        Args:
            name : Run name.
            seed : Report seed; None selects the run's newest report, and the report rules collapse to one NO DATA finding when the run has no report.

        Returns:
            List of {"id", "status": "PASS", "WARN", "FAIL" or "NO DATA", "title", "text", "metric", "value", "threshold", "n", "needs", "evidence": [{"label", "hash"}]}.

        Raises:
            ApiError : The run, or the report of an explicit seed, does not exist (404).
        """
        run_dir = self.runs.layout.run_dir(name)
        if run_dir is None:
            raise ApiError(self.config.not_found_status, f"unknown run '{name}'")

        if seed is None:
            seeds = self.runs.layout.report_seeds(run_dir)
            seed  = seeds[0] if seeds else None

        tags = self.runs.run_curves(name)["tags"]
        return self._report_rules(name, seed) + [self._checkpoint(name, seed), self._training_return(name, tags), self._training_critic(name, tags)]
