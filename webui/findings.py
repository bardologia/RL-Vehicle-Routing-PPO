"""Run findings of the assignment task: the rules main/evaluate.py wrote into the evaluation report, plus the checkpoint and training-curve rules only the console can judge."""

from web_errors import ApiError


class RunFindings:
    """Collects the findings of one run and report seed, each with links to the view that shows its evidence.

    The report rules (model against random and greedy insertion, unassigned jobs, sample size, critic, confidence, collapse) come from the report as written. The console adds three: whether the checkpoint loads and is not newer than the report, whether the mean rollout return rose during training, and whether the critic explained the returns by the end of training.

    Attributes:
        runs    : RunBrowser giving reports and training curves.
        catalog : CheckpointCatalog giving the loadability verdict.
    """

    EXPLAINED_VARIANCE = 0.2

    def __init__(self, runs, catalog):
        """Keep the run browser and the checkpoint catalog."""
        self.runs    = runs
        self.catalog = catalog

    def _finding(self, identifier, status, title, text, metric=None, value=None, threshold=None, count=None, needs=None, evidence=None):
        """Return one finding as a JSON-ready dict."""
        return {"id": identifier, "status": status, "title": title, "text": text, "metric": metric, "value": value, "threshold": threshold, "n": count, "needs": needs, "evidence": evidence or []}

    def _link(self, label, target):
        """Return an evidence link to a console view."""
        return {"label": label, "hash": target}

    def _report_rules(self, name, seed):
        """Return the findings of the report of a seed with their evidence links, or one NO DATA finding when there is no report."""
        if seed is None:
            return [self._finding("evaluation", "NO DATA", "Evaluation report", "The run has no evaluation report; evaluate it to get the agent comparison.", needs="report", evidence=[self._link("Evaluate", f"#/launch/evaluate?io.run_name={name}")])]

        report = self.runs.report(name, seed)
        link   = f"#/diagnose/{name}/{seed}"
        return [{**finding, "needs": None, "evidence": [self._link("Evaluation report", link)]} for finding in report["findings"]]

    def _checkpoint(self, name, seed):
        """FAIL without a loadable checkpoint, WARN when the report is older than the checkpoint, else PASS."""
        run_dir = self.runs.layout.run_dir(name)
        status  = self.catalog.status(run_dir)
        title   = "Checkpoint"

        if not status["has_checkpoint"]:
            return self._finding("checkpoint", "FAIL", title, "The run holds no checkpoint.")
        if not status["loadable"]:
            return self._finding("checkpoint", "FAIL", title, f"The checkpoint does not load: {status['reason']}.")

        text = f"The checkpoint loads; it was saved after update {status['update_index']} and {status['episode_index']} episodes."
        if seed is not None and self.runs.layout.report_path(run_dir, seed).stat().st_mtime < status["mtime"]:
            return self._finding("checkpoint", "WARN", title, text + " The evaluation report is older than the checkpoint.", evidence=[self._link("Evaluate", f"#/launch/evaluate?io.run_name={name}")])

        return self._finding("checkpoint", "PASS", title, text)

    def _tenth_means(self, values):
        """Return the means of the first and the last tenth of a series, at least one point each."""
        width = max(len(values) // 10, 1)
        return sum(values[:width]) / width, sum(values[-width:]) / width

    def _training_return(self, name, tags):
        """WARN when the mean rollout return of the last tenth of updates is not above that of the first tenth."""
        series = tags.get("rollout/return")
        title  = "Return during training"
        if series is None or len(series["values"]) < 2:
            return self._finding("training_return", "NO DATA", title, "Needs training curves of at least two updates.", needs="curves")

        first, last = self._tenth_means(series["values"])
        status      = "PASS" if last > first else "WARN"
        text        = f"Mean rollout return moved from {first:.3f} in the first tenth of updates to {last:.3f} in the last."
        return self._finding("training_return", status, title, text, "return change", last - first, 0.0, len(series["values"]), evidence=[self._link("Training health", f"#/runs/{name}/health")])

    def _training_critic(self, name, tags):
        """WARN when the critic's explained variance over the last tenth of updates is below EXPLAINED_VARIANCE."""
        series = tags.get("ppo/explained_variance")
        title  = "Critic during training"
        if series is None or not series["values"]:
            return self._finding("training_critic", "NO DATA", title, "Needs training curves.", needs="curves")

        _, last = self._tenth_means(series["values"])
        status  = "WARN" if last < self.EXPLAINED_VARIANCE else "PASS"
        text    = f"Explained variance over the last tenth of updates is {last:.2f}."
        return self._finding("training_critic", status, title, text, "explained variance", last, self.EXPLAINED_VARIANCE, len(series["values"]), evidence=[self._link("Training health", f"#/runs/{name}/health")])

    def findings(self, name, seed=None):
        """Return the findings of a run in a fixed order: the report rules, the checkpoint, then the two training rules.

        Args:
            name : Run name.
            seed : Report seed; None selects the largest report seed of the run, and the report rules collapse to one NO DATA finding when the run has no report.

        Returns:
            List of {"id", "status": "PASS", "WARN", "FAIL" or "NO DATA", "title", "text", "metric", "value", "threshold", "n", "needs", "evidence": [{"label", "hash"}]}.

        Raises:
            ApiError : The run, or the report of an explicit seed, does not exist (404).
        """
        run_dir = self.runs.layout.run_dir(name)
        if run_dir is None:
            raise ApiError(404, f"unknown run '{name}'")

        if seed is None:
            seeds = self.runs.layout.report_seeds(run_dir)
            seed  = seeds[-1] if seeds else None

        tags = self.runs.run_curves(name)["tags"]
        return self._report_rules(name, seed) + [self._checkpoint(name, seed), self._training_return(name, tags), self._training_critic(name, tags)]
