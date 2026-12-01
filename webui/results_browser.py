"""Read side of the runs directory: run listings with their training progress and report KPIs, run details, assignment-v1 evaluation reports, training curves and the fixed training-health charts."""

import json
import re
from collections     import Counter
from collections.abc import Sequence
from dataclasses     import dataclass, field
from pathlib         import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from checkpoint_catalog import CheckpointCatalog
from project_paths      import ProjectPaths, RunLayout
from web_errors         import ApiError


@dataclass(frozen=True)
class RunLogConfig:
    """Log file patterns and byte limits for reading training output.

    Attributes:
        ansi_pattern    : Compiled regex stripping ANSI terminal escape sequences.
        update_pattern  : Compiled regex parsing update progress lines from training logs.
        complete_marker : Marker string written when training finishes.
        training_log    : Filename of the primary training log inside a run directory.
        log_tail_bytes  : Maximum trailing bytes read from any log file.
        markdown_glob   : Glob matching markdown summaries in a run directory.
        log_glob        : Glob matching log files in a run directory.
        events_glob     : Glob matching TensorBoard event files in a run directory.
        encoding        : Text encoding used when decoding log bytes.
    """

    ansi_pattern    : re.Pattern[str] = field(default_factory=lambda: re.compile(r"\x1b\[[0-9;]*[A-Za-z]|\x1b\][^\x07]*\x07"))
    update_pattern  : re.Pattern[str] = field(default_factory=lambda: re.compile(r"Update (\d+)/(\d+): return (-?[\d.]+), route hours ([\d.]+), unassigned ([\d.]+), entropy ([\d.]+)"))
    complete_marker : str             = "[TRAINING COMPLETE]"
    training_log    : str             = "training.log"
    log_tail_bytes  : int             = 262144
    markdown_glob   : str             = "*.md"
    log_glob        : str             = "*.log"
    events_glob     : str             = "events.out.tfevents.*"
    encoding        : str             = "utf-8"


@dataclass(frozen=True)
class RunReportConfig:
    """Schema, downsampling and HTTP status settings for evaluation reports and curves.

    Attributes:
        report_schema    : Expected schema marker of an evaluation report JSON file.
        max_curve_points : Maximum points returned per TensorBoard scalar series.
        not_found_status : HTTP status raised for missing runs or evaluation reports.
        conflict_status  : HTTP status raised for reports carrying another schema.
    """

    report_schema    : str = "assignment-evaluation-v1"
    max_curve_points : int = 1000
    not_found_status : int = 404
    conflict_status  : int = 409


@dataclass(frozen=True)
class HealthChartSpec:
    """Definition of one fixed training-health chart.

    Attributes:
        key   : Stable chart identifier.
        title : Display title of the chart.
        unit  : Y-axis unit label.
        tags  : Ordered pairs of (series label, TensorBoard scalar tag).
    """

    key   : str
    title : str
    unit  : str
    tags  : tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class HealthChartCatalog:
    """Fixed catalog of training-health charts served per run.

    Attributes:
        charts : Ordered tuple of HealthChartSpec definitions.
    """

    charts : tuple[HealthChartSpec, ...] = (
        HealthChartSpec("return",             "Mean return per update",       "reward units",   (("return", "rollout/return"),)),
        HealthChartSpec("route_hours",        "Mean route hours per episode", "h",              (("route hours", "rollout/route_hours"),)),
        HealthChartSpec("unassigned",         "Unassigned jobs per episode",  "jobs",           (("unassigned", "rollout/unassigned"),)),
        HealthChartSpec("entropy",            "Policy entropy",               "normalised",     (("entropy", "ppo/entropy"),)),
        HealthChartSpec("kl",                 "Approximate KL",               "nats",           (("KL", "ppo/kl"),)),
        HealthChartSpec("clip_fraction",      "Clip fraction",                "share",          (("clip fraction", "ppo/clip_fraction"),)),
        HealthChartSpec("explained_variance", "Explained variance",           "fraction",       (("explained variance", "ppo/explained_variance"),)),
        HealthChartSpec("value_loss",         "Value loss",                   "squared reward", (("value loss", "ppo/value_loss"),)),
        HealthChartSpec("policy_loss",        "Policy loss",                  "reward units",   (("policy loss", "ppo/policy_loss"),)),
        HealthChartSpec("grad_norm",          "Gradient norm before clip",    "L2 norm",        (("gradient norm", "ppo/grad_norm"),)),
        HealthChartSpec("learning_rate",      "Vehicle actor learning rate",  "step size",      (("learning rate", "ppo/learning_rate"),)),
        HealthChartSpec("entropy_coef",       "Entropy coefficient",          "weight",         (("entropy coefficient", "ppo/entropy_coefficient"),)),
        HealthChartSpec("seconds",            "Seconds per update",           "s",              (("rollout", "rollout/seconds"), ("update", "ppo/seconds"))),
    )


class RunBrowser:
    """Serves what training and evaluation wrote into each run directory.

    Attributes:
        paths   : ProjectPaths of the console.
        layout  : RunLayout naming the files of a run.
        catalog : CheckpointCatalog giving each checkpoint's loadability and counters.
        logs    : RunLogConfig holding log patterns and byte limits.
        reports : RunReportConfig holding report schema, curve cap and HTTP statuses.
        charts  : HealthChartCatalog holding the fixed training-health chart specs.
    """

    def __init__(
        self,
        paths   : ProjectPaths,
        layout  : RunLayout,
        catalog : CheckpointCatalog,
        logs    : RunLogConfig | None = None,
        reports : RunReportConfig | None = None,
        charts  : HealthChartCatalog | None = None,
    ) -> None:
        """Keep the path services and start with an empty curve cache."""
        self.paths         = paths
        self.layout        = layout
        self.catalog       = catalog
        self.logs          = logs or RunLogConfig()
        self.reports       = reports or RunReportConfig()
        self.charts        = charts or HealthChartCatalog()
        self._curves_cache : dict[str, tuple[tuple[tuple[str, float, int], ...], dict[str, object]]] = {}

    def progress(self, run_dir: Path) -> dict[str, object] | None:
        """Return the training progress of a run from the last update line of its training log.

        Args:
            run_dir : Path of the run directory.

        Returns:
            {"update", "updates", "return", "route_hours", "unassigned", "entropy", "complete"} of the last logged update, or None when the run has no training log or no update was logged yet.
        """
        path = run_dir / self.logs.training_log
        if not path.exists():
            return None

        text    = self._read_log(path)
        matches = self.logs.update_pattern.findall(text)
        if not matches:
            return None

        update, updates, value, hours, unassigned, entropy = matches[-1]
        return {"update": int(update), "updates": int(updates), "return": float(value), "route_hours": float(hours), "unassigned": float(unassigned), "entropy": float(entropy), "complete": self.logs.complete_marker in text}

    def report(self, name: str, seed: int) -> dict[str, object]:
        """Return the evaluation report of a run and seed as main/evaluate.py wrote it.

        Args:
            name : Name of the run directory.
            seed : Seed of the evaluation report.

        Returns:
            The "assignment-evaluation-v1" report: {"schema", "meta", "agents", "model", "scenarios", "findings"}.

        Raises:
            ApiError : The run or the report does not exist (404), or the report holds another schema (409).
        """
        path = self.layout.report_path(self._require_run(name), seed)
        if not path.exists():
            raise ApiError(self.reports.not_found_status, f"run '{name}' has no evaluation report for seed {seed}")

        report = json.loads(path.read_text())
        if report.get("schema") != self.reports.report_schema:
            raise ApiError(self.reports.conflict_status, f"{path.name} of run '{name}' is not an {self.reports.report_schema} report; evaluate the run again")

        return report

    def _report_brief(self, name: str, seed: int) -> dict[str, object]:
        """Return the KPIs of one report: its size, pick rule, checkpoint counter, agent table and finding counts."""
        report = self.report(name, seed)
        meta   = report["meta"]

        return {
            "seed"         : meta["seed"],
            "episodes"     : meta["episodes"],
            "greedy"       : meta["greedy"],
            "update_index" : meta["update_index"],
            "agents"       : report["agents"],
            "findings"     : dict(Counter(finding["status"] for finding in report["findings"])),
        }

    def _status(self, run_dir: Path) -> dict[str, object]:
        """Return the fields every run payload shares: checkpoint status, training progress and the files it holds."""
        status = self.catalog.status(run_dir)

        return {
            "name"           : run_dir.name,
            "has_checkpoint" : status["has_checkpoint"],
            "loadable"       : status["loadable"],
            "reason"         : status["reason"],
            "update_index"   : status["update_index"],
            "episode_index"  : status["episode_index"],
            "progress"       : self.progress(run_dir),
            "has_events"     : any(run_dir.glob(self.logs.events_glob)),
        }

    def list_runs(self) -> list[dict[str, object]]:
        """Return every run, most recently changed first.

        Returns:
            List of {"name", "mtime", "has_checkpoint", "loadable", "reason", "update_index", "episode_index", "progress", "has_events", "reports": [{"seed", "episodes", "greedy", "update_index", "agents", "findings": {status: count}}]}.
        """
        runs = []

        for run_dir in self.layout.run_dirs():
            entry            = self._status(run_dir)
            entry["mtime"]   = max((child.stat().st_mtime for child in run_dir.iterdir()), default=run_dir.stat().st_mtime)
            entry["reports"] = [self._report_brief(run_dir.name, seed) for seed in self.layout.report_seeds(run_dir)]
            runs.append(entry)

        runs.sort(key=lambda run: run["mtime"], reverse=True)
        return runs

    def run_detail(self, name: str) -> dict[str, object]:
        """Return the status, files and texts of one run.

        Args:
            name : Name of the run directory.

        Returns:
            {"name", "has_checkpoint", "loadable", "reason", "update_index", "episode_index", "progress", "has_events", "reports": [seed], "markdown": {file: text}, "logs": [{"name", "text"}], "files": [{"rel", "size"}]}.

        Raises:
            ApiError : The run does not exist (404).
        """
        run_dir = self._require_run(name)

        return {
            **self._status(run_dir),
            "reports"  : self.layout.report_seeds(run_dir),
            "markdown" : {path.name: path.read_text() for path in sorted(run_dir.glob(self.logs.markdown_glob))},
            "logs"     : [{"name": path.name, "text": self._read_log(path)} for path in sorted(run_dir.glob(self.logs.log_glob))],
            "files"    : [{"rel": str(path.relative_to(run_dir)), "size": path.stat().st_size} for path in sorted(run_dir.rglob("*")) if path.is_file()],
        }

    def _events_signature(self, run_dir: Path) -> tuple[tuple[str, float, int], ...]:
        """Return the (name, mtime, size) of every event file of a run, the key of its curve cache."""
        signature: list[tuple[str, float, int]] = []

        for path in sorted(run_dir.glob(self.logs.events_glob)):
            stat = path.stat()
            signature.append((path.name, stat.st_mtime, stat.st_size))

        return tuple(signature)

    def _downsample(self, points: Sequence[object]) -> Sequence[object]:
        """Return at most max_curve_points points of a scalar series, evenly strided."""
        if len(points) <= self.reports.max_curve_points:
            return points
        stride = len(points) // self.reports.max_curve_points + 1
        return points[::stride]

    def run_curves(self, name: str) -> dict[str, object]:
        """Return every TensorBoard scalar of a run, at most max_curve_points points per tag.

        Args:
            name : Name of the run directory.

        Returns:
            {"tags": {tag: {"steps": [int], "values": [float]}}}.

        Raises:
            ApiError : The run does not exist (404).
        """
        run_dir   = self._require_run(name)
        signature = self._events_signature(run_dir)
        if not signature:
            return {"tags": {}}

        cached = self._curves_cache.get(name)
        if cached is not None and cached[0] == signature:
            return cached[1]

        accumulator = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
        accumulator.Reload()

        tags: dict[str, dict[str, list[int] | list[float]]] = {}
        for tag in accumulator.Tags()["scalars"]:
            points    = self._downsample(accumulator.Scalars(tag))
            tags[tag] = {"steps": [point.step for point in points], "values": [float(point.value) for point in points]}

        payload                  = {"tags": tags}
        self._curves_cache[name] = (signature, payload)
        return payload

    def health(self, name: str) -> dict[str, object]:
        """Return the fixed training-health charts of a run, one point per update.

        Args:
            name : Name of the run directory.

        Returns:
            {"charts": [{"key", "title", "unit", "series": [{"label", "tag", "steps", "values"}]}]}; a chart whose tags were not logged has an empty series list.

        Raises:
            ApiError : The run does not exist (404).
        """
        tags   = self.run_curves(name)["tags"]
        charts = []

        for chart in self.charts.charts:
            series = [{"label": label, "tag": tag, "steps": tags[tag]["steps"], "values": tags[tag]["values"]} for label, tag in chart.tags if tag in tags]
            charts.append({"key": chart.key, "title": chart.title, "unit": chart.unit, "series": series})

        return {"charts": charts}

    def _require_run(self, name: str) -> Path:
        """Return the directory of a run.

        Args:
            name : Name of the run directory.

        Returns:
            Resolved run directory path.

        Raises:
            ApiError : The run does not exist (404).
        """
        run_dir = self.layout.run_dir(name)
        if run_dir is None:
            raise ApiError(self.reports.not_found_status, f"unknown run '{name}'")

        return run_dir

    def _read_log(self, path: Path) -> str:
        """Return the last log_tail_bytes of a log file with its terminal escape sequences removed."""
        raw = path.read_bytes()
        if len(raw) > self.logs.log_tail_bytes:
            raw = raw[-self.logs.log_tail_bytes:]

        return self.logs.ansi_pattern.sub("", raw.decode(self.logs.encoding, "replace"))
