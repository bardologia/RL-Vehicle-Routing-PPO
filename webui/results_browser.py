"""Read side of the runs directory: run listings with their training progress and report KPIs, run details, assignment-v1 evaluation reports, training curves and the fixed training-health charts."""

import json
import re
from collections import Counter
from pathlib     import Path

from web_errors import ApiError


class RunBrowser:
    """Serves what training and evaluation wrote into each run directory.

    Attributes:
        paths   : ProjectPaths of the console.
        layout  : RunLayout naming the files of a run.
        catalog : CheckpointCatalog giving each checkpoint's loadability and counters.
    """

    ANSI           = re.compile(r"\x1b\[[0-9;]*[A-Za-z]|\x1b\][^\x07]*\x07")
    UPDATE         = re.compile(r"Update (\d+)/(\d+): return (-?[\d.]+), route hours ([\d.]+), unassigned ([\d.]+), entropy ([\d.]+)")
    COMPLETE       = "[TRAINING COMPLETE]"
    TRAINING_LOG   = "training.log"
    REPORT_SCHEMA  = "assignment-evaluation-v1"
    LOG_TAIL_BYTES = 262144
    MAX_POINTS     = 1000

    HEALTH = [
        {"key": "return",             "title": "Mean return per update",       "unit": "reward units",     "tags": [("return", "rollout/return")]},
        {"key": "route_hours",        "title": "Mean route hours per episode", "unit": "h",                "tags": [("route hours", "rollout/route_hours")]},
        {"key": "unassigned",         "title": "Unassigned jobs per episode",  "unit": "jobs",             "tags": [("unassigned", "rollout/unassigned")]},
        {"key": "entropy",            "title": "Policy entropy",               "unit": "normalised",       "tags": [("entropy", "ppo/entropy")]},
        {"key": "kl",                 "title": "Approximate KL",               "unit": "nats",             "tags": [("KL", "ppo/kl")]},
        {"key": "clip_fraction",      "title": "Clip fraction",                "unit": "share",            "tags": [("clip fraction", "ppo/clip_fraction")]},
        {"key": "explained_variance", "title": "Explained variance",           "unit": "fraction",         "tags": [("explained variance", "ppo/explained_variance")]},
        {"key": "value_loss",         "title": "Value loss",                   "unit": "squared reward",   "tags": [("value loss", "ppo/value_loss")]},
        {"key": "policy_loss",        "title": "Policy loss",                  "unit": "reward units",     "tags": [("policy loss", "ppo/policy_loss")]},
        {"key": "grad_norm",          "title": "Gradient norm before clip",    "unit": "L2 norm",          "tags": [("gradient norm", "ppo/grad_norm")]},
        {"key": "learning_rate",      "title": "Vehicle actor learning rate",  "unit": "step size",        "tags": [("learning rate", "ppo/learning_rate")]},
        {"key": "entropy_coef",       "title": "Entropy coefficient",          "unit": "weight",           "tags": [("entropy coefficient", "ppo/entropy_coefficient")]},
        {"key": "seconds",            "title": "Seconds per update",           "unit": "s",                "tags": [("rollout", "rollout/seconds"), ("update", "ppo/seconds")]},
    ]

    def __init__(self, paths, layout, catalog):
        """Keep the path services and start with an empty curve cache."""
        self.paths         = paths
        self.layout        = layout
        self.catalog       = catalog
        self._curves_cache = {}

    def _require_run(self, name):
        """Return the directory of a run.

        Raises:
            ApiError : The run does not exist (404).
        """
        run_dir = self.layout.run_dir(name)
        if run_dir is None:
            raise ApiError(404, f"unknown run '{name}'")

        return run_dir

    def _read_log(self, path):
        """Return the last LOG_TAIL_BYTES of a log file with its terminal escape sequences removed."""
        raw = path.read_bytes()
        if len(raw) > self.LOG_TAIL_BYTES:
            raw = raw[-self.LOG_TAIL_BYTES:]

        return self.ANSI.sub("", raw.decode("utf-8", "replace"))

    def progress(self, run_dir):
        """Return the training progress of a run from the last update line of its training log.

        Returns:
            {"update", "updates", "return", "route_hours", "unassigned", "entropy", "complete"} of the last logged update, or None when the run has no training log or no update was logged yet.
        """
        path = run_dir / self.TRAINING_LOG
        if not path.exists():
            return None

        text    = self._read_log(path)
        matches = self.UPDATE.findall(text)
        if not matches:
            return None

        update, updates, value, hours, unassigned, entropy = matches[-1]
        return {"update": int(update), "updates": int(updates), "return": float(value), "route_hours": float(hours), "unassigned": float(unassigned), "entropy": float(entropy), "complete": self.COMPLETE in text}

    def report(self, name, seed):
        """Return the evaluation report of a run and seed as main/evaluate.py wrote it.

        Returns:
            The "assignment-evaluation-v1" report: {"schema", "meta", "agents", "model", "scenarios", "findings"}.

        Raises:
            ApiError : The run or the report does not exist (404), or the report holds another schema (409).
        """
        path = self.layout.report_path(self._require_run(name), seed)
        if not path.exists():
            raise ApiError(404, f"run '{name}' has no evaluation report for seed {seed}")

        report = json.loads(path.read_text())
        if report.get("schema") != self.REPORT_SCHEMA:
            raise ApiError(409, f"{path.name} of run '{name}' is not an {self.REPORT_SCHEMA} report; evaluate the run again")

        return report

    def _report_brief(self, name, seed):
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

    def _status(self, run_dir):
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
            "has_events"     : bool(list(run_dir.glob("events.out.tfevents.*"))),
            "inference"      : self.layout.inference_seeds(run_dir),
        }

    def list_runs(self):
        """Return every run, most recently changed first.

        Returns:
            List of {"name", "mtime", "has_checkpoint", "loadable", "reason", "update_index", "episode_index", "progress", "has_events", "inference": [seed], "reports": [{"seed", "episodes", "greedy", "update_index", "agents", "findings": {status: count}}]}.
        """
        runs = []
        for run_dir in self.layout.run_dirs():
            entry            = self._status(run_dir)
            entry["mtime"]   = max((child.stat().st_mtime for child in run_dir.iterdir()), default=run_dir.stat().st_mtime)
            entry["reports"] = [self._report_brief(run_dir.name, seed) for seed in self.layout.report_seeds(run_dir)]
            runs.append(entry)

        runs.sort(key=lambda run: run["mtime"], reverse=True)
        return runs

    def run_detail(self, name):
        """Return the status, files and texts of one run.

        Returns:
            {"name", "has_checkpoint", "loadable", "reason", "update_index", "episode_index", "progress", "has_events", "inference": [seed], "reports": [seed], "markdown": {file: text}, "logs": [{"name", "text"}], "files": [{"rel", "size"}]}.

        Raises:
            ApiError : The run does not exist (404).
        """
        run_dir = self._require_run(name)

        return {
            **self._status(run_dir),
            "reports"  : self.layout.report_seeds(run_dir),
            "markdown" : {path.name: path.read_text() for path in sorted(run_dir.glob("*.md"))},
            "logs"     : [{"name": path.name, "text": self._read_log(path)} for path in sorted(run_dir.glob("*.log"))],
            "files"    : [{"rel": str(path.relative_to(run_dir)), "size": path.stat().st_size} for path in sorted(run_dir.rglob("*")) if path.is_file()],
        }

    def _events_signature(self, run_dir):
        """Return the (name, mtime, size) of every event file of a run, the key of its curve cache."""
        signature = []
        for path in sorted(run_dir.glob("events.out.tfevents.*")):
            stat = path.stat()
            signature.append((path.name, stat.st_mtime, stat.st_size))
        return tuple(signature)

    def _downsample(self, points):
        """Return at most MAX_POINTS points of a scalar series, evenly strided."""
        if len(points) <= self.MAX_POINTS:
            return points
        stride = len(points) // self.MAX_POINTS + 1
        return points[::stride]

    def run_curves(self, name):
        """Return every TensorBoard scalar of a run, at most MAX_POINTS points per tag.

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

        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        accumulator = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
        accumulator.Reload()

        tags = {}
        for tag in accumulator.Tags()["scalars"]:
            points    = self._downsample(accumulator.Scalars(tag))
            tags[tag] = {"steps": [point.step for point in points], "values": [float(point.value) for point in points]}

        payload                  = {"tags": tags}
        self._curves_cache[name] = (signature, payload)
        return payload

    def health(self, name):
        """Return the fixed training-health charts of a run, one point per update.

        Returns:
            {"charts": [{"key", "title", "unit", "series": [{"label", "tag", "steps", "values"}]}]}; a chart whose tags were not logged has an empty series list.

        Raises:
            ApiError : The run does not exist (404).
        """
        tags   = self.run_curves(name)["tags"]
        charts = []

        for chart in self.HEALTH:
            series = [{"label": label, "tag": tag, "steps": tags[tag]["steps"], "values": tags[tag]["values"]} for label, tag in chart["tags"] if tag in tags]
            charts.append({"key": chart["key"], "title": chart["title"], "unit": chart["unit"], "series": series})

        return {"charts": charts}

    def media_path(self, raw):
        """Return the resolved path of a file under runs/, or None when it is outside or missing."""
        target = Path(raw).resolve()

        if target.is_relative_to(self.paths.runs_dir.resolve()) and target.is_file():
            return target

        return None
