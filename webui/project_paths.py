"""Filesystem layout of the console: repository paths, entry-point registry, interpreter discovery and the files of a run directory.

ProjectPaths resolves the directories the console reads from and writes to,
maps every launchable script key to its file under main/, and finds the conda
interpreters a job can be launched with. RunLayout names the files a run
directory holds that the console reads: the checkpoint and the evaluation reports.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses     import dataclass
from pathlib         import Path


@dataclass(frozen=True)
class ProjectPathSpec:
    """Repository directory names, entry-point registry and conda discovery defaults.

    Attributes:
        required_dirs : Top-level directories required for a valid routing checkout.
        script_keys   : Registered entry-point script keys under `main/`.
        conda_bases   : Home-relative conda installation roots scanned for interpreters.
        priority      : Preferred interpreter labels in priority order.
        config_module : Top-level configuration package name.
        config_class  : Shared configuration root class name.
        static_dir    : Static assets directory name under `webui/`.
        main_dir      : Entry-point directory name under repo root.
        config_dir    : Configuration package directory name under repo root.
        runs_dir      : Training runs directory name under repo root.
        logs_root     : Top-level logs directory name under repo root.
        webui_logs    : Web UI logs subdirectory name under `logs/`.
        episodes_dir  : Episode recordings subdirectory name.
        scenarios_dir : Saved scenarios subdirectory name.
        buildings_dir : Cached building tiles subdirectory name.
        saved_runs    : Saved launch definitions subdirectory name.
        templates_dir : Config templates subdirectory name.
        sequences_dir : Experiment sequences subdirectory name.
        jobs_dir      : Job output transcripts subdirectory name.
        telemetry_dir : Persisted telemetry subdirectory name.
    """

    required_dirs : tuple[str, ...] = ("main", "configuration", "core", "webui")
    script_keys   : tuple[str, ...] = ("train", "evaluate", "infer")
    conda_bases   : tuple[str, ...] = ("miniconda3", "anaconda3", ".conda")
    priority      : tuple[str, ...] = ("conda:routing-ppo",)
    config_module : str             = "configuration"
    config_class  : str             = "Config"
    static_dir    : str             = "static"
    main_dir      : str             = "main"
    config_dir    : str             = "configuration"
    runs_dir      : str             = "runs"
    logs_root     : str             = "logs"
    webui_logs    : str             = "webui"
    episodes_dir  : str             = "episodes"
    scenarios_dir : str             = "scenarios"
    buildings_dir : str             = "buildings"
    saved_runs    : str             = "saved_runs"
    templates_dir : str             = "config_templates"
    sequences_dir : str             = "sequences"
    jobs_dir      : str             = "jobs"
    telemetry_dir : str             = "telemetry"


@dataclass(frozen=True)
class RunLayoutSpec:
    """Filenames and patterns of a training run directory.

    Attributes:
        checkpoint       : Policy checkpoint filename inside a run directory.
        report_pattern   : Compiled regex matching evaluation report filenames and capturing seed.
        run_name_pattern : Compiled regex validating safe run directory names.
        report_prefix    : Filename prefix of evaluation reports.
        report_suffix    : Filename suffix of evaluation reports.
    """

    checkpoint       : str        = "graph_ppo_policy.pt"
    report_pattern   : re.Pattern = re.compile(r"^evaluation_seed(\d+)\.json$")
    run_name_pattern : re.Pattern = re.compile(r"^[A-Za-z0-9_.\-]{1,96}$")
    report_prefix    : str        = "evaluation_seed"
    report_suffix    : str        = ".json"


project_path_spec = ProjectPathSpec()
run_layout_spec   = RunLayoutSpec()


class ProjectPaths:
    """Resolved paths of a routing checkout plus its script and interpreter registry.

    Attributes:
        webui_dir      : Directory holding the console server and its static assets.
        repo_root      : Root the console operates on: jobs start there, runs and state live under it.
        static_dir     : Frontend files served under /static.
        main_dir       : Directory holding the entry-point scripts.
        config_dir     : Root of the configuration package.
        runs_dir       : Training run directories.
        logs_dir       : Directory the console writes its state, logs and telemetry into.
        state_dir      : Same directory as logs_dir, under the name the analysis services use.
        episodes_dir   : Interactive episode recordings, one folder per episode.
        scenarios_dir  : Saved Lab scenarios, one JSON file each.
        buildings_dir  : Cached building tiles.
        saved_runs_dir : Saved launch definitions, one JSON file each.
        templates_dir  : Config templates, one JSON file each.
        sequences_dir  : Stored experiment sequences, one JSON file each.
        jobs_dir       : Output transcripts of jobs that stream to the console, one .out file per job.
        telemetry_dir  : Persisted host and GPU activity histories.
        interpreter    : Interpreter the console itself runs under.
    """

    def __init__(self, root: Path | None = None, spec: ProjectPathSpec = project_path_spec) -> None:
        """Resolves every directory and verifies the root is a routing checkout.

        Args:
            root : Root the console operates on; defaults to the parent of the webui directory.
            spec : Directory names and entry-point specification.

        Raises:
            ValueError : If the resolved root lacks any required directory.
        """
        self.spec           = spec
        self.webui_dir      = Path(__file__).resolve().parent
        self.repo_root      = self.webui_dir.parent if root is None else Path(root).resolve()
        self.static_dir     = self.webui_dir / spec.static_dir
        self.main_dir       = self.repo_root / spec.main_dir
        self.config_dir     = self.repo_root / spec.config_dir
        self.runs_dir       = self.repo_root / spec.runs_dir
        self.logs_dir       = self.repo_root / spec.logs_root / spec.webui_logs
        self.state_dir      = self.logs_dir
        self.episodes_dir   = self.logs_dir / spec.episodes_dir
        self.scenarios_dir  = self.logs_dir / spec.scenarios_dir
        self.buildings_dir  = self.logs_dir / spec.buildings_dir
        self.saved_runs_dir = self.logs_dir / spec.saved_runs
        self.templates_dir  = self.logs_dir / spec.templates_dir
        self.sequences_dir  = self.logs_dir / spec.sequences_dir
        self.jobs_dir       = self.logs_dir / spec.jobs_dir
        self.telemetry_dir  = self.logs_dir / spec.telemetry_dir
        self.interpreter    = sys.executable

        self._require_repository()

    def _require_repository(self) -> None:
        """Raises ValueError when the root is missing a required directory."""
        missing = [name for name in self.spec.required_dirs if not (self.repo_root / name).is_dir()]

        if missing:
            raise ValueError(f"project root {self.repo_root} is not a routing repository: missing {', '.join(missing)}")

    def run_dir(self, name: str) -> Path:
        """Returns the directory of the run called `name`."""
        return self.runs_dir / name

    def tree_signature(self, paths: Iterable[Path]) -> tuple[tuple[str, int], ...]:
        """Returns a cache key of (name, mtime_ns) pairs for the given paths, skipping unreadable ones."""
        stamps: list[tuple[str, int]] = []
        for path in paths:
            try:
                stamps.append((path.name, path.stat().st_mtime_ns))
            except OSError:
                continue
        return tuple(stamps)

    def config_signature(self) -> tuple[tuple[str, int], ...]:
        """Returns the mtime signature of every Python file under the configuration package."""
        return self.tree_signature(sorted(self.config_dir.rglob("*.py")))

    def has_script(self, key: str) -> bool:
        """Returns whether the key names a registered entry-point script."""
        return key in self.spec.script_keys

    def script_entry(self, key: str) -> dict[str, object]:
        """Returns the absolute path, repo-relative path and entry config class of a script.

        Args:
            key : Registered script key, such as "train".

        Returns:
            Mapping with "path", "rel", "config_module" and "config_class"; every routing entry reads the one shared Config.

        Raises:
            KeyError : If the key is not registered in the specification.
        """
        if key not in self.spec.script_keys:
            raise KeyError(key)

        return {
            "path"          : self.main_dir / f"{key}.py",
            "rel"           : f"{self.spec.main_dir}/{key}.py",
            "config_module" : self.spec.config_module,
            "config_class"  : self.spec.config_class,
        }

    def discover_interpreters(self) -> list[dict[str, object]]:
        """Returns the conda interpreters available on this machine.

        Scans the miniconda, anaconda and .conda installs under the home
        directory for base and per-environment interpreters, and prepends the
        running interpreter when it is not one of them.

        Returns:
            List of entries with "label", "path" and a "current" flag marking the interpreter this server runs under.
        """
        found: list[dict[str, object]] = []
        seen:  set[str]                = set()
        current                        = str(Path(sys.executable))

        for base in [Path.home() / name for name in self.spec.conda_bases]:
            base_py = base / "bin" / "python"
            if base_py.exists() and str(base_py) not in seen:
                found.append({"label": "conda:base", "path": str(base_py), "current": str(base_py) == current})
                seen.add(str(base_py))

            envs_dir = base / "envs"
            if envs_dir.is_dir():
                for env in sorted(envs_dir.iterdir()):
                    env_py = env / "bin" / "python"
                    if env_py.exists() and str(env_py) not in seen:
                        found.append({"label": f"conda:{env.name}", "path": str(env_py), "current": str(env_py) == current})
                        seen.add(str(env_py))

        if current not in seen and Path(current).exists():
            found.insert(0, {"label": "current", "path": current, "current": True})

        return found

    def preferred_interpreter(self, interpreters: Sequence[Mapping[str, object]], script_key: str = "") -> str:
        """Returns the interpreter path a script defaults to.

        Args:
            interpreters : Discovered interpreter entries as returned by discover_interpreters.
            script_key   : Script key; every routing entry prefers the same environment.

        Returns:
            Path of the routing-ppo environment when present, the first discovered interpreter otherwise, or the running interpreter when the list is empty.
        """
        for wanted in self.spec.priority:
            for item in interpreters:
                if item["label"] == wanted:
                    return str(item["path"])
        return str(interpreters[0]["path"]) if interpreters else sys.executable


class RunLayout:
    """Names the files of a run directory the console reads: the checkpoint and the evaluation reports.

    Attributes:
        paths : Project paths locating the runs directory.
        spec  : Checkpoint and report filename specification.
    """

    def __init__(self, paths: ProjectPaths, spec: RunLayoutSpec = run_layout_spec) -> None:
        """Keeps the project paths that locate the runs directory."""
        self.paths = paths
        self.spec  = spec

    def run_dir(self, name: str) -> Path | None:
        """Returns the directory of a run, or None when the name is malformed or no such directory exists."""
        if not self.spec.run_name_pattern.match(name) or name in (".", ".."):
            return None

        run_dir = self.paths.run_dir(name)
        return run_dir if run_dir.is_dir() else None

    def run_dirs(self) -> list[Path]:
        """Returns every run directory, sorted by name."""
        if not self.paths.runs_dir.is_dir():
            return []

        return [run_dir for run_dir in sorted(self.paths.runs_dir.iterdir()) if run_dir.is_dir()]

    def checkpoint(self, run_dir: Path) -> Path:
        """Returns the checkpoint path of a run; the file may not exist."""
        return run_dir / self.spec.checkpoint

    def report_path(self, run_dir: Path, seed: int) -> Path:
        """Returns the evaluation report path of a run for one report seed."""
        return run_dir / f"{self.spec.report_prefix}{int(seed)}{self.spec.report_suffix}"

    def report_seeds(self, run_dir: Path) -> list[int]:
        """Returns the seeds of the evaluation reports a run holds, the newest report first."""
        reports = [(path.stat().st_mtime, int(match.group(1))) for path, match in ((path, self.spec.report_pattern.match(path.name)) for path in run_dir.iterdir()) if match]
        return [seed for _, seed in sorted(reports, reverse=True)]
