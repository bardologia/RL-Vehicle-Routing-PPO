"""Launch-time priority of console jobs and the runtime throttle of running ones.

JobPoliteness keeps the persisted politeness level and renders the nice and
ionice prefix every local launch starts under. JobThrottle lowers the CPU and
I/O priority of the console's jobs and of the project scripts running on this
machine, for the resource watchdog to call when the processor stays saturated.
Both only ever lower priority, which an unprivileged user may do; neither can
raise it back, so a throttled job stays throttled until it ends.
"""

from __future__ import annotations

import json
import subprocess
import threading
from collections.abc import Mapping, Sequence
from dataclasses     import dataclass, field

from project_paths import ProjectPaths
from web_logger    import WebLogger


@dataclass(frozen=True)
class PolitenessSpec:
    """Persisted filename, priority levels and defaults for job politeness.

    Attributes:
        settings_name         : Settings JSON filename under `paths.logs_dir`.
        levels                : Mapping from level name to nice, ionice class/level and label.
        default_level         : Default politeness level when no settings file exists.
        default_auto_throttle : Default auto-throttle flag when no settings file exists.
        json_indent           : Indentation spaces used when writing the settings JSON.
        encoding              : Character encoding for the settings file.
    """

    settings_name         : str                           = "politeness.json"
    levels                : dict[str, dict[str, object]]  = field(default_factory=lambda: {
        "off"        : {"nice": 0,  "io_class": None, "io_level": None, "label": "no nice, no ionice"},
        "polite"     : {"nice": 10, "io_class": 2,    "io_level": 7,    "label": "nice 10, ionice best-effort 7"},
        "background" : {"nice": 19, "io_class": 3,    "io_level": None, "label": "nice 19, ionice idle"},
    })
    default_level         : str                           = "polite"
    default_auto_throttle : bool                          = False
    json_indent           : int                           = 2
    encoding              : str                           = "utf-8"


@dataclass(frozen=True)
class ThrottleSpec:
    """Target priorities and command timeout for runtime job throttling.

    Attributes:
        nice              : Lowest CPU scheduling priority passed to `renice`.
        io_class          : Idle I/O scheduling class passed to `ionice`.
        timeout_s         : Subprocess timeout in seconds for priority commands.
        missing_exit_code : Exit code reported when `renice`/`ionice` is absent or times out.
    """

    nice              : int   = 19
    io_class          : int   = 3
    timeout_s         : float = 15.0
    missing_exit_code : int   = 127


politeness_spec = PolitenessSpec()
throttle_spec   = ThrottleSpec()


class JobPoliteness:
    """Persisted politeness level and the command prefix it stands for.

    Attributes:
        paths    : Project paths supplying the logs directory the settings live in.
        logger   : Console logger for configuration changes.
        spec     : Settings filename, levels and defaults specification.
        lock     : Guards the settings.
        path     : Settings file under the logs directory.
        settings : Current "level" and "auto_throttle" flag.
    """

    def __init__(self, paths: ProjectPaths, logger: WebLogger, spec: PolitenessSpec = politeness_spec) -> None:
        """Resolves the settings file and loads the persisted level.

        Args:
            paths  : Project paths supplying the logs directory.
            logger : Console logger for configuration changes.
            spec   : Settings filename, levels and defaults specification.
        """
        self.paths    = paths
        self.logger   = logger
        self.spec     = spec
        self.lock     = threading.Lock()
        self.path     = paths.logs_dir / spec.settings_name
        self.settings = self._load()

    def _load(self) -> dict[str, object]:
        """Returns the persisted settings, or the defaults when no settings file exists.

        Raises:
            KeyError   : The file lacks one of the settings keys.
            ValueError : The file names a level that does not exist.
        """
        if not self.path.exists():
            return {"level": self.spec.default_level, "auto_throttle": self.spec.default_auto_throttle}

        loaded = json.loads(self.path.read_text(encoding=self.spec.encoding))
        level  = loaded["level"]
        if level not in self.spec.levels:
            raise ValueError(f"{self.path} names unknown politeness level {level!r}")
        return {"level": level, "auto_throttle": bool(loaded["auto_throttle"])}

    def level(self) -> str:
        """Returns the current level name."""
        with self.lock:
            return str(self.settings["level"])

    def auto_throttle(self) -> bool:
        """Returns whether running jobs are throttled automatically when the processor stays saturated."""
        with self.lock:
            return bool(self.settings["auto_throttle"])

    def prefix(self) -> list[str]:
        """Returns the argv prefix a local launch starts under for the current level.

        Returns:
            Empty list for "off", otherwise `nice -n <value>` followed by the
            `ionice` class and, for the best-effort class, its level.
        """
        spec = self.spec.levels[self.level()]
        if spec["nice"] == 0:
            return []

        argv = ["nice", "-n", str(spec["nice"]), "ionice", "-c", str(spec["io_class"])]
        if spec["io_level"] is not None:
            argv += ["-n", str(spec["io_level"])]
        return argv

    def state(self) -> dict[str, object]:
        """Returns the settings with the level's description, the rendered prefix and the settings path."""
        with self.lock:
            settings = dict(self.settings)
        spec = self.spec.levels[str(settings["level"])]
        return {**settings, "nice": spec["nice"], "label": spec["label"], "prefix": " ".join(self.prefix()), "levels": list(self.spec.levels), "settings_path": str(self.path)}

    def _persist(self) -> None:
        """Writes the current settings to the settings file, creating its directory."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.settings, indent=self.spec.json_indent) + "\n", encoding=self.spec.encoding)

    def configure(self, payload: Mapping[str, object]) -> dict[str, object]:
        """Validates and persists a new level and auto-throttle flag.

        Args:
            payload : Request body with "level" and "auto_throttle"; a missing key keeps its current value.

        Returns:
            The new state under an "ok" flag, or an "ok" of False with an
            "error" when the level is unknown.
        """
        with self.lock:
            current = dict(self.settings)

        level    = str(payload.get("level", current["level"]))
        throttle = bool(payload.get("auto_throttle", current["auto_throttle"]))

        if level not in self.spec.levels:
            return {"ok": False, "error": f"unknown politeness level {level!r}; choose one of {', '.join(self.spec.levels)}"}

        with self.lock:
            self.settings = {"level": level, "auto_throttle": throttle}
            self._persist()

        self.logger.ok(f"politeness set to {level} ({self.spec.levels[level]['label']}), auto-throttle {'on' if throttle else 'off'}")
        return {"ok": True, **self.state()}


class JobThrottle:
    """Drops the console's jobs and the project scripts to the lowest CPU and I/O priority.

    Attributes:
        nuke   : Process nuke whose target enumeration names the job processes and the project scripts, never the console's own line.
        logger : Console logger for the outcome.
        spec   : Target priorities and command timeout specification.
    """

    def __init__(self, nuke: object, logger: WebLogger, spec: ThrottleSpec = throttle_spec) -> None:
        """Records the nuke used for enumeration and the logger."""
        self.nuke   = nuke
        self.logger = logger
        self.spec   = spec

    def _run(self, argv: Sequence[str]) -> tuple[int, str]:
        """Runs one priority command and returns its exit code with the tail of its stderr.

        Args:
            argv : Command line of `renice` or `ionice`.

        Returns:
            Tuple of the exit code (127 when the binary is missing or timed out)
            and the last stderr line, empty on success.
        """
        try:
            done = subprocess.run(list(argv), capture_output=True, text=True, timeout=self.spec.timeout_s)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return self.spec.missing_exit_code, str(exc)

        lines = done.stderr.strip().splitlines()
        return done.returncode, (lines[-1] if lines else "")

    def apply(self) -> dict[str, object]:
        """Renices and ionices every target process once.

        Returns:
            Mapping with "ok" when both commands exited cleanly, "processes", the
            number of pids targeted, the "renice" and "ionice" exit codes, and
            "error", the stderr tail of the failing command or an empty string.
        """
        targets = self.nuke.targets()
        if not targets:
            self.logger.muted("throttle requested, no processes to lower")
            return {"ok": True, "processes": 0, "renice": 0, "ionice": 0, "error": ""}

        pids          = [str(pid) for pid in targets]
        renice, err_r = self._run(["renice", "-n", str(self.spec.nice), "-p", *pids])
        ionice, err_i = self._run(["ionice", "-c", str(self.spec.io_class), "-p", *pids])
        error         = err_r or err_i
        ok            = renice == 0 and ionice == 0

        if ok:
            self.logger.warning(f"THROTTLE: {len(targets)} job processes dropped to nice {self.spec.nice} and idle I/O")
        else:
            self.logger.error(f"THROTTLE failed on {len(targets)} processes (renice {renice}, ionice {ionice}): {error}")

        return {"ok": ok, "processes": len(targets), "renice": renice, "ionice": ionice, "error": error}
