"""Relaunch of an entry point as a hangup-immune background process with a recorded exit code.

When --detach is present the script re-execs itself in a new session with its
output redirected to a timestamped log, so long runs survive the terminal or the
console that started them. The relaunch goes through DetachedRunner, which runs
the script as its own child and writes the script's exit code to a marker file
beside the log once it ends, so whoever follows the run later can tell a clean
finish from a crash.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from collections.abc import Sequence
from dataclasses     import dataclass
from datetime        import datetime
from pathlib         import Path
from types           import FrameType


@dataclass(frozen=True)
class DetacherSettings:
    """Environment variable names, CLI flags and file naming rules for `Detacher`.

    Attributes:
        env_flag           : Environment variable marking an already-detached process.
        flags              : Command-line flags requesting background detachment.
        marker_suffix      : File extension for the exit-code marker beside a log file.
        log_suffix         : File extension for redirected detached output logs.
        stamp_format       : Timestamp format embedded in detached log filenames.
        default_log_dir    : Default directory receiving detached logs and markers.
        enabled_value      : Environment variable value indicating an enabled flag.
        unbuffered_env     : Environment variable enabling unbuffered Python I/O.
        force_color_env    : Environment variable preserving Rich colour output.
        columns_env        : Environment variable controlling terminal width.
        default_columns    : Default terminal column width when unset in the environment.
        python_unbuf_flag  : Interpreter flag forcing unbuffered stdout/stderr.
    """

    env_flag          : str             = "ROUTING_DETACHED"
    flags             : tuple[str, ...] = ("--detach", "--nohup")
    marker_suffix     : str             = ".exit"
    log_suffix        : str             = ".out"
    stamp_format      : str             = "%Y%m%d_%H%M%S"
    default_log_dir   : str             = "logs"
    enabled_value     : str             = "1"
    unbuffered_env    : str             = "PYTHONUNBUFFERED"
    force_color_env   : str             = "FORCE_COLOR"
    columns_env       : str             = "COLUMNS"
    default_columns   : str             = "120"
    python_unbuf_flag : str             = "-u"


@dataclass(frozen=True)
class RunnerSettings:
    """Signal forwarding and exit-status constants for `DetachedRunner`.

    Attributes:
        forwarded        : Signals forwarded from the runner to its child script.
        signal_exit_base : POSIX base offset added to a signal number for exit status.
    """

    forwarded        : tuple[signal.Signals, ...] = (signal.SIGTERM, signal.SIGINT)
    signal_exit_base : int                        = 128


detacher_settings = DetacherSettings()
runner_settings   = RunnerSettings()


class Detacher:
    """Re-execs the running script detached from its controlling terminal.

    Attributes:
        log_dir : Directory the detached process's output log and exit marker are written to.
    """

    def __init__(self, log_dir: str = detacher_settings.default_log_dir) -> None:
        """Initializes the detacher with the directory that receives output logs."""
        self.log_dir = Path(log_dir)

    def requested(self, argv: Sequence[str] | None = None) -> bool:
        """Returns whether a detach flag is present in the given or process arguments."""
        tokens = sys.argv[1:] if argv is None else argv
        return any(flag in tokens for flag in detacher_settings.flags)

    def active(self) -> bool:
        """Returns whether this process is already the detached child."""
        return os.environ.get(detacher_settings.env_flag) == detacher_settings.enabled_value

    def log_path(self, script: str, stamp: str) -> Path:
        """Returns the output log of a detached run of `script` started at `stamp`."""
        return self.log_dir / f"{script}_{stamp}{detacher_settings.log_suffix}"

    def marker_path(self, log_path: Path) -> Path:
        """Returns the exit marker written beside an output log."""
        return log_path.with_suffix(detacher_settings.marker_suffix)

    def _build_env(self) -> dict[str, str]:
        """Builds the environment dictionary passed to the detached runner process."""
        env                                   = dict(os.environ)
        env[detacher_settings.env_flag]       = detacher_settings.enabled_value
        env[detacher_settings.unbuffered_env] = detacher_settings.enabled_value
        env.setdefault(detacher_settings.force_color_env, detacher_settings.enabled_value)
        env.setdefault(detacher_settings.columns_env, detacher_settings.default_columns)
        return env

    def ensure(self) -> None:
        """Detaches the process when requested, or arms the child against hangups.

        In the detached child SIGHUP is ignored and control returns. In the
        parent the script is relaunched through DetachedRunner in a new session
        with output appended to logs/<script>_<stamp>.out, the runner pid and
        the log path are written to stdout for the console to pick up, and the
        parent exits.

        Raises:
            SystemExit : In the parent, with status 0, once the runner is running.
        """
        if self.active():
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
            return

        if not self.requested():
            return

        self.log_dir.mkdir(parents=True, exist_ok=True)

        name     = Path(sys.argv[0]).stem
        log_path = self.log_path(name, datetime.now().strftime(detacher_settings.stamp_format))
        marker   = self.marker_path(log_path)
        env      = self._build_env()
        command  = [sys.executable, detacher_settings.python_unbuf_flag, str(Path(__file__).resolve()), str(marker.resolve()), sys.executable, detacher_settings.python_unbuf_flag, *sys.argv]

        with open(log_path, "ab") as sink:
            process = subprocess.Popen(
                command,
                cwd               = os.getcwd(),
                stdout            = sink,
                stderr            = subprocess.STDOUT,
                stdin             = subprocess.DEVNULL,
                env               = env,
                start_new_session = True,
            )

        sys.stdout.write(f"detached {name} as pid {process.pid}, immune to hangup\n")
        sys.stdout.write(f"output: {log_path}\n")
        sys.stdout.write(f"follow: tail -f {log_path}\n")
        sys.stdout.flush()

        raise SystemExit(0)


class DetachedRunner:
    """Runs a detached script as its own child and records the child's exit code.

    The runner is the session leader the console tracks. It ignores SIGHUP,
    forwards SIGTERM and SIGINT to the script, waits for it, writes the exit
    code to the marker file (negative for a death by signal) and exits with the
    same code.

    Attributes:
        marker : File the exit code is written to.
        argv   : Command line of the script to run.
        child  : The running script, None before it is started.
    """

    def __init__(self, marker: str, argv: Sequence[str]) -> None:
        """Stores the marker path and the command line of the script."""
        self.marker : Path                           = Path(marker)
        self.argv   : list[str]                      = list(argv)
        self.child  : subprocess.Popen[bytes] | None = None

    def _forward(self, signum: int, frame: FrameType | None) -> None:
        """Passes a termination signal on to the script."""
        if self.child is not None and self.child.poll() is None:
            self.child.send_signal(signum)

    def _arm(self) -> None:
        """Ignores hangups and forwards termination signals to the script."""
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        for signum in runner_settings.forwarded:
            signal.signal(signum, self._forward)

    def _wait(self) -> int:
        """Starts the script, waits for it and returns its exit code."""
        self.child = subprocess.Popen(self.argv)

        while True:
            try:
                return self.child.wait()
            except InterruptedError:
                continue

    def _record(self, code: int) -> None:
        """Writes the exit code to the marker file."""
        self.marker.write_text(f"{code}\n")

    def run(self) -> None:
        """Arms the signals, runs the script, records its exit code and exits with it.

        Raises:
            SystemExit : Always, with the script's exit code clipped to the 0-255 range of a process status.
        """
        self._arm()
        code = self._wait()
        self._record(code)

        raise SystemExit(code if code >= 0 else runner_settings.signal_exit_base - code)


if __name__ == "__main__":
    DetachedRunner(sys.argv[1], sys.argv[2:]).run()
