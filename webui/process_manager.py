"""Launching, tracking and terminating the console's child processes.

JobStream fans a job's output out to live viewers, LogTailer follows an on-disk
log for jobs that detached from their pipe, ProcessManager owns the job table
and the launch queue, ProcessNuke is the emergency stop for the console's jobs
and the project's entry scripts, and ServerDetacher moves the web server itself
off the terminal.
"""

from __future__ import annotations

import codecs
import io
import os
import queue
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections     import deque
from collections.abc import Callable, Mapping, MutableMapping, Sequence, Set as AbstractSet
from dataclasses     import dataclass, field
from datetime        import datetime, timedelta
from functools       import partial
from pathlib         import Path
from types           import FrameType

from job_describer  import JobDescriber
from log_transcript import AnsiTranscript
from politeness     import JobPoliteness
from proc_stats     import ProcStats
from project_paths  import ProjectPaths
from web_logger     import WebLogger


@dataclass(frozen=True)
class JobStreamSettings:
    """Queue and replay buffer capacities for one job output stream.

    Attributes:
        queue_limit  : Maximum events queued for one viewer before truncation.
        buffer_limit : Maximum recent events retained in the replay buffer.
    """

    queue_limit  : int = 8000
    buffer_limit : int = 4000


@dataclass(frozen=True)
class LogTailerSettings:
    """Polling interval, read chunk size and catch-up window for log tailing.

    Attributes:
        poll_s      : Seconds between reads when waiting for new log bytes.
        read_size   : Maximum bytes read per chunk from the log file.
        catchup_max : Maximum trailing bytes replayed when attaching to an existing log.
        encoding    : Character encoding decoded from the log stream.
    """

    poll_s      : float = 0.5
    read_size   : int   = 262144
    catchup_max : int   = 1048576
    encoding    : str   = "utf-8"


@dataclass(frozen=True)
class ProcessManagerSettings:
    """Regexes, polling windows, history limits and /proc constants for job management.

    Attributes:
        override_name      : Regex validating dotted config override keys.
        detached_pid       : Regex extracting the surviving pid announced by a detached script.
        detached_log       : Regex extracting the output log path announced by a detached script.
        detach_flags       : CLI flags treated as detach markers when adopting orphans.
        orphan_min_age_s   : Minimum process age in seconds before orphan adoption considers it.
        orphan_rescan_s    : Minimum seconds between orphan sweeps.
        marker_wait_s      : Maximum seconds to wait for a detached exit marker file.
        marker_poll_s      : Sleep interval while polling for a detached exit marker file.
        history_limit      : Maximum number of ended jobs retained in memory.
        log_view_bytes     : Maximum trailing bytes read by `job_log`.
        ended_states       : Terminal job statuses eligible for history pruning.
        marker_suffix      : File suffix of detached exit-code marker files.
        read_chunk_bytes   : Pipe read chunk size in bytes while pumping attached jobs.
        detach_head_bytes  : Prefix bytes captured from stdout to parse detached pid and log.
        watch_poll_s       : Seconds between liveness checks on detached/adopted pids.
        tailer_join_factor : Multiplier on `LogTailerSettings.poll_s` for joining the tailer thread.
        max_ancestor_hops  : Maximum parent hops when walking the process tree.
        await_pid_timeout  : Maximum seconds `stop` waits for a pending job to record its pid.
        await_pid_poll_s   : Sleep interval while waiting for a pending job's pid.
        stop_all_grace_s   : Default seconds between SIGTERM and SIGKILL in `stop_all`.
        stop_all_poll_s    : Sleep interval while waiting for jobs to exit in `stop_all`.
        job_id_hex_len     : Number of hex characters in generated job identifiers.
        term_columns       : Fixed terminal width exported to child jobs.
        term_lines         : Fixed terminal height exported to child jobs.
        proc_root          : Root directory of the proc filesystem.
        uptime_path        : Path to `/proc/uptime`.
        stat_start_idx     : Field index of process start time in `/proc/<pid>/stat`.
        energy_decimals    : Rounding precision for booked GPU energy in watt-hours.
        encoding           : Character encoding for text files and transcripts.
    """

    override_name      : re.Pattern      = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
    detached_pid       : re.Pattern      = re.compile(r"detached .* as pid (\d+)")
    detached_log       : re.Pattern      = re.compile(r"^output: (.+)$", re.M)
    detach_flags       : tuple[str, ...] = ("detach", "nohup")
    orphan_min_age_s   : float           = 15.0
    orphan_rescan_s    : float           = 3.0
    marker_wait_s      : float           = 3.0
    marker_poll_s      : float           = 0.1
    history_limit      : int             = 50
    log_view_bytes     : int             = 4194304
    ended_states       : tuple[str, ...] = ("finished", "failed", "cancelled")
    marker_suffix      : str             = ".exit"
    read_chunk_bytes   : int             = 4096
    detach_head_bytes  : int             = 4096
    watch_poll_s       : float           = 2.0
    tailer_join_factor : int             = 6
    max_ancestor_hops  : int             = 16
    await_pid_timeout  : float           = 5.0
    await_pid_poll_s   : float           = 0.05
    stop_all_grace_s   : float           = 8.0
    stop_all_poll_s    : float           = 0.5
    job_id_hex_len     : int             = 12
    term_columns       : str             = "120"
    term_lines         : str             = "32"
    proc_root          : str             = "/proc"
    uptime_path        : str             = "/proc/uptime"
    stat_start_idx     : int             = 19
    energy_decimals    : int             = 3
    encoding           : str             = "utf-8"


@dataclass(frozen=True)
class ProcessNukeSettings:
    """Grace period and polling interval for emergency process termination.

    Attributes:
        default_grace_s : Default seconds between SIGTERM and SIGKILL.
        poll_s          : Sleep interval while checking surviving target pids.
        proc_root       : Root directory of the proc filesystem.
    """

    default_grace_s : float = 4.0
    poll_s          : float = 0.25
    proc_root       : str   = "/proc"


@dataclass(frozen=True)
class ServerDetacherSettings:
    """Timeouts, paths and signal shield configuration for server detaching.

    Attributes:
        apply_timeout_s  : Seconds a request thread waits for the main thread to apply detach.
        escape_timeout_s : Seconds to wait for the process to land in its transient systemd scope.
        cmd_timeout_s    : Subprocess timeout in seconds for `busctl` and `loginctl`.
        escape_poll_s    : Sleep interval while polling `/proc/self/cgroup`.
        wake_s           : Wake interval of the main thread wait loop to dispatch signal handlers.
        log_name         : Log filename under `paths.logs_dir` receiving detached server output.
        scope_prefix     : Prefix for transient systemd user scope names.
        serve_script     : Resolved path of `webui/serve.py` used to identify sibling servers.
        shielded_signals : Termination signals caught and logged after detaching.
        cgroup_path      : Path to `/proc/self/cgroup`.
        proc_root        : Root directory of the proc filesystem.
    """

    apply_timeout_s  : float                       = 30.0
    escape_timeout_s : float                       = 5.0
    cmd_timeout_s    : float                       = 10.0
    escape_poll_s    : float                       = 0.1
    wake_s           : float                       = 0.25
    log_name         : str                         = "webui_server.log"
    scope_prefix     : str                         = "routing-webui"
    serve_script     : Path                        = field(default_factory=lambda: Path(__file__).resolve().with_name("serve.py"))
    shielded_signals : tuple[signal.Signals, ...]  = (signal.SIGHUP, signal.SIGINT, signal.SIGTERM, signal.SIGQUIT)
    cgroup_path      : Path                        = Path("/proc/self/cgroup")
    proc_root        : str                         = "/proc"


job_stream_settings      = JobStreamSettings()
log_tailer_settings      = LogTailerSettings()
process_manager_settings = ProcessManagerSettings()
process_nuke_settings    = ProcessNukeSettings()
server_detacher_settings = ServerDetacherSettings()


class JobStream:
    """Broadcasts one job's output events to every attached console viewer.

    A replay buffer lets a late subscriber catch up. A subscriber is any sink
    with `put_nowait`: a bounded queue, which is truncated with a marker when
    it fills rather than allowed to stall the publisher, or a channel sink that
    forwards the events into a page's multiplexed stream channel. Every event
    is numbered, so a reconnecting viewer replays only what it has not seen.

    Attributes:
        logger        : Console logger warning about truncated viewers.
        settings      : Queue and replay buffer capacity settings.
        buffer        : Replay buffer of the most recent events.
        subscribers   : Sinks of the currently attached viewers.
        dropped       : Total events dropped across all truncations.
        lock          : Guards the buffer and the subscriber list.
        event_counter : Id of the last published event.
    """

    def __init__(self, logger: WebLogger, settings: JobStreamSettings = job_stream_settings) -> None:
        """Creates an empty stream with no subscribers.

        Args:
            logger   : Console logger for truncation warnings.
            settings : Queue and replay buffer capacity settings.
        """
        self.logger                                     = logger
        self.settings                                   = settings
        self.buffer:      deque[dict[str, object]]      = deque(maxlen=settings.buffer_limit)
        self.subscribers: list[object]                  = []
        self.dropped                                    = 0
        self.lock                                       = threading.Lock()
        self.event_counter                              = 0

    def _truncate(self, sub: queue.Queue[dict[str, object]], event: dict[str, object]) -> int:
        """Empties a backed-up viewer queue, marks the gap, and returns how many events were lost.

        Args:
            sub   : Bounded queue of the viewer that could not keep up.
            event : Event that overflowed the queue, re-queued after the marker.
        """
        dropped = 0

        while True:
            try:
                sub.get_nowait()
                dropped += 1
            except queue.Empty:
                break

        sub.put_nowait({"type": "chunk", "data": f"\r\n\x1b[2;31mstream truncated: {dropped} event(s) dropped, this viewer could not keep up; the on-disk log is complete\x1b[0m\r\n"})
        sub.put_nowait(event)

        return dropped

    def publish(self, event: Mapping[str, object]) -> None:
        """Numbers an event, appends it to the replay buffer and pushes it to every viewer.

        Args:
            event : Stream event, typically a chunk of output, a status change or the terminating end marker.
        """
        item = dict(event)
        with self.lock:
            self.event_counter += 1
            item["id"]          = self.event_counter
            self.buffer.append(item)
            overflowed = 0
            for sub in list(self.subscribers):
                try:
                    sub.put_nowait(item)
                except queue.Full:
                    overflowed += self._truncate(sub, item)

            self.dropped += overflowed

        if overflowed:
            self.logger.warning(f"a console viewer fell {overflowed} events behind and was truncated; the on-disk log keeps the full output")

    def attach(self, sink: object, last_event_id: int = -1) -> None:
        """Attaches a viewer sink, replaying the buffered events newer than `last_event_id` into it first.

        Args:
            sink          : Object with `put_nowait(event)` receiving every event from now on.
            last_event_id : Id of the last event the viewer already holds, -1 for none.
        """
        with self.lock:
            for event in self.buffer:
                if int(event.get("id", -1)) > last_event_id:
                    sink.put_nowait(event)
            self.subscribers.append(sink)

    def subscribe(self, last_event_id: int = -1) -> queue.Queue[dict[str, object]]:
        """Attaches a bounded viewer queue and returns it, pre-filled with the replay buffer."""
        sub: queue.Queue[dict[str, object]] = queue.Queue(maxsize=self.settings.queue_limit)
        self.attach(sub, last_event_id)
        return sub

    def unsubscribe(self, sub: object) -> None:
        """Detaches a viewer sink, ignoring one that is already gone."""
        with self.lock:
            if sub in self.subscribers:
                self.subscribers.remove(sub)


class LogTailer:
    """Follows a log file and republishes its bytes as stream chunks until the writer exits.

    Attributes:
        path     : Log file being followed.
        stream   : Stream the decoded text is published to.
        alive    : Predicate reporting whether the writing process is still running.
        settings : Polling interval, read chunk size and catch-up window.
        decoder  : Incremental UTF-8 decoder that survives split multi-byte characters.
    """

    def __init__(self, path: Path, stream: JobStream, alive: Callable[[], bool], settings: LogTailerSettings = log_tailer_settings) -> None:
        """Prepares a tailer for one log file.

        Args:
            path     : Log file to follow.
            stream   : Stream the output chunks are published to.
            alive    : Predicate that returns False once the writer has exited.
            settings : Polling interval, read chunk size and catch-up window.
        """
        self.path     = path
        self.stream   = stream
        self.alive    = alive
        self.settings = settings
        self.decoder  = codecs.getincrementaldecoder(settings.encoding)("replace")

    def _seek_catchup(self, handle: io.BufferedReader) -> None:
        """Positions the handle at most `catchup_max` bytes before the end of the file."""
        size = handle.seek(0, os.SEEK_END)
        handle.seek(max(0, size - self.settings.catchup_max))

    def _drain(self, handle: io.BufferedReader) -> None:
        """Reads and publishes everything currently available from the handle."""
        while True:
            block = handle.read(self.settings.read_size)
            if not block:
                return

            text = self.decoder.decode(block)
            if text:
                self.stream.publish({"type": "chunk", "data": text})

    def follow(self) -> None:
        """Tails the log until the writer exits, draining once more before returning."""
        with open(self.path, "rb") as handle:
            self._seek_catchup(handle)

            while True:
                self._drain(handle)
                if not self.alive():
                    self._drain(handle)
                    return
                time.sleep(self.settings.poll_s)


class ProcessManager:
    """Owns the console's job table and launch queue.

    Jobs are launched immediately or queued behind the currently running one,
    can chain a follow-up script on success, and can detach into their own
    session, in which case the manager tracks the surviving pid, tails its log
    and settles the outcome from the exit marker the detached runner writes.
    Untracked entry scripts started outside the console are adopted into the
    same table.

    Attributes:
        paths         : Project paths supplying the script registry and the transcript directory.
        logger        : Console logger for launch, exit and adoption messages.
        describer     : Builds the human-readable description of a launch.
        politeness    : Politeness level whose nice and ionice prefix every launch starts under.
        titles        : Catalog title per script key, carried on every job record.
        settings      : Regexes, polling windows, history limits and /proc constants.
        jobs          : Job records keyed by job id.
        streams       : Output stream per job id.
        launch_queue  : Job ids waiting for the running job to finish.
        queue_held    : Job id currently blocking the queue, or None.
        lock          : Guards the job table, streams and queue.
        uid           : Effective user id, used to filter the process table.
        clk           : Clock ticks per second, used to age processes from /proc.
        orphan_scan_t : Monotonic timestamp of the last orphan sweep.
    """

    def __init__(self, paths: ProjectPaths, logger: WebLogger, describer: JobDescriber, politeness: JobPoliteness, titles: Mapping[str, str], settings: ProcessManagerSettings = process_manager_settings) -> None:
        """Creates an empty job table and reads the host constants the manager needs.

        Args:
            paths      : Project paths supplying the script registry and the transcript directory.
            logger     : Console logger for job lifecycle messages.
            describer  : Builds the description shown for each launch.
            politeness : Politeness level whose nice and ionice prefix every local launch starts under.
            titles     : Catalog title per script key.
            settings   : Regexes, polling windows, history limits and /proc constants.
        """
        self.paths                                   = paths
        self.logger                                  = logger
        self.describer                               = describer
        self.politeness                              = politeness
        self.titles                                  = dict(titles)
        self.settings                                = settings
        self.jobs:         dict[str, dict[str, object]] = {}
        self.streams:      dict[str, JobStream]         = {}
        self.launch_queue: deque[str]                   = deque()
        self.queue_held:   str | None                   = None
        self.lock                                    = threading.Lock()
        self.uid                                     = os.getuid()
        self.clk                                     = os.sysconf("SC_CLK_TCK")
        self.orphan_scan_t                           = 0.0

    def _described(self, record: Mapping[str, object]) -> str:
        """Returns the job description as a log suffix, or an empty string when it has none."""
        description = str(record.get("description") or "")
        return f": {description}" if description else ""

    def _clean_overrides(self, overrides: Mapping[str, object] | None) -> dict[str, str]:
        """Validates override keys as dotted config paths and stringifies their values.

        Args:
            overrides : Raw override mapping, or None for no overrides.

        Raises:
            ValueError : If a key is not a dotted identifier path.
        """
        cleaned: dict[str, str] = {}
        for path, value in (overrides or {}).items():
            if not isinstance(path, str) or not self.settings.override_name.match(path):
                raise ValueError(f"invalid override key '{path}'")
            cleaned[path] = str(value)
        return cleaned

    def _render_command(self, interpreter: str, key: str, overrides: Mapping[str, str], detach: bool = False) -> str:
        """Returns the shell-quoted command line shown for a job in the console, politeness prefix included."""
        entry = self.paths.script_entry(key)
        parts = self.politeness.prefix() + [interpreter, "-u", str(entry["rel"])]
        for path, value in overrides.items():
            parts += [f"--{path}", shlex.quote(value)]
        if detach:
            parts.append("--detach")
        return " ".join(parts)

    def _make_record(self, key: str, interpreter: str, overrides: Mapping[str, str], detach: bool = False, follow_up: str | None = None) -> dict[str, object]:
        """Builds a pending job record with a fresh id, rendered command and description."""
        return {
            "job_id"       : uuid.uuid4().hex[: self.settings.job_id_hex_len],
            "script"       : key,
            "title"        : self.titles.get(key, key),
            "command"      : self._render_command(interpreter, key, overrides, detach),
            "description"  : self.describer.describe(key, interpreter, overrides),
            "interpreter"  : interpreter,
            "overrides"    : dict(overrides),
            "request"      : {"overrides": dict(overrides), "follow_up": None if detach else follow_up},
            "detach"       : detach,
            "status"       : "pending",
            "pid"          : None,
            "started"      : datetime.now().isoformat(timespec="seconds"),
            "exit_code"    : None,
            "follow_of"    : None,
            "follow_up"    : None,
            "queue_follow" : None,
            "adopted"      : False,
            "log_path"     : None,
            "energy_wh"    : 0.0,
        }

    def _validate_launch_scripts(self, key: str, follow_up: str | None, detach: bool) -> str | None:
        """Returns an error message if the target script or its non-detached follow-up is missing."""
        script = self.paths.script_entry(key)["path"]
        if not script.exists():
            return "script not found"

        if follow_up and not detach:
            if not self.paths.has_script(follow_up):
                return f"unknown follow-up script '{follow_up}'"
            if not self.paths.script_entry(follow_up)["path"].exists():
                return f"follow-up script '{follow_up}' not found"

        return None

    def _runtime_env(self, interpreter: str) -> dict[str, str]:
        """Builds the child environment: unbuffered coloured output at a fixed terminal size."""
        env                     = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        env["FORCE_COLOR"]      = "1"
        env["COLUMNS"]          = self.settings.term_columns
        env["LINES"]            = self.settings.term_lines

        library_dir  = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(interpreter))), "lib")
        library_path = env.get("LD_LIBRARY_PATH", "")
        if library_dir not in library_path.split(":"):
            env["LD_LIBRARY_PATH"] = library_dir + (":" + library_path if library_path else "")

        return env

    def _build_argv(self, record: Mapping[str, object]) -> list[str]:
        """Constructs the command-line argv for spawning one job under the politeness prefix."""
        entry = self.paths.script_entry(str(record["script"]))
        argv  = self.politeness.prefix() + [str(record["interpreter"]), "-u", str(entry["path"])]
        for path, value in record["overrides"].items():
            argv += [f"--{path}", str(value)]
        if record.get("detach"):
            argv.append("--detach")
        return argv

    def _blocker(self) -> dict[str, object] | None:
        """Returns a summary of the first pending or running job, or None when the host is free.

        Must be called with the lock held.
        """
        for record in self.jobs.values():
            if record["status"] in ("pending", "running"):
                return {"job_id": record["job_id"], "script": record["script"], "pid": record["pid"], "adopted": record["adopted"]}

        return None

    def _prune_history(self) -> None:
        """Drops the oldest ended jobs and their streams beyond the history limit."""
        with self.lock:
            ended   = sorted((record for record in self.jobs.values() if record["status"] in self.settings.ended_states), key=lambda r: str(r["started"]))
            dropped = ended[: max(0, len(ended) - self.settings.history_limit)]
            for record in dropped:
                self.jobs.pop(str(record["job_id"]), None)
                self.streams.pop(str(record["job_id"]), None)

        if dropped:
            self.logger.muted(f"dropped {len(dropped)} ended job(s) and their output from the console, keeping the {self.settings.history_limit} most recent")

    def _pid_alive(self, pid: int) -> bool:
        """Returns whether the pid exists and has not become a zombie."""
        try:
            with open(f"{self.settings.proc_root}/{pid}/stat", encoding=self.settings.encoding) as handle:
                stat = handle.read()
        except OSError:
            return False
        try:
            return stat[stat.rindex(")") + 2] != "Z"
        except (ValueError, IndexError):
            return False

    def _pid_start_token(self, pid: int) -> tuple[int, str] | None:
        """Returns a (pid, start time) identity that changes when the pid is reused, or None."""
        try:
            with open(f"{self.settings.proc_root}/{pid}/stat", encoding=self.settings.encoding) as handle:
                stat = handle.read()
        except OSError:
            return None
        try:
            fields = stat[stat.rindex(")") + 2 :].split()
            return (pid, fields[self.settings.stat_start_idx])
        except (ValueError, IndexError):
            return None

    def _pid_running(self, pid: int, token: tuple[int, str] | None) -> bool:
        """Returns whether the pid is alive and is still the same process incarnation."""
        return self._pid_alive(pid) and self._pid_start_token(pid) == token

    def _parse_detached_pid(self, text: str) -> int | None:
        """Returns the pid a detaching script announced in its output, or None."""
        match = self.settings.detached_pid.search(text)
        return int(match.group(1)) if match else None

    def _parse_detached_log(self, text: str) -> Path | None:
        """Returns the existing log file a detaching script announced, or None."""
        match = self.settings.detached_log.search(text)
        if match is None:
            return None

        path = Path(match.group(1).strip())
        path = path if path.is_absolute() else self.paths.repo_root / path
        return path if path.is_file() else None

    def marker_path(self, log: Path) -> Path:
        """Returns the exit marker the detached runner writes beside a log file."""
        return log.with_suffix(self.settings.marker_suffix)

    def _detached_verdict(self, log: Path | None) -> tuple[str, str, int | None]:
        """Settles a detached job's final status from the exit marker beside its log."""
        if log is None:
            return "finished", "unknown", None

        marker   = self.marker_path(log)
        deadline = time.monotonic() + self.settings.marker_wait_s

        while not marker.is_file() and time.monotonic() < deadline:
            time.sleep(self.settings.marker_poll_s)

        if not marker.is_file():
            return "finished", "unknown", None

        code = int(marker.read_text(encoding=self.settings.encoding).strip())
        return ("finished", "ok", 0) if code == 0 else ("failed", "error", code)

    def _start_tailer(self, log: Path | None, pid: int, token: tuple[int, str] | None, stream: JobStream) -> threading.Thread | None:
        """Starts a tailer thread for a detached job's log, or returns None when there is none."""
        if log is None:
            return None

        tailer = LogTailer(log, stream, partial(self._pid_running, pid, token))
        thread = threading.Thread(target=tailer.follow, daemon=True)
        thread.start()
        return thread

    def _finalize_detached(self, job_id: str, pid: int, log: str | None, stream: JobStream) -> None:
        """Settles a finished detached or adopted job, resolves any follow-up and advances the queue."""
        status, verdict, code = self._detached_verdict(Path(log) if log else None)

        with self.lock:
            record = self.jobs.get(job_id)
            if record is None:
                return
            record["status"]    = status
            record["exit_code"] = code
            record["verdict"]   = verdict
            follow_id           = record["follow_up"]

        if follow_id:
            self._resolve_follow_up(str(follow_id), code if code is not None else -1)

        self.logger.muted(f"detached job {job_id} (pid {pid}) exited with code {code}" if code is not None else f"detached job {job_id} (pid {pid}) exited, exit status unknown")
        stream.publish({"type": "status", "status": status, "code": code, "verdict": verdict})
        stream.publish({"type": "end"})

        self._advance_queue()
        self._prune_history()

    def _watch_detached(self, job_id: str, pid: int, token: tuple[int, str] | None, stream: JobStream, tailer: threading.Thread | None = None) -> None:
        """Polls a detached or adopted pid and finalises the job once it is gone."""
        while self._pid_running(pid, token):
            time.sleep(self.settings.watch_poll_s)
            with self.lock:
                if self.jobs.get(job_id) is None:
                    return

        if tailer is not None:
            tailer.join(timeout=log_tailer_settings.poll_s * self.settings.tailer_join_factor)

        with self.lock:
            record = self.jobs.get(job_id)
            log    = str(record["log_path"]) if record is not None and record.get("log_path") else None

        self._finalize_detached(job_id, pid, log, stream)

    def _adopt_detached(self, job_id: str, pid: int, log: Path | None, stream: JobStream) -> None:
        """Re-points a job at the process that survived detaching and follows it."""
        token = self._pid_start_token(pid)

        with self.lock:
            record = self.jobs.get(job_id)
            if record is None:
                return
            record["status"]           = "running"
            record["pid"]              = pid
            record["detached_running"] = True
            record["log_path"]         = str(log) if log else None

        self.logger.ok(f"job {job_id} detached, now tracking live pid {pid}{f' and tailing {log}' if log else ''}")
        stream.publish({"type": "status", "status": "running", "pid": pid, "detached": True, "log": str(log) if log else None})

        tailer  = self._start_tailer(log, pid, token, stream)
        watcher = threading.Thread(target=self._watch_detached, args=(job_id, pid, token, stream, tailer), daemon=True)
        watcher.start()

    def _read_pipe_to_transcript(self, fd: int, stream: JobStream, transcript: Path, detached: bool) -> str:
        """Reads a child stdout pipe into the stream and transcript, returning the leading text for detached parsing."""
        decoder = codecs.getincrementaldecoder(self.settings.encoding)("replace")
        head    = ""

        with open(transcript, "ab") as sink:
            while True:
                chunk = os.read(fd, self.settings.read_chunk_bytes)
                if not chunk:
                    break
                sink.write(chunk)
                sink.flush()
                text = decoder.decode(chunk)
                if text:
                    stream.publish({"type": "chunk", "data": text})
                    if detached and len(head) < self.settings.detach_head_bytes:
                        head += text

        tail = decoder.decode(b"", final=True)
        if tail:
            stream.publish({"type": "chunk", "data": tail})
            if detached and len(head) < self.settings.detach_head_bytes:
                head += tail

        return head

    def _finalize_attached(self, job_id: str, code: int, stream: JobStream) -> None:
        """Records the exit status of an attached job, resolves its follow-up and advances the queue."""
        status = "finished" if code == 0 else "failed"

        with self.lock:
            record = self.jobs.get(job_id)
            if record is not None:
                record["status"]    = status
                record["exit_code"] = code
            follow_id = record["follow_up"] if record else None

        if follow_id:
            self._resolve_follow_up(str(follow_id), code)

        verdict = "ok" if code == 0 else "error"
        self.logger.muted(f"job {job_id} exited with code {code}")
        stream.publish({"type": "status", "status": status, "code": code, "verdict": verdict})
        stream.publish({"type": "end"})

        self._advance_queue()
        self._prune_history()

    def _pump(self, job_id: str, process: subprocess.Popen[bytes], stream: JobStream, transcript: Path) -> None:
        """Streams a child's output until it exits, then settles the job's fate."""
        with self.lock:
            detached = bool(self.jobs.get(job_id, {}).get("detach"))

        head = self._read_pipe_to_transcript(process.stdout.fileno(), stream, transcript, detached)
        process.wait()
        code = process.returncode

        detached_pid = self._parse_detached_pid(head) if detached else None
        if detached_pid and code == 0:
            self._adopt_detached(job_id, detached_pid, self._parse_detached_log(head), stream)
            return

        self._finalize_attached(job_id, code, stream)

    def _start(self, record: MutableMapping[str, object], stream: JobStream) -> str | None:
        """Spawns the job in its own session, under the politeness prefix, and starts pumping its output."""
        argv       = self._build_argv(record)
        env        = self._runtime_env(str(record["interpreter"]))
        transcript = self.paths.jobs_dir / f"{record['job_id']}.out"

        try:
            self.paths.jobs_dir.mkdir(parents=True, exist_ok=True)
            process = subprocess.Popen(
                argv,
                cwd               = str(self.paths.repo_root),
                stdout            = subprocess.PIPE,
                stderr            = subprocess.STDOUT,
                stdin             = subprocess.DEVNULL,
                env               = env,
                start_new_session = True,
            )
        except Exception as exc:
            return str(exc)

        with self.lock:
            record["status"]   = "running"
            record["pid"]      = process.pid
            record["started"]  = datetime.now().isoformat(timespec="seconds")
            record["log_path"] = str(transcript)

        self.logger.ok(f"launched {record['script']} as job {record['job_id']} (pid {process.pid}){self._described(record)}")
        stream.publish({"type": "status", "status": "running", "pid": process.pid})

        worker = threading.Thread(target=self._pump, args=(record["job_id"], process, stream, transcript), daemon=True)
        worker.start()
        return None

    def _schedule(self, parent: MutableMapping[str, object], key: str) -> None:
        """Registers a scheduled follow-up job that starts when the parent exits cleanly."""
        record              = self._make_record(key, str(parent["interpreter"]), {})
        record["status"]    = "scheduled"
        record["follow_of"] = parent["job_id"]

        stream = JobStream(self.logger)
        stream.publish({"type": "status", "status": "scheduled", "after": parent["script"]})

        with self.lock:
            parent["follow_up"]                 = record["job_id"]
            self.jobs[str(record["job_id"])]    = record
            self.streams[str(record["job_id"])] = stream

        self.logger.muted(f"scheduled {key} as job {record['job_id']} after {parent['script']} ({parent['job_id']}){self._described(record)}")

    def _resolve_follow_up(self, follow_id: str, code: int) -> None:
        """Starts or cancels a scheduled follow-up according to the parent's exit code."""
        with self.lock:
            record = self.jobs.get(follow_id)
            stream = self.streams.get(follow_id)
            live   = record is not None and stream is not None and record["status"] == "scheduled"
            if live and code == 0:
                record["status"] = "pending"

        if not live:
            return

        if code == 0:
            error = self._start(record, stream)
            if error is None:
                return
            with self.lock:
                record["status"] = "failed"
            stream.publish({"type": "status", "status": "failed", "code": None, "verdict": "error"})
            stream.publish({"type": "end"})
            self.logger.error(f"scheduled job {follow_id} failed to start: {error}")
            return

        with self.lock:
            record["status"] = "cancelled"
        stream.publish({"type": "status", "status": "cancelled", "code": None})
        stream.publish({"type": "end"})
        self.logger.warning(f"scheduled job {follow_id} cancelled, parent exited with code {code}")

    def _advance_queue(self) -> None:
        """Starts the next queued job, or logs which job is holding the queue."""
        held: dict[str, object] | None = None
        while True:
            with self.lock:
                blocker = self._blocker()

                if blocker is not None or not self.launch_queue:
                    held            = blocker if blocker is not None and self.launch_queue and self.queue_held != blocker["job_id"] else None
                    self.queue_held = str(blocker["job_id"]) if blocker is not None else None
                    break

                job_id = self.launch_queue.popleft()
                record = self.jobs.get(job_id)
                stream = self.streams.get(job_id)
                if record is None or stream is None or record["status"] != "queued":
                    continue
                record["status"] = "pending"

            error = self._start(record, stream)
            if error is None:
                if record["queue_follow"]:
                    self._schedule(record, str(record["queue_follow"]))
                return

            with self.lock:
                record["status"] = "failed"
            stream.publish({"type": "status", "status": "failed", "code": None, "verdict": "error"})
            stream.publish({"type": "end"})
            self.logger.error(f"queued job {job_id} failed to start: {error}")

        if held is not None:
            origin = "adopted process" if held["adopted"] else "job"
            where  = f" (pid {held['pid']})" if held["pid"] else ""
            self.logger.muted(f"launch queue held by {origin} {held['script']}{where}")

    def launch(self, key: str, interpreter: str, overrides: Mapping[str, object] | None = None, follow_up: str | None = None, detach: bool = False) -> dict[str, object]:
        """Starts a script immediately and registers it in the job table.

        Args:
            key         : Registered script key to run.
            interpreter : Absolute path of the Python interpreter to run it with.
            overrides   : Config overrides passed as --path value argument pairs.
            follow_up   : Script key to run once this one exits with code 0; ignored for detached launches.
            detach      : Whether to pass --detach so the script re-parents itself.

        Returns:
            Mapping with "ok" True and the new "job_id", or "ok" False with an "error".

        Raises:
            ValueError : If an override key is not a valid dotted config path.
        """
        validation_error = self._validate_launch_scripts(key, follow_up, detach)
        if validation_error is not None:
            return {"ok": False, "error": validation_error}

        record = self._make_record(key, interpreter, self._clean_overrides(overrides), detach, follow_up)
        stream = JobStream(self.logger)

        with self.lock:
            self.jobs[str(record["job_id"])]    = record
            self.streams[str(record["job_id"])] = stream

        error = self._start(record, stream)
        if error is not None:
            with self.lock:
                self.jobs.pop(str(record["job_id"]), None)
                self.streams.pop(str(record["job_id"]), None)
            return {"ok": False, "error": error}

        if follow_up and detach:
            self.logger.warning(f"follow-up {follow_up} ignored, {key} launched detached")
        elif follow_up:
            self._schedule(record, follow_up)

        return {"ok": True, "job_id": record["job_id"]}

    def enqueue(self, key: str, interpreter: str, overrides: Mapping[str, object] | None = None, follow_up: str | None = None, detach: bool = False) -> dict[str, object]:
        """Queues a script behind any running job and starts it when the queue advances.

        Args:
            key         : Registered script key to run.
            interpreter : Absolute path of the Python interpreter to run it with.
            overrides   : Config overrides passed as --path value argument pairs.
            follow_up   : Script key to chain after this one; ignored when detached.
            detach      : Whether to pass --detach so the script re-parents itself.

        Returns:
            Mapping with "ok" True, the new "job_id", and a "queued" flag; or "ok" False with an "error".

        Raises:
            ValueError : If an override key is not a valid dotted config path.
        """
        if follow_up and detach:
            self.logger.warning(f"follow-up {follow_up} ignored, {key} queued detached")
            follow_up = None

        validation_error = self._validate_launch_scripts(key, follow_up, detach)
        if validation_error is not None:
            return {"ok": False, "error": validation_error}

        record                 = self._make_record(key, interpreter, self._clean_overrides(overrides), detach, follow_up)
        record["status"]       = "queued"
        record["queue_follow"] = follow_up
        stream                 = JobStream(self.logger)

        with self.lock:
            self.jobs[str(record["job_id"])]    = record
            self.streams[str(record["job_id"])] = stream
            self.launch_queue.append(str(record["job_id"]))
            position = len(self.launch_queue)
            blocker  = self._blocker()

        stream.publish({"type": "status", "status": "queued", "position": position, "blocker": blocker})
        self.logger.muted(f"queued {key} as job {record['job_id']} at position {position}{self._described(record)}")

        self._advance_queue()

        with self.lock:
            still_queued = record["status"] == "queued"
        return {"ok": True, "job_id": record["job_id"], "queued": still_queued}

    def _running_pids(self) -> set[int]:
        """Returns the pids of every job the console currently tracks as running."""
        with self.lock:
            return {int(record["pid"]) for record in self.jobs.values() if record["status"] == "running" and record["pid"] is not None}

    def _parent(self, pid: int, parents: MutableMapping[int, int]) -> int:
        """Returns the parent pid, memoising the /proc lookup in the given cache."""
        if pid not in parents:
            parents[pid] = ProcStats.ppid(pid)

        return parents[pid]

    def _ancestor_match(self, pid: int, known: AbstractSet[int], parents: MutableMapping[int, int]) -> int | None:
        """Walks up the process tree for a pid in the known set."""
        hops = 0

        while pid > 1 and hops < self.settings.max_ancestor_hops:
            if pid in known:
                return pid
            pid   = self._parent(pid, parents)
            hops += 1

        return None

    def script_of(self, pid: int, tokens: Sequence[str]) -> str | None:
        """Returns the entry script a process is running, or None when it is not one of the project's."""
        for token in tokens[1:]:
            if not token.endswith(".py"):
                continue

            path = Path(token)
            if not path.is_absolute():
                try:
                    path = Path(os.readlink(f"{self.settings.proc_root}/{pid}/cwd")) / path
                except OSError:
                    return None

            try:
                path = path.resolve()
            except OSError:
                return None
            return path.stem if path.is_relative_to(self.paths.main_dir) else None
        return None

    def _pid_age_s(self, pid: int) -> float | None:
        """Returns how long a process has been alive in seconds, or None when it is gone."""
        try:
            with open(f"{self.settings.proc_root}/{pid}/stat", encoding=self.settings.encoding) as handle:
                stat = handle.read()
            fields = stat[stat.rindex(")") + 2 :].split()
            with open(self.settings.uptime_path, encoding=self.settings.encoding) as handle:
                uptime = float(handle.read().split()[0])
            return uptime - int(fields[self.settings.stat_start_idx]) / self.clk
        except (OSError, ValueError, IndexError):
            return None

    def _inspect_orphan_pid(self, pid: int, running: AbstractSet[int], parents: MutableMapping[int, int]) -> dict[str, object] | None:
        """Returns candidate metadata if `pid` is an untracked project Python process old enough to adopt."""
        try:
            if os.stat(f"{self.settings.proc_root}/{pid}").st_uid != self.uid:
                return None
            with open(f"{self.settings.proc_root}/{pid}/cmdline", "rb") as handle:
                raw = handle.read()
        except OSError:
            return None

        tokens = [token.decode(errors="replace") for token in raw.split(b"\x00") if token]
        if not tokens or not os.path.basename(tokens[0]).startswith("python"):
            return None

        script = self.script_of(pid, tokens)
        if script is None:
            return None

        age = self._pid_age_s(pid)
        if age is None or age < self.settings.orphan_min_age_s:
            return None
        if self._ancestor_match(pid, running, parents) is not None:
            return None

        return {"script": script, "cmd": " ".join(tokens), "tokens": tokens, "interpreter": tokens[0], "age_s": age}

    def _orphan_candidates(self) -> dict[int, dict[str, object]]:
        """Finds this user's project processes that no tracked job owns."""
        found:   dict[int, dict[str, object]] = {}
        running                               = self._running_pids()
        parents: dict[int, int]               = {}

        for entry in os.listdir(self.settings.proc_root):
            if not entry.isdigit():
                continue
            pid = int(entry)
            if pid == os.getpid():
                continue

            info = self._inspect_orphan_pid(pid, running, parents)
            if info is not None:
                found[pid] = info

        known = set(found)
        return {pid: info for pid, info in found.items() if self._ancestor_match(self._parent(pid, parents), known, parents) is None}

    def _orphan_overrides(self, tokens: Sequence[str]) -> tuple[dict[str, str], bool]:
        """Recovers the config overrides and the detach flag an adopted process was launched with."""
        args: list[str] = []
        for index, token in enumerate(tokens):
            if token.endswith(".py"):
                args = list(tokens[index + 1 :])
                break

        overrides : dict[str, str] = {}
        index     = 0
        while index < len(args):
            if not args[index].startswith("--"):
                index += 1
                continue
            name = args[index][2:]
            if index + 1 < len(args) and not args[index + 1].startswith("--"):
                overrides[name] = args[index + 1]
                index          += 2
            else:
                overrides[name] = "True"
                index          += 1

        detach = any(flag in overrides for flag in self.settings.detach_flags)
        return {name: value for name, value in overrides.items() if name not in self.settings.detach_flags}, detach

    def _pid_log_path(self, pid: int) -> Path | None:
        """Returns the file a process has on stdout, or None when it is not a regular file."""
        try:
            target = Path(os.readlink(f"{self.settings.proc_root}/{pid}/fd/1"))
        except OSError:
            return None
        return target if target.is_file() else None

    def _describe_adopted(self, job_id: str, info: Mapping[str, object], overrides: Mapping[str, str]) -> None:
        """Fills in an adopted job's description once the describer resolves its config."""
        description = self.describer.describe(str(info["script"]), str(info["interpreter"]), overrides)

        with self.lock:
            record = self.jobs.get(job_id)
            if record is not None:
                record["description"] = description

    def _make_adopted_record(self, pid: int, info: Mapping[str, object], overrides: Mapping[str, str], detach: bool, log: Path | None) -> dict[str, object]:
        """Builds a running job record for an adopted orphan process."""
        script = str(info["script"])
        return {
            "job_id"           : uuid.uuid4().hex[: self.settings.job_id_hex_len],
            "script"           : script,
            "title"            : self.titles.get(script, script),
            "command"          : info["cmd"],
            "description"      : "",
            "interpreter"      : info["interpreter"],
            "overrides"        : dict(overrides),
            "request"          : {"overrides": dict(overrides), "follow_up": None},
            "detach"           : detach,
            "status"           : "running",
            "pid"              : pid,
            "started"          : (datetime.now() - timedelta(seconds=float(info["age_s"]))).isoformat(timespec="seconds"),
            "exit_code"        : None,
            "follow_of"        : None,
            "follow_up"        : None,
            "queue_follow"     : None,
            "adopted"          : True,
            "detached_running" : True,
            "log_path"         : str(log) if log else None,
            "energy_wh"        : 0.0,
        }

    def _adopt_orphan(self, pid: int, info: Mapping[str, object]) -> None:
        """Registers an untracked process as an adopted job and starts following it."""
        overrides, detach = self._orphan_overrides(info["tokens"])
        log               = self._pid_log_path(pid)
        record            = self._make_adopted_record(pid, info, overrides, detach, log)

        stream = JobStream(self.logger)
        stream.publish({"type": "status", "status": "running", "pid": pid, "adopted": True, "log": str(log) if log else None})

        with self.lock:
            self.jobs[str(record["job_id"])]    = record
            self.streams[str(record["job_id"])] = stream

        self.logger.warning(f"adopted untracked process {info['script']} (pid {pid}) into the console{f', tailing {log}' if log else ''}")

        threading.Thread(target=self._describe_adopted, args=(record["job_id"], info, overrides), daemon=True).start()

        token   = self._pid_start_token(pid)
        tailer  = self._start_tailer(log, pid, token, stream)
        watcher = threading.Thread(target=self._watch_detached, args=(record["job_id"], pid, token, stream, tailer), daemon=True)
        watcher.start()

    def adopt_orphans(self) -> int:
        """Adopts untracked project processes into the job table, rate-limited by a rescan window."""
        now = time.monotonic()
        with self.lock:
            if now - self.orphan_scan_t < self.settings.orphan_rescan_s:
                return 0
            self.orphan_scan_t = now

        orphans = self._orphan_candidates()
        for pid, info in orphans.items():
            self._adopt_orphan(pid, info)
        return len(orphans)

    @staticmethod
    def _signal_group(pid: int, sig: signal.Signals) -> None:
        """Signals a job's whole process group, falling back to the single pid.

        Args:
            pid : Session leader of the job, also used as the group id.
            sig : Signal to deliver; a process that is already gone is ignored.
        """
        try:
            os.killpg(pid, sig)
            return
        except (ProcessLookupError, PermissionError):
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                return

    def _await_pid(self, job_id: str) -> int | None:
        """Waits briefly for a pending job's spawn to record its pid."""
        deadline = time.monotonic() + self.settings.await_pid_timeout

        while time.monotonic() < deadline:
            with self.lock:
                record = self.jobs.get(job_id)
                if record is None or record["status"] not in ("pending", "running"):
                    return None
                if record["pid"] is not None:
                    return int(record["pid"])
            time.sleep(self.settings.await_pid_poll_s)

        return None

    def _cancel_inactive(self, job_id: str, status: str, stream: JobStream | None) -> dict[str, object]:
        """Publishes cancellation events and logs for a queued or scheduled job."""
        if stream is not None:
            stream.publish({"type": "status", "status": "cancelled", "code": None})
            stream.publish({"type": "end"})
        self.logger.warning(f"{status} job {job_id} cancelled by user")
        return {"ok": True}

    def stop(self, job_id: str) -> dict[str, object]:
        """Cancels a queued or scheduled job, or sends SIGTERM to a running one's group."""
        pid: int | None = None

        with self.lock:
            record = self.jobs.get(job_id)
            stream = self.streams.get(job_id)
            status = str(record["status"]) if record is not None else None

            if status in ("queued", "scheduled"):
                record["status"] = "cancelled"
                if job_id in self.launch_queue:
                    self.launch_queue.remove(job_id)
            elif status in ("pending", "running"):
                record["stopped"] = True
                pid               = int(record["pid"]) if record["pid"] is not None else None

        if record is None:
            return {"ok": False, "error": "unknown job"}
        if status in ("queued", "scheduled"):
            return self._cancel_inactive(job_id, status, stream)
        if status not in ("pending", "running"):
            return {"ok": False, "error": "job is not running"}

        pid = pid if pid is not None else self._await_pid(job_id)
        if pid is not None:
            self._signal_group(pid, signal.SIGTERM)
        self.logger.warning(f"stop requested for job {job_id}")
        return {"ok": True}

    def job_log(self, job_id: str) -> dict[str, object]:
        """Reads the tail of a job's log file, flattened into plain scrollback."""
        with self.lock:
            record = self.jobs.get(job_id)

        if record is None:
            return {"ok": False, "error": "unknown job"}

        path = record.get("log_path")
        if not path:
            reason = "this job has not started yet" if record["status"] in ("queued", "scheduled", "pending", "cancelled") else "this process writes to a terminal, not to a log file"
            return {"ok": True, "available": False, "reason": reason}

        target = Path(str(path))
        if not target.is_file():
            return {"ok": False, "error": f"log file is gone: {target}", "path": str(target)}

        size = target.stat().st_size
        with open(target, "rb") as handle:
            handle.seek(max(0, size - self.settings.log_view_bytes))
            raw = handle.read()

        return {
            "ok"        : True,
            "available" : True,
            "path"      : str(target),
            "size"      : size,
            "shown"     : len(raw),
            "truncated" : size > self.settings.log_view_bytes,
            "text"      : AnsiTranscript().flatten(raw.decode(self.settings.encoding, errors="replace")),
        }

    def clear_queue(self) -> int:
        """Cancels every queued job and returns how many were dropped."""
        with self.lock:
            pending = [self.jobs[job_id] for job_id in self.launch_queue if job_id in self.jobs]
            streams = [self.streams.get(str(record["job_id"])) for record in pending]
            self.launch_queue.clear()
            for record in pending:
                record["status"] = "cancelled"

        for record, stream in zip(pending, streams):
            if stream is not None:
                stream.publish({"type": "status", "status": "cancelled", "code": None})
                stream.publish({"type": "end"})
            self.logger.warning(f"queued job {record['job_id']} cancelled, launch queue cleared")

        return len(pending)

    def _still_running(self, snapshot: Sequence[Mapping[str, object]]) -> list[Mapping[str, object]]:
        """Returns the entries of a job snapshot whose live records are still running."""
        alive: list[Mapping[str, object]] = []

        with self.lock:
            for record in snapshot:
                known = self.jobs.get(str(record["job_id"]))
                if known is not None and known["status"] == "running":
                    alive.append(record)

        return alive

    def stop_all(self, grace: float = process_manager_settings.stop_all_grace_s) -> int:
        """Clears the queue and terminates every running job, escalating to SIGKILL."""
        self.clear_queue()

        with self.lock:
            running = [dict(r) for r in self.jobs.values() if r["status"] == "running"]

        if not running:
            return 0

        for record in running:
            with self.lock:
                known = self.jobs.get(str(record["job_id"]))
                if known is not None:
                    known["stopped"] = True
            self._signal_group(int(record["pid"]), signal.SIGTERM)
            self.logger.warning(f"watchdog stop for job {record['job_id']} (pid {record['pid']})")

        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            if not self._still_running(running):
                return len(running)
            time.sleep(self.settings.stop_all_poll_s)

        for record in self._still_running(running):
            self._signal_group(int(record["pid"]), signal.SIGKILL)
            self.logger.error(f"force kill for job {record['job_id']} (pid {record['pid']})")

        return len(running)

    def running_pids(self) -> set[int]:
        """Returns the pids of every running job, the session leaders of their process groups."""
        return self._running_pids()

    def job_for_pid(self, pid: int) -> str | None:
        """Returns the job id owning a process, walking up its ancestors, or None."""
        with self.lock:
            running = {int(record["pid"]): str(record["job_id"]) for record in self.jobs.values() if record["status"] == "running" and record["pid"] is not None}

        owner = self._ancestor_match(pid, set(running), {})

        return None if owner is None else running[owner]

    def add_energy(self, job_id: str, wh: float) -> None:
        """Adds one integration slice to a job's GPU energy counter."""
        with self.lock:
            record = self.jobs.get(job_id)
            if record is None:
                return
            record["energy_wh"] = round(float(record["energy_wh"]) + wh, self.settings.energy_decimals)

    def job_record(self, job_id: str) -> dict[str, object] | None:
        """Returns a copy of one job's record, or None when the job is unknown."""
        with self.lock:
            record = self.jobs.get(job_id)
            return dict(record) if record else None

    def list_jobs(self) -> list[dict[str, object]]:
        """Returns every job record, newest first."""
        with self.lock:
            return [dict(record) for record in sorted(self.jobs.values(), key=lambda r: str(r["started"]), reverse=True)]

    def get_stream(self, job_id: str) -> JobStream | None:
        """Returns the output stream of a job, or None when the job is unknown."""
        with self.lock:
            return self.streams.get(job_id)


class ProcessNuke:
    """Emergency stop for the console's jobs and every project entry script of this user.

    Attributes:
        processes : Process manager naming the running jobs and recognising project scripts.
        logger    : Console logger for the signal and kill counts.
        settings  : Grace period and polling interval settings.
        uid       : Effective user id whose processes may be targeted.
    """

    def __init__(self, processes: ProcessManager, logger: WebLogger, settings: ProcessNukeSettings = process_nuke_settings) -> None:
        """Records the process manager, the logger and the user id whose processes may be stopped."""
        self.processes = processes
        self.logger    = logger
        self.settings  = settings
        self.uid       = os.getuid()

    def _spared_pids(self) -> set[int]:
        """Returns the server process and its whole ancestor chain, which must survive."""
        spared = {0, 1}
        pid    = os.getpid()

        while pid > 1:
            spared.add(pid)
            pid = ProcStats.ppid(pid)

        return spared

    def _user_processes(self) -> dict[int, list[str]]:
        """Returns every pid in /proc owned by this user with its command line tokens."""
        found: dict[int, list[str]] = {}
        for entry in os.listdir(self.settings.proc_root):
            if not entry.isdigit():
                continue
            pid = int(entry)
            try:
                if os.stat(f"{self.settings.proc_root}/{pid}").st_uid != self.uid:
                    continue
                with open(f"{self.settings.proc_root}/{pid}/cmdline", "rb") as handle:
                    raw = handle.read()
            except OSError:
                continue
            found[pid] = [token.decode(errors="replace") for token in raw.split(b"\x00") if token]
        return found

    def _is_target(self, pid: int, tokens: Sequence[str], jobs: AbstractSet[int], parents: MutableMapping[int, int]) -> bool:
        """Returns whether a process descends from a running job or runs a project entry script."""
        if jobs and self.processes._ancestor_match(pid, jobs, parents) is not None:
            return True

        return bool(tokens) and os.path.basename(tokens[0]).startswith("python") and self.processes.script_of(pid, tokens) is not None

    def targets(self) -> list[int]:
        """Returns the pids the nuke and the throttle act on, never the server's own ancestor line."""
        spared                  = self._spared_pids()
        jobs                    = self.processes.running_pids()
        parents                 : dict[int, int] = {}

        return sorted(pid for pid, tokens in self._user_processes().items() if pid not in spared and self._is_target(pid, tokens, jobs, parents))

    def _terminate(self, targets: Sequence[int], sig: signal.Signals) -> int:
        """Sends a signal to each target and returns how many accepted it."""
        hit = 0
        for pid in targets:
            try:
                os.kill(pid, sig)
                hit += 1
            except (ProcessLookupError, PermissionError):
                continue
        return hit

    def _alive(self, targets: Sequence[int]) -> list[int]:
        """Returns the targets that still have a /proc entry."""
        return [pid for pid in targets if os.path.exists(f"{self.settings.proc_root}/{pid}")]

    def nuke(self, grace: float = process_nuke_settings.default_grace_s) -> dict[str, object]:
        """Clears the queue and terminates every target, escalating to SIGKILL after the grace period."""
        cancelled = self.processes.clear_queue()
        targets   = self.targets()

        if not targets:
            self.logger.muted("nuke requested, no job processes to stop")
            return {"ok": True, "cancelled": cancelled, "signalled": 0, "killed": 0}

        for record in self.processes.list_jobs():
            if record["status"] == "running":
                with self.processes.lock:
                    known = self.processes.jobs.get(str(record["job_id"]))
                    if known is not None:
                        known["stopped"] = True

        signalled = self._terminate(targets, signal.SIGTERM)
        self.logger.error(f"NUKE: SIGTERM sent to {signalled} of {len(targets)} job processes")

        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            if not self._alive(targets):
                return {"ok": True, "cancelled": cancelled, "signalled": signalled, "killed": 0}
            time.sleep(self.settings.poll_s)

        stubborn = self._alive(targets)
        killed   = self._terminate(stubborn, signal.SIGKILL)
        self.logger.error(f"NUKE: SIGKILL sent to {killed} surviving job processes")

        return {"ok": True, "cancelled": cancelled, "signalled": signalled, "killed": killed}


class ServerDetacher:
    """Moves the web server off its terminal and login session without restarting it.

    Attributes:
        paths        : Project paths supplying the logs directory and the served root.
        logger       : Console logger, silenced once the server is detached.
        settings     : Timeouts, log filename and signal shield settings.
        log_path     : File the server's output continues into after detaching.
        scope        : Transient systemd user scope now holding the process, empty until the escape succeeded.
        shield_error : Reason the session escape or lingering failed, empty when fully shielded.
        requested    : Set to ask the main thread to detach or to shut down.
        applied      : Set once the redirection has taken effect.
        stopping     : Set to make the wait loop return instead of detaching.
    """

    def __init__(self, paths: ProjectPaths, logger: WebLogger, settings: ServerDetacherSettings = server_detacher_settings) -> None:
        """Resolves the detached log path and creates the coordination events."""
        self.paths        = paths
        self.logger       = logger
        self.settings     = settings
        self.log_path     = paths.logs_dir / settings.log_name
        self.scope        = ""
        self.shield_error = ""
        self.requested    = threading.Event()
        self.applied      = threading.Event()
        self.stopping     = threading.Event()

    def state(self) -> dict[str, object]:
        """Returns the detach flag, pid, log file, holding scope and any shield failure."""
        return {"detached": self.applied.is_set(), "pid": os.getpid(), "log_path": str(self.log_path), "scope": self.scope, "shield_error": self.shield_error}

    def detach(self) -> dict[str, object]:
        """Asks the main thread to detach the server and waits for it to take effect."""
        if not self.applied.is_set():
            self.requested.set()
            if not self.applied.wait(self.settings.apply_timeout_s):
                return {"ok": False, "error": "detach was not applied by the main thread"}
        return {"ok": True, **self.state()}

    def _served_root(self, argv: Sequence[bytes]) -> Path | None:
        """Returns the repository root a console command line serves, or None for any other process."""
        parts = [part.decode(errors="replace") for part in argv if part]
        if not any(part.endswith("serve.py") and Path(part).resolve() == self.settings.serve_script for part in parts):
            return None

        for index, part in enumerate(parts):
            if part == "--root" and index + 1 < len(parts):
                return Path(parts[index + 1]).resolve()
            if part.startswith("--root="):
                return Path(part[len("--root=") :]).resolve()

        return self.settings.serve_script.parent.parent

    def sibling_pids(self) -> list[int]:
        """Returns the pids of every other console server of this user serving the same root."""
        own        = os.getpid()
        uid        = os.getuid()
        pids       : list[int] = []

        for entry in os.listdir(self.settings.proc_root):
            if not entry.isdigit() or int(entry) == own:
                continue

            pid = int(entry)
            try:
                if os.stat(f"{self.settings.proc_root}/{pid}").st_uid != uid:
                    continue
                argv = Path(f"{self.settings.proc_root}/{pid}/cmdline").read_bytes().split(b"\0")
            except OSError:
                continue

            if self._served_root(argv) == self.paths.repo_root:
                pids.append(pid)

        return sorted(pids)

    def kill_siblings(self) -> list[int]:
        """Force-kills every other console server on this root and returns the pids that received the signal."""
        killed: list[int] = []

        for pid in self.sibling_pids():
            try:
                os.kill(pid, signal.SIGKILL)
                killed.append(pid)
            except ProcessLookupError:
                continue

        if killed:
            self.logger.warning(f"kill front end: SIGKILL sent to {len(killed)} other console server(s) on this root, pids {', '.join(map(str, killed))}")

        return killed

    def shutdown(self) -> None:
        """Wakes the main thread's wait loop and asks it to return so the server can exit."""
        self.stopping.set()
        self.requested.set()

    def _shield_handler(self, signum: int, frame: FrameType | None) -> None:
        """Logs and discards a termination signal instead of letting it stop the server."""
        self.logger.warning(f"{signal.Signals(signum).name} ignored by the keep-alive shield; stop the server through the console's kill front end button or SIGKILL")

    def _wait_for_scope(self, scope: str) -> bool:
        """Polls `/proc/self/cgroup` until the process lands in `scope`, recording any error."""
        deadline = time.monotonic() + self.settings.escape_timeout_s
        while True:
            try:
                cgroup_text = self.settings.cgroup_path.read_text()
            except OSError as exc:
                self.shield_error = f"failed to read /proc/self/cgroup: {exc}"
                self.logger.error(self.shield_error)
                return False

            if scope in cgroup_text:
                return True
            if time.monotonic() > deadline:
                self.shield_error = f"session escape did not land within {self.settings.escape_timeout_s:.0f}s: process still in {cgroup_text.strip()}"
                self.logger.error(self.shield_error)
                return False
            time.sleep(self.settings.escape_poll_s)

    def _enable_linger(self) -> None:
        """Enables systemd user lingering so the transient scope survives logout."""
        try:
            linger = subprocess.run(["loginctl", "enable-linger"], capture_output=True, text=True, timeout=self.settings.cmd_timeout_s)
        except (OSError, subprocess.TimeoutExpired) as exc:
            self.shield_error = f"lingering could not be enabled: {exc}"
            self.logger.error(self.shield_error)
            return
        if linger.returncode != 0:
            self.shield_error = f"lingering could not be enabled: {linger.stderr.strip() or linger.stdout.strip() or f'loginctl exited {linger.returncode}'}"
            self.logger.error(self.shield_error)

    def _escape_session(self) -> None:
        """Moves the process into its own transient systemd user scope and enables lingering."""
        scope = f"{self.settings.scope_prefix}-{os.getpid()}.scope"
        argv  = ["busctl", "--user", "call", "org.freedesktop.systemd1", "/org/freedesktop/systemd1", "org.freedesktop.systemd1.Manager", "StartTransientUnit", "ssa(sv)a(sa(sv))", scope, "fail", "2", "PIDs", "au", "1", str(os.getpid()), "CollectMode", "s", "inactive-or-failed", "0"]

        try:
            moved = subprocess.run(argv, capture_output=True, text=True, timeout=self.settings.cmd_timeout_s)
        except (OSError, subprocess.TimeoutExpired) as exc:
            self.shield_error = f"session escape failed: {exc}"
            self.logger.error(self.shield_error)
            return
        if moved.returncode != 0:
            self.shield_error = f"session escape failed: {moved.stderr.strip() or moved.stdout.strip() or f'busctl exited {moved.returncode}'}"
            self.logger.error(self.shield_error)
            return

        if not self._wait_for_scope(scope):
            return

        self.scope = scope
        self._enable_linger()

    def _apply(self) -> None:
        """Redirects the streams to the log file, shields the termination signals and escapes the login session."""
        self.paths.logs_dir.mkdir(parents=True, exist_ok=True)

        with open(self.log_path, "ab", buffering=0) as handle:
            for signum in self.settings.shielded_signals:
                signal.signal(signum, self._shield_handler)
            os.dup2(handle.fileno(), sys.stdout.fileno())
            os.dup2(handle.fileno(), sys.stderr.fileno())

        with open(os.devnull, "rb") as devnull:
            os.dup2(devnull.fileno(), sys.stdin.fileno())

        self._escape_session()
        self.logger.enabled = False

    def wait_loop(self) -> None:
        """Parks the main thread until it is asked to detach the server or to shut down."""
        while True:
            if not self.requested.wait(self.settings.wake_s):
                continue
            self.requested.clear()
            if self.stopping.is_set():
                self.logger.warning(f"front end shutdown requested from the console (pid {os.getpid()}); running jobs are their own session leaders and keep going")
                return
            if not self.applied.is_set():
                self._apply()
                self.applied.set()
                shield = f"shielded in {self.scope}" if self.scope and not self.shield_error else f"shield incomplete: {self.shield_error}"
                self.logger.warning(f"server detached from the terminal (pid {os.getpid()}), {shield}, output continues in {self.log_path}")
