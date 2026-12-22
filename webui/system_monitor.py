"""Host and GPU monitoring behind the console's server page.

Reads CPU and memory counters from /proc, GPU devices and compute apps from
nvidia-smi, and disk usage of the repository and its runs from du, then
assembles the snapshot the console polls. Background threads keep a rolling
CPU/RAM/GPU history, a persistent 30-day GPU occupancy log and a persistent
host telemetry log alive between snapshots.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import threading
import time
from collections     import deque
from collections.abc import Mapping, Sequence
from dataclasses     import dataclass
from pathlib         import Path

from gpu_activity  import GpuActivityLog
from host_history  import HostHistoryLog
from proc_stats    import CpuCounters, MemInfo, ProcStats
from project_paths import ProjectPaths
from telemetry_log import CpuBusyMeter, TelemetrySampler
from web_logger    import WebLogger


@dataclass(frozen=True)
class GpuProbeSettings:
    """Query columns, widths, cache TTL and timeout for nvidia-smi probes.

    Attributes:
        binary       : Executable name of the NVIDIA management CLI.
        device_query : Comma-separated nvidia-smi fields for per-device telemetry.
        app_query    : Comma-separated nvidia-smi fields for compute processes.
        device_width : Minimum CSV column count expected for a device row.
        app_width    : Minimum CSV column count expected for an app row.
        cache_ttl_s  : Seconds a cached nvidia-smi response stays fresh.
        timeout_s    : Subprocess timeout in seconds for each nvidia-smi call.
    """

    binary       : str   = "nvidia-smi"
    device_query : str   = "index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,uuid"
    app_query    : str   = "pid,used_gpu_memory,gpu_uuid"
    device_width : int   = 9
    app_width    : int   = 3
    cache_ttl_s  : float = 0.5
    timeout_s    : float = 3.0


@dataclass(frozen=True)
class SystemMonitorSettings:
    """Process limit, disk-sweep timings and /proc constants for the host monitor.

    Attributes:
        proc_limit    : Maximum number of owned processes returned in a snapshot.
        du_refresh_s  : Seconds between background `du` disk-usage sweeps.
        du_timeout_s  : Timeout in seconds for one `du` subprocess.
        cmd_max_chars : Maximum command-line characters retained per process row.
        proc_root     : Root directory of the proc filesystem.
        uptime_path   : Path to `/proc/uptime`.
        zombie_state  : Single-letter `/proc/<pid>/stat` state marking a zombie.
        pct_scale     : Multiplier converting a ratio to a percentage.
        pct_decimals  : Rounding precision for CPU percentages.
        encoding      : Character encoding for `/proc` text files.
    """

    proc_limit    : int   = 30
    du_refresh_s  : float = 600.0
    du_timeout_s  : float = 900.0
    cmd_max_chars : int   = 200
    proc_root     : str   = "/proc"
    uptime_path   : str   = "/proc/uptime"
    zombie_state  : str   = "Z"
    pct_scale     : float = 100.0
    pct_decimals  : int   = 1
    encoding      : str   = "utf-8"


@dataclass(frozen=True)
class SystemHistorySettings:
    """Sampling cadence and ring capacity for rolling host history.

    Attributes:
        sample_period_s : Seconds between CPU and RAM samples.
        gpu_period_s    : Seconds between GPU device refreshes.
        max_samples     : Maximum points kept per rolling series.
        label           : Collector label used in sampling failure logs.
        pct_scale       : Multiplier converting a ratio to a percentage.
        pct_decimals    : Rounding precision for percentage series.
    """

    sample_period_s : float = 0.5
    gpu_period_s    : float = 2.0
    max_samples     : int   = 144
    label           : str   = "system history"
    pct_scale       : float = 100.0
    pct_decimals    : int   = 1


gpu_probe_settings      = GpuProbeSettings()
system_monitor_settings = SystemMonitorSettings()
system_history_settings = SystemHistorySettings()


class GpuProbe:
    """Short-lived cache over the two nvidia-smi queries the monitor needs.

    Device and compute-app rows are re-read at most every `cache_ttl_s` seconds,
    and a failing or absent nvidia-smi yields None so callers can treat GPU
    occupancy as unknown rather than empty.

    Attributes:
        logger    : Console logger, warned once per failure and once per recovery.
        settings  : Query columns, cache TTL and timeout settings.
        lock      : Guards the cache and the failure flag.
        cache     : Raw rows per query flag, with the monotonic time they were read at.
        installed : Whether nvidia-smi is on PATH.
        failed    : Whether the last probe failed, used to log state changes only.
    """

    def __init__(self, logger: WebLogger, settings: GpuProbeSettings = gpu_probe_settings) -> None:
        """Stores the logger, creates the cache and records whether nvidia-smi exists."""
        self.logger                                                  = logger
        self.settings                                                = settings
        self.lock                                                    = threading.Lock()
        self.cache: dict[str, tuple[float, list[list[str]] | None]]  = {}
        self.installed                                               = shutil.which(settings.binary) is not None
        self.failed                                                  = False

    def _failed(self, reason: str) -> None:
        """Marks the probe as failing and logs the reason on the first failure only."""
        with self.lock:
            first       = not self.failed
            self.failed = True

        if first:
            self.logger.error(f"{reason}: GPU occupancy is unknown, so the schedule, charity and intrusion checks stand down until it answers again")

    def _recovered(self) -> None:
        """Clears the failure flag and logs recovery when the probe was failing."""
        with self.lock:
            recovered   = self.failed
            self.failed = False

        if recovered:
            self.logger.ok("nvidia-smi answers again, GPU occupancy is known")

    def _rows(self, flag: str, width: int) -> list[list[str]] | None:
        """Runs one nvidia-smi query and returns its rows.

        Args:
            flag  : Query flag passed to nvidia-smi.
            width : Minimum number of cells a row must hold to be kept.

        Returns:
            One list of stripped cells per accepted line, an empty list when nvidia-smi
            is not installed, or None when the call fails or exits non-zero.
        """
        if not self.installed:
            return []

        try:
            out = subprocess.run([self.settings.binary, flag, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=self.settings.timeout_s)
        except (OSError, subprocess.TimeoutExpired) as error:
            self._failed(f"nvidia-smi {flag} did not answer ({error})")
            return None

        if out.returncode != 0:
            self._failed(f"nvidia-smi {flag} exited with code {out.returncode} ({out.stderr.strip() or 'no stderr'})")
            return None

        rows: list[list[str]] = []
        for line in out.stdout.strip().splitlines():
            cells = [cell.strip() for cell in line.split(",")]
            if len(cells) >= width:
                rows.append(cells)

        self._recovered()
        return rows

    def _cached(self, flag: str, width: int) -> list[list[str]] | None:
        """Returns the rows of one query, re-reading them once the cache entry expires."""
        now = time.monotonic()

        with self.lock:
            entry = self.cache.get(flag)
            if entry is not None and now - entry[0] < self.settings.cache_ttl_s:
                return entry[1]

        rows = self._rows(flag, width)

        with self.lock:
            self.cache[flag] = (time.monotonic(), rows)

        return rows

    def devices(self) -> list[list[str]] | None:
        """Returns the cached per-device rows, or None when nvidia-smi does not answer."""
        return self._cached(f"--query-gpu={self.settings.device_query}", self.settings.device_width)

    def apps(self) -> list[list[str]] | None:
        """Returns the cached compute-app rows, or None when nvidia-smi does not answer."""
        return self._cached(f"--query-compute-apps={self.settings.app_query}", self.settings.app_width)


class SystemMonitor:
    """Assembles the host snapshot: CPU, memory, disk, GPUs and processes.

    The sampling threads start with `start`, so a monitor built in a test
    reads the host on demand without background work.

    Attributes:
        paths       : Project paths providing the repository and runs directories measured on disk.
        logger      : Console logger.
        settings    : Process limit, disk-sweep timings and /proc constants.
        lock        : Serialises the CPU and process sampling inside a snapshot.
        probe       : nvidia-smi probe backing the GPU views.
        prev_cpu    : Previous per-core CPU counters, for percentage deltas.
        prev_proc   : Previous per-process CPU jiffies, for percentage deltas.
        prev_proc_t : Monotonic time the process counters were last read at.
        uid         : Numeric user id owning the console.
        user        : Login name of that user.
        clk         : Clock ticks per second used to convert jiffies to CPU time.
        page        : Memory page size in bytes.
        du_usage    : Latest du result in bytes for the repository and its runs directory.
        history     : Rolling CPU, RAM and GPU history sampler.
        activity    : Persistent 30-day per-GPU occupancy log.
        host_hist   : Persistent host telemetry log (CPU, RAM, network, GPU health).
    """

    def __init__(self, paths: ProjectPaths, logger: WebLogger, settings: SystemMonitorSettings = system_monitor_settings) -> None:
        """Reads the host constants and builds the history and telemetry samplers."""
        self.paths                                   = paths
        self.logger                                  = logger
        self.settings                                = settings
        self.lock                                    = threading.Lock()
        self.probe                                   = GpuProbe(logger)
        self.prev_cpu:  dict[str, tuple[int, int]]   = {}
        self.prev_proc: dict[int, int]               = {}
        self.prev_proc_t                             = 0.0
        self.uid                                     = os.getuid()
        self.user                                    = ProcStats.username(self.uid)
        self.clk                                     = os.sysconf("SC_CLK_TCK")
        self.page                                    = os.sysconf("SC_PAGE_SIZE")
        self.du_usage:  dict[str, int | None]        = {"repo": None, "runs": None}
        self.history                                 = SystemHistory(self)
        self.activity                                = GpuActivityLog(self, paths, logger)
        self.host_hist                               = HostHistoryLog(self, paths, logger)

    def _num(self, raw: str) -> int | float | None:
        """Returns an nvidia-smi cell as int or float, None when it is not numeric."""
        try:
            value = float(raw)
        except ValueError:
            return None
        return int(value) if value.is_integer() else value

    def pid_owner(self, pid: int) -> str | None:
        """Returns the login name owning a live pid, None when it is gone or a zombie."""
        try:
            uid = os.stat(f"{self.settings.proc_root}/{pid}").st_uid
        except OSError:
            return None

        stat = ProcStats.stat(pid)
        if stat is None or stat["state"] == self.settings.zombie_state:
            return None

        return ProcStats.username(uid)

    def _pid_cmd(self, pid: int) -> str:
        """Returns the full command line of a pid, empty when it cannot be read."""
        try:
            with open(f"{self.settings.proc_root}/{pid}/cmdline", "rb") as handle:
                raw = handle.read()
        except OSError:
            return ""
        return raw.replace(b"\x00", b" ").decode(errors="replace").strip()

    def _gpu_devices(self) -> list[dict[str, object]] | None:
        """Returns one record per GPU device, or None when occupancy is unknown."""
        rows = self.probe.devices()
        if rows is None:
            return None

        return [
            {
                "index"       : self._num(cells[0]),
                "name"        : cells[1],
                "util"        : self._num(cells[2]),
                "mem_used"    : self._num(cells[3]),
                "mem_total"   : self._num(cells[4]),
                "temp"        : self._num(cells[5]),
                "power"       : self._num(cells[6]),
                "power_limit" : self._num(cells[7]),
                "uuid"        : cells[8],
            }
            for cells in rows
        ]

    def _compute_apps(self) -> dict[str, list[dict[str, object]]] | None:
        """Returns the GPU processes grouped by device uuid, or None when unknown."""
        rows = self.probe.apps()
        if rows is None:
            return None

        grouped: dict[str, list[dict[str, object]]] = {}
        for cells in rows:
            try:
                pid = int(cells[0])
                mem = float(cells[1])
            except ValueError:
                continue

            grouped.setdefault(cells[2], []).append({
                "pid"   : pid,
                "mem"   : mem,
                "owner" : self.pid_owner(pid),
                "cmd"   : self._pid_cmd(pid),
            })

        return grouped

    def gpu_occupancy(self) -> list[dict[str, object]] | None:
        """Returns each GPU device with the processes holding it, None when unknown."""
        apps    = self._compute_apps()
        devices = self._gpu_devices()

        if apps is None or devices is None:
            return None
        return [{**device, "procs": apps.get(str(device["uuid"]), [])} for device in devices]

    def _gpu_mem_by_pid(self, occupancy: Sequence[Mapping[str, object]]) -> dict[int, float]:
        """Returns the GPU memory in MiB held per pid, summed over devices."""
        usage: dict[int, float] = {}
        for device in occupancy:
            for proc in device["procs"]:
                pid        = int(proc["pid"])
                usage[pid] = usage.get(pid, 0.0) + float(proc["mem"])
        return usage

    def _cpu_percents(self) -> tuple[list[float], float]:
        """Returns the per-core busy percentages and the total, against the previous read."""
        cores : list[float] = []
        total = 0.0

        for key, (busy, whole) in CpuCounters.read().items():
            prev               = self.prev_cpu.get(key)
            self.prev_cpu[key] = (busy, whole)

            pct = 0.0
            if prev is not None and whole > prev[1]:
                pct = round(self.settings.pct_scale * (busy - prev[0]) / (whole - prev[1]), self.settings.pct_decimals)

            if key == "cpu":
                total = pct
            else:
                cores.append(pct)

        return cores, total

    def _proc_row(self, pid: int, dt: float, gpu_mem: Mapping[int, float]) -> dict[str, object] | None:
        """Builds one process row for an owned live pid, or None when it is not owned or gone."""
        try:
            if os.stat(f"{self.settings.proc_root}/{pid}").st_uid != self.uid:
                return None
        except OSError:
            return None

        stat = ProcStats.stat(pid)
        if stat is None:
            return None

        prev = self.prev_proc.get(pid)
        cpu  = 0.0
        if prev is not None and self.prev_proc_t > 0 and dt > 0:
            cpu = max(0.0, round(self.settings.pct_scale * (int(stat["jiffies"]) - prev) / self.clk / dt, self.settings.pct_decimals))
        self.prev_proc[pid] = int(stat["jiffies"])

        cmd = self._pid_cmd(pid)
        return {
            "pid"     : pid,
            "state"   : stat["state"],
            "cpu"     : cpu,
            "rss"     : stat["rss"],
            "threads" : stat["threads"],
            "gpu"     : gpu_mem.get(pid, 0),
            "cmd"     : (cmd or str(stat["comm"]))[: self.settings.cmd_max_chars],
        }

    def _procs(self, gpu_mem: Mapping[int, float]) -> list[dict[str, object]]:
        """Returns the busiest processes owned by this user.

        Args:
            gpu_mem : GPU memory in MiB held per pid, from the compute-app query.

        Returns:
            Rows sorted by CPU, then GPU memory, then RSS, with PSS attached.
        """
        now                        = time.monotonic()
        dt                         = now - self.prev_proc_t
        rows: list[dict[str, object]] = []
        seen: set[int]                = set()

        for entry in os.listdir(self.settings.proc_root):
            if not entry.isdigit():
                continue
            pid = int(entry)
            row = self._proc_row(pid, dt, gpu_mem)
            if row is None:
                continue
            seen.add(pid)
            rows.append(row)

        self.prev_proc_t = now
        self.prev_proc   = {p: j for p, j in self.prev_proc.items() if p in seen}

        rows.sort(key=lambda r: (-float(r["cpu"]), -float(r["gpu"]), -int(r["rss"])))
        top = rows[: self.settings.proc_limit]

        for row in top:
            pss        = ProcStats.pss(int(row["pid"]))
            row["pss"] = pss if pss is not None else row["rss"]

        return top

    def _uptime(self) -> float:
        """Returns the host uptime in seconds, 0.0 when /proc/uptime cannot be read."""
        try:
            with open(self.settings.uptime_path, encoding=self.settings.encoding) as handle:
                return float(handle.read().split()[0])
        except (OSError, ValueError, IndexError):
            return 0.0

    def _memory(self) -> dict[str, int]:
        """Returns total and available memory plus swap totals, in bytes."""
        info = MemInfo.fields()
        if not info:
            return {}

        return {
            "total"      : info.get("MemTotal", 0),
            "available"  : info.get("MemAvailable", 0),
            "swap_total" : info.get("SwapTotal", 0),
            "swap_free"  : info.get("SwapFree", 0),
        }

    def _du(self, path: Path) -> int | None:
        """Returns the recursive size of a path in bytes, None when du fails."""
        try:
            out = subprocess.run(["du", "-s", "--block-size=1", str(path)], capture_output=True, text=True, timeout=self.settings.du_timeout_s)
        except (OSError, subprocess.TimeoutExpired):
            return None

        try:
            return int(out.stdout.split()[0])
        except (ValueError, IndexError):
            return None

    def _du_loop(self) -> None:
        """Refreshes the repository and runs disk usage every `du_refresh_s` seconds."""
        while True:
            try:
                self.du_usage["repo"] = self._du(self.paths.repo_root)
                self.du_usage["runs"] = self._du(self.paths.runs_dir)
            except Exception as error:
                self.logger.error(f"disk usage sweep failed: {error}")

            time.sleep(self.settings.du_refresh_s)

    def _disk(self) -> dict[str, object]:
        """Returns filesystem totals for the repository plus the latest du usage of the repository and its runs, in bytes."""
        try:
            usage = shutil.disk_usage(self.paths.repo_root)
        except OSError:
            return {}

        return {
            "path"      : str(self.paths.repo_root),
            "total"     : usage.total,
            "used"      : usage.used,
            "free"      : usage.free,
            "repo_path" : str(self.paths.repo_root),
            "repo_used" : self.du_usage["repo"],
            "runs_path" : str(self.paths.runs_dir),
            "runs_used" : self.du_usage["runs"],
        }

    def _gpu_card(self, device: Mapping[str, object]) -> dict[str, object]:
        """Formats one GPU device record with holder ownership flags for the snapshot."""
        mine               = False
        others             = False
        stale              = False
        holders            : list[str] = []

        for proc in device["procs"]:
            owner = proc["owner"]
            if owner is None:
                stale = True
            elif owner == self.user:
                mine = True
                if owner not in holders:
                    holders.append(owner)
            else:
                others = True
                if owner not in holders:
                    holders.append(owner)

        return {
            "index"       : device["index"],
            "name"        : device["name"],
            "util"        : device["util"],
            "mem_used"    : device["mem_used"],
            "mem_total"   : device["mem_total"],
            "temp"        : device["temp"],
            "power"       : device["power"],
            "power_limit" : device["power_limit"],
            "mine"        : mine,
            "others"      : others,
            "stale"       : stale,
            "holders"     : holders,
        }

    def _gpu_cards(self, occupancy: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
        """Returns one card per GPU with its telemetry and who is holding it."""
        return [self._gpu_card(device) for device in occupancy]

    def snapshot(self) -> dict[str, object]:
        """Returns the full host snapshot the console polls.

        Returns:
            Payload with host name and user, uptime in seconds, CPU count, total and
            per-core percentages and load averages, memory and disk usage, the GPU cards
            with a `gpus_known` flag that is False when nvidia-smi did not answer, the
            busiest owned processes and the rolling history.
        """
        occupancy = self.gpu_occupancy()
        known     = occupancy is not None
        gpu_mem   = self._gpu_mem_by_pid(occupancy) if known else {}

        with self.lock:
            cores, total = self._cpu_percents()
            procs        = self._procs(gpu_mem)

        return {
            "host"       : socket.gethostname(),
            "user"       : self.user,
            "uptime"     : self._uptime(),
            "cpu"        : {"count": os.cpu_count() or len(cores), "total": total, "cores": cores, "load": list(os.getloadavg())},
            "mem"        : self._memory(),
            "disk"       : self._disk(),
            "gpus"       : self._gpu_cards(occupancy) if known else [],
            "gpus_known" : known,
            "procs"      : procs,
            "history"    : self.history.state(),
        }

    def start(self) -> None:
        """Starts the disk, history, GPU activity and host telemetry sampling threads."""
        threading.Thread(target=self._du_loop, daemon=True).start()
        threading.Thread(target=self.history.sample_loop, daemon=True).start()
        threading.Thread(target=self.activity.sample_loop, daemon=True).start()
        threading.Thread(target=self.host_hist.sample_loop, daemon=True).start()


class SystemHistory(TelemetrySampler):
    """Rolling CPU, RAM and per-GPU history sampled in the background.

    Keeps at most `max_samples` points per series at `sample_period_s` spacing,
    refreshing the GPU devices only every `gpu_period_s` seconds.

    Attributes:
        monitor         : Host monitor providing the counters.
        logger          : Console logger.
        settings        : Sampling cadence and ring capacity settings.
        sample_period_s : Background loop sleep period in seconds.
        label           : Collector label used in sampling failure logs.
        lock            : Guards the series against concurrent readers.
        cpu_meter       : CPU busy-percentage meter over successive /proc/stat readings.
        cpu             : Recent total CPU busy percentages.
        ram             : Recent used-memory percentages.
        gpus            : Per-device utilisation and memory-percentage series, keyed by index.
        devices         : Last GPU device read, reused between GPU refreshes.
        devices_at      : Monotonic time of that read.
    """

    def __init__(self, monitor: SystemMonitor, settings: SystemHistorySettings = system_history_settings) -> None:
        """Stores the monitor and creates the empty bounded series."""
        self.monitor                                            = monitor
        self.logger                                             = monitor.logger
        self.settings                                           = settings
        self.sample_period_s                                    = settings.sample_period_s
        self.label                                              = settings.label
        self.lock                                               = threading.Lock()
        self.cpu_meter                                          = CpuBusyMeter()
        self.cpu:        deque[float]                           = deque(maxlen=settings.max_samples)
        self.ram:        deque[float]                           = deque(maxlen=settings.max_samples)
        self.gpus:       dict[str, dict[str, deque[float]]]     = {}
        self.devices:    list[dict[str, object]] | None         = None
        self.devices_at: float | None                           = None

    def _ram_percent(self) -> float:
        """Returns the used share of total memory as a percentage."""
        mem = self.monitor._memory()
        if not mem.get("total"):
            return 0.0
        return round(self.settings.pct_scale * (mem["total"] - mem["available"]) / mem["total"], self.settings.pct_decimals)

    def _devices(self) -> list[dict[str, object]] | None:
        """Returns the GPU devices, re-reading them at most every `gpu_period_s` seconds."""
        now = time.monotonic()
        if self.devices_at is not None and now - self.devices_at < self.settings.gpu_period_s:
            return self.devices

        self.devices_at = now
        self.devices    = self.monitor._gpu_devices()
        return self.devices

    def _track(self, key: str) -> dict[str, deque[float]]:
        """Returns the utilisation and memory series of one GPU index, creating them once."""
        return self.gpus.setdefault(key, {"util": deque(maxlen=self.settings.max_samples), "mem": deque(maxlen=self.settings.max_samples)})

    def sample(self) -> None:
        """Appends one CPU, RAM and per-GPU point, padding unseen GPUs with zeros."""
        cpu     = self.cpu_meter.percent()
        ram     = self._ram_percent()
        devices = self._devices()

        with self.lock:
            self.cpu.append(cpu)
            self.ram.append(ram)

            if devices is None:
                return

            sampled: set[str] = set()
            for device in devices:
                if device["index"] is None:
                    continue

                key   = str(device["index"])
                track = self._track(key)
                util  = float(device["util"]) if device["util"] is not None else 0.0
                mpct  = round(self.settings.pct_scale * device["mem_used"] / device["mem_total"], self.settings.pct_decimals) if device["mem_total"] and device["mem_used"] is not None else 0.0
                track["util"].append(util)
                track["mem"].append(mpct)
                sampled.add(key)

            for key, track in self.gpus.items():
                if key not in sampled:
                    track["util"].append(0.0)
                    track["mem"].append(0.0)

    def state(self) -> dict[str, object]:
        """Returns the sampling period, capacity and the current CPU, RAM and GPU series."""
        with self.lock:
            return {
                "period_s"    : self.settings.sample_period_s,
                "max_samples" : self.settings.max_samples,
                "cpu"         : list(self.cpu),
                "ram"         : list(self.ram),
                "gpus"        : {key: {"util": list(track["util"]), "mem": list(track["mem"])} for key, track in self.gpus.items()},
            }
