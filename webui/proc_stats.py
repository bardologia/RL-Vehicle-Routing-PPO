"""Thin /proc readers for host memory, CPU counters and per-process statistics.

Every reader returns None or an empty container when the kernel file is
unreadable or a process has already exited, so callers can sample a moving
process table without racing it.
"""

from __future__ import annotations

import os
import pwd
import threading
import time
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ProcSpec:
    """Kernel /proc paths, field indices and unit conversion constants.

    Attributes:
        proc_root        : Root directory of the proc filesystem.
        meminfo_path     : Path to host memory summary counters.
        stat_path        : Path to aggregate and per-core CPU jiffy counters.
        encoding         : Character encoding for /proc text files.
        kib_bytes        : Number of bytes in one kibibyte.
        pct_scale        : Multiplier converting a ratio to a percentage.
        cpu_jiffy_end    : Slice end index covering the eight jiffy columns in /proc/stat.
        cpu_idle_idx     : Index of idle jiffies in the parsed CPU row.
        cpu_iowait_idx   : Index of iowait jiffies in the parsed CPU row.
        stat_utime_idx   : Index of user jiffies after the command name in /proc/<pid>/stat.
        stat_stime_idx   : Index of system jiffies after the command name in /proc/<pid>/stat.
        stat_threads_idx : Index of thread count after the command name in /proc/<pid>/stat.
        stat_start_idx   : Index of start time in clock ticks after the command name.
        stat_rss_idx     : Index of resident set size in pages after the command name.
        page_size        : Host memory page size in bytes.
    """

    proc_root        : str   = "/proc"
    meminfo_path     : str   = "/proc/meminfo"
    stat_path        : str   = "/proc/stat"
    encoding         : str   = "utf-8"
    kib_bytes        : int   = 1024
    pct_scale        : float = 100.0
    cpu_jiffy_end    : int   = 9
    cpu_idle_idx     : int   = 3
    cpu_iowait_idx   : int   = 4
    stat_utime_idx   : int   = 11
    stat_stime_idx   : int   = 12
    stat_threads_idx : int   = 17
    stat_start_idx   : int   = 19
    stat_rss_idx     : int   = 21
    page_size        : int   = field(default_factory=lambda: os.sysconf("SC_PAGE_SIZE"))


@dataclass(frozen=True)
class PssCacheSettings:
    """TTL and pruning windows for the per-process PSS cache.

    Attributes:
        ttl_s   : Seconds a cached PSS reading stays fresh before re-reading /proc.
        prune_s : Seconds between sweeps that drop stale pids from the cache.
    """

    ttl_s   : float = 5.0
    prune_s : float = 60.0


proc_spec          = ProcSpec()
pss_cache_settings = PssCacheSettings()


class MemInfo:
    """Reads host memory totals from /proc/meminfo."""

    @staticmethod
    def fields() -> dict[str, int]:
        """Returns every /proc/meminfo field in bytes, or an empty dict when unreadable."""
        info: dict[str, int] = {}
        try:
            with open(proc_spec.meminfo_path, encoding=proc_spec.encoding) as handle:
                lines = handle.read().splitlines()
            for line in lines:
                key, _, rest = line.partition(":")
                info[key]    = int(rest.split()[0]) * proc_spec.kib_bytes
        except (OSError, ValueError, IndexError):
            return {}
        return info

    @staticmethod
    def used_percent() -> float | None:
        """Returns memory in use as a percentage of MemTotal, or None when unreadable."""
        info  = MemInfo.fields()
        total = info.get("MemTotal", 0)
        if total <= 0:
            return None
        return proc_spec.pct_scale * (total - info.get("MemAvailable", 0)) / total


class CpuCounters:
    """Reads the cumulative per-CPU jiffy counters from /proc/stat."""

    @staticmethod
    def read() -> dict[str, tuple[int, int]]:
        """Returns busy and total jiffies per CPU line.

        Idle and iowait jiffies are excluded from the busy figure.

        Returns:
            Mapping from CPU name ("cpu", "cpu0", ...) to a (busy, total)
            jiffy pair; empty when /proc/stat is unreadable.
        """
        counters: dict[str, tuple[int, int]] = {}
        try:
            with open(proc_spec.stat_path, encoding=proc_spec.encoding) as handle:
                lines = handle.read().splitlines()
        except OSError:
            return counters

        for line in lines:
            if not line.startswith("cpu"):
                continue
            parts              = line.split()
            vals               = [int(v) for v in parts[1 : proc_spec.cpu_jiffy_end]]
            busy               = sum(vals) - vals[proc_spec.cpu_idle_idx] - vals[proc_spec.cpu_iowait_idx]
            counters[parts[0]] = (busy, sum(vals))

        return counters


class PssCache:
    """Caches proportional set size readings, which are expensive to sample per process.

    Attributes:
        settings : TTL and pruning window configuration.
        lock     : Guards the entry table against concurrent samplers.
        entries  : Mapping from pid to a (monotonic timestamp, PSS in bytes) pair.
        pruned_t : Monotonic timestamp of the last prune sweep.
    """

    def __init__(self, settings: PssCacheSettings = pss_cache_settings) -> None:
        """Creates an empty cache with no entries and no prune history."""
        self.settings                                   = settings
        self.lock                                       = threading.Lock()
        self.entries: dict[int, tuple[float, int | None]] = {}
        self.pruned_t                                   = 0.0

    def _read(self, pid: int) -> int | None:
        """Returns the process's PSS in bytes from smaps_rollup, or None when unreadable."""
        try:
            with open(f"{proc_spec.proc_root}/{pid}/smaps_rollup", encoding=proc_spec.encoding) as handle:
                for line in handle:
                    if line.startswith("Pss:"):
                        return int(line.split()[1]) * proc_spec.kib_bytes
        except (OSError, ValueError, IndexError):
            return None
        return None

    def _prune(self, now: float) -> None:
        """Drops entries older than the prune window, at most once per window."""
        if now - self.pruned_t < self.settings.prune_s:
            return

        self.pruned_t = now
        self.entries  = {pid: entry for pid, entry in self.entries.items() if now - entry[0] < self.settings.prune_s}

    def value(self, pid: int) -> int | None:
        """Returns the process's PSS in bytes, re-reading /proc only once the TTL expires.

        Args:
            pid : Process id to sample.

        Returns:
            Proportional set size in bytes, or None when the process is gone or
            its smaps_rollup is not readable.
        """
        now = time.monotonic()

        with self.lock:
            entry = self.entries.get(pid)
            if entry is not None and now - entry[0] < self.settings.ttl_s:
                return entry[1]

        pss = self._read(pid)

        with self.lock:
            self.entries[pid] = (time.monotonic(), pss)
            self._prune(now)

        return pss


_pss_cache = PssCache()


class ProcStats:
    """Per-process readings taken from /proc, with a shared PSS cache."""

    @staticmethod
    def username(uid: int) -> str:
        """Returns the account name for a uid, or the uid as text when it has no entry."""
        try:
            return pwd.getpwuid(uid).pw_name
        except KeyError:
            return str(uid)

    @staticmethod
    def stat(pid: int) -> dict[str, object] | None:
        """Returns the parsed /proc/<pid>/stat fields the console uses.

        Args:
            pid : Process id to read.

        Returns:
            Mapping with the command name, state letter, parent pid, summed
            user and system jiffies, thread count, start time in clock ticks,
            and resident set size in bytes; None when the process is gone.
        """
        try:
            with open(f"{proc_spec.proc_root}/{pid}/stat", encoding=proc_spec.encoding) as handle:
                raw = handle.read()
            close  = raw.rindex(")")
            fields = raw[close + 2 :].split()
            return {
                "comm"    : raw[raw.index("(") + 1 : close],
                "state"   : fields[0],
                "ppid"    : int(fields[1]),
                "jiffies" : int(fields[proc_spec.stat_utime_idx]) + int(fields[proc_spec.stat_stime_idx]),
                "threads" : int(fields[proc_spec.stat_threads_idx]),
                "started" : fields[proc_spec.stat_start_idx],
                "rss"     : int(fields[proc_spec.stat_rss_idx]) * proc_spec.page_size,
            }
        except (OSError, ValueError, IndexError):
            return None

    @staticmethod
    def pss(pid: int) -> int | None:
        """Returns the cached proportional set size of a process in bytes."""
        return _pss_cache.value(pid)

    @staticmethod
    def private(pid: int) -> int | None:
        """Returns the process's private (non-shared) resident memory in bytes, or None."""
        try:
            with open(f"{proc_spec.proc_root}/{pid}/statm", encoding=proc_spec.encoding) as handle:
                parts = handle.read().split()
            resident = int(parts[1])
            shared   = int(parts[2])
        except (OSError, ValueError, IndexError):
            return None
        return max(0, resident - shared) * proc_spec.page_size

    @staticmethod
    def attributed(pid: int) -> int | None:
        """Returns the memory in bytes fairly charged to a process.

        Prefers proportional set size so shared pages are split between the
        processes mapping them, and falls back to private resident memory when
        smaps_rollup is not readable.
        """
        pss = ProcStats.pss(pid)
        if pss is not None:
            return pss
        return ProcStats.private(pid)

    @staticmethod
    def ppid(pid: int) -> int:
        """Returns the parent pid of a process, or 0 when the process is gone."""
        stat = ProcStats.stat(pid)
        return int(stat["ppid"]) if stat is not None else 0


class ProcSweep:
    """Walks the whole /proc process table in one pass."""

    @staticmethod
    def rows() -> list[dict[str, object]]:
        """Returns one row per live process on the host.

        Processes that exit mid-sweep are skipped rather than raising.

        Returns:
            List of mappings with "pid", the owning "uid", the parsed "stat"
            fields, and "attributed" memory in bytes.
        """
        rows: list[dict[str, object]] = []

        for entry in os.listdir(proc_spec.proc_root):
            if not entry.isdigit():
                continue

            pid = int(entry)
            try:
                uid = os.stat(f"{proc_spec.proc_root}/{pid}").st_uid
            except OSError:
                continue

            stat = ProcStats.stat(pid)
            if stat is None:
                continue

            rows.append({"pid": pid, "uid": uid, "stat": stat, "attributed": ProcStats.attributed(pid)})

        return rows
