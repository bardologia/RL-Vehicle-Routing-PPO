"""Background host and GPU resource monitor with TensorBoard publishing and threshold warnings."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from dataclasses     import dataclass
from pathlib         import Path
from types           import TracebackType

import psutil
import torch

from configuration.monitor import MonitorConfig
from tools.tracker         import Tracker


@dataclass(frozen=True)
class MonitorConstants:
    """Metric names, unit conversion factors and scope labels used by `ResourceMonitor`.

    Attributes:
        tb_scalars          : Host scalar names forwarded to TensorBoard.
        tb_gpu_scalars      : Per-GPU scalar suffixes forwarded to TensorBoard.
        peak_keys           : Metric keys tracked for run-long peak usage.
        shm_path            : Filesystem path inspected for shared memory usage.
        bytes_per_gb        : Number of bytes in one gibibyte.
        bytes_per_mb        : Number of bytes in one mebibyte.
        min_dt_s            : Minimum elapsed time floor when computing disk throughput.
        min_join_timeout_s  : Minimum seconds to wait when joining the polling thread.
        join_timeout_factor : Multiplier applied to the poll interval for thread join timeout.
        pct_scale           : Factor converting a ratio to a percentage.
        system_scope        : TensorBoard scope for system metrics.
        peak_prefix         : TensorBoard prefix for peak system metrics.
        thread_name         : Name assigned to the background polling daemon thread.
        pct_suffix          : Suffix identifying percentage-valued peak metrics.
        pct_unit            : Display unit for percentage peak metrics.
        gb_unit             : Display unit for gigabyte peak metrics.
    """

    tb_scalars          : tuple[str, ...] = ("ram_pct", "proc_rss_gb", "swap_pct", "shm_pct", "cpu_pct", "proc_cpu_pct", "disk_read_mb_s", "disk_write_mb_s", "vram_used_gb", "vram_pct")
    tb_gpu_scalars      : tuple[str, ...] = ("vram_pct", "vram_used_gb", "alloc_gb", "reserved_gb")
    peak_keys           : tuple[str, ...] = ("ram_used_gb", "ram_pct", "proc_rss_gb", "swap_used_gb", "shm_used_gb", "vram_used_gb", "vram_pct")
    shm_path            : str             = "/dev/shm"
    bytes_per_gb        : float           = 1024.0 ** 3
    bytes_per_mb        : float           = 1024.0 ** 2
    min_dt_s            : float           = 1e-6
    min_join_timeout_s  : float           = 5.0
    join_timeout_factor : float           = 2.0
    pct_scale           : float           = 100.0
    system_scope        : str             = "system"
    peak_prefix         : str             = "peak"
    thread_name         : str             = "ResourceMonitor"
    pct_suffix          : str             = "_pct"
    pct_unit            : str             = "%"
    gb_unit             : str             = "GB"


monitor_constants = MonitorConstants()


class ResourceMonitor:
    """Polls host RAM, swap, CPU, disk, shared memory and GPU VRAM on a daemon thread.

    Attributes:
        config      : Resource monitoring thresholds and polling interval.
        logger      : Optional logger receiving startup tables, threshold warnings and peak summaries.
        tracker     : Optional tracker receiving TensorBoard system scalars.
        step_getter : Zero-argument callable returning the current global step for TensorBoard writes.
        peak        : Highest observed values for the tracked peak metrics.
    """

    def __init__(self, config: MonitorConfig, logger: object | None = None, tracker: Tracker | None = None, step_getter: Callable[[], int] | None = None) -> None:
        """Initializes monitoring configuration, process handles, GPU state and peak accumulators.

        Args:
            config      : Monitoring configuration dataclass.
            logger      : Optional logger instance.
            tracker     : Optional TensorBoard tracker instance.
            step_getter : Optional callable returning the current global step.
        """
        self.config      = config
        self.logger      = logger
        self.tracker     = tracker
        self.step_getter = step_getter or (lambda: self.tracker.current_step if self.tracker is not None else 0)

        self._load_config()
        self._init_process()
        self._init_gpu()
        self._init_disk_tracking()
        self._init_threading()
        self._init_peak_tracking()

    def _load_config(self) -> None:
        """Copies typed configuration values onto instance attributes."""
        self.enabled         = bool(self.config.enabled)
        self.interval        = float(self.config.poll_interval_sec)
        self.log_to_tb       = bool(self.config.log_to_tensorboard)
        self.warn_ram_pct    = float(self.config.warn_ram_pct)
        self.warn_vram_pct   = float(self.config.warn_vram_pct)
        self.warn_swap_pct   = float(self.config.warn_swap_pct)
        self.warn_shm_pct    = float(self.config.warn_shm_pct)
        self.warn_cooldown_s = float(self.config.warn_cooldown_sec)

    def _init_process(self) -> None:
        """Captures the current process handle and primes psutil CPU percentage counters."""
        self.process = psutil.Process(os.getpid())
        self.process.cpu_percent(None)
        psutil.cpu_percent(None, percpu=False)

    def _init_gpu(self) -> None:
        """Detects CUDA availability and visible GPU count."""
        self._cuda_ok   = torch.cuda.is_available()
        self._gpu_count = torch.cuda.device_count() if self._cuda_ok else 0

    def _init_disk_tracking(self) -> None:
        """Snapshots baseline disk I/O counters and timestamp."""
        self._last_disk_io = psutil.disk_io_counters()
        self._last_disk_t  = time.time()

    def _init_threading(self) -> None:
        """Initializes thread coordination primitives and warning cooldown tracking."""
        self._stop_evt    : threading.Event          = threading.Event()
        self._thread      : threading.Thread | None  = None
        self._sample_idx  : int                      = 0
        self._last_warn_t : dict[str, float]         = {}

    def _init_peak_tracking(self) -> None:
        """Initializes all tracked peak metrics to zero."""
        self.peak: dict[str, float] = {key: 0.0 for key in monitor_constants.peak_keys}

    def _sample_ram_metrics(self, metrics: dict[str, float]) -> None:
        """Records host virtual memory statistics into `metrics`."""
        vm = psutil.virtual_memory()
        metrics["ram_used_gb"]      = self._bytes_to_gb(vm.used)
        metrics["ram_available_gb"] = self._bytes_to_gb(vm.available)
        metrics["ram_total_gb"]     = self._bytes_to_gb(vm.total)
        metrics["ram_pct"]          = float(vm.percent)

    def _sample_swap_metrics(self, metrics: dict[str, float]) -> None:
        """Records host swap usage statistics into `metrics`."""
        sm = psutil.swap_memory()
        metrics["swap_used_gb"] = self._bytes_to_gb(sm.used)
        metrics["swap_pct"]     = float(sm.percent)

    def _sample_process_memory_metrics(self, metrics: dict[str, float]) -> None:
        """Records current process RSS and VMS in gigabytes."""
        mi                     = self.process.memory_info()
        metrics["proc_rss_gb"] = self._bytes_to_gb(mi.rss)
        metrics["proc_vms_gb"] = self._bytes_to_gb(mi.vms)

    def _sample_process_stats(self, metrics: dict[str, float]) -> None:
        """Records process thread count and open file descriptor count when supported."""
        metrics["proc_num_threads"] = float(self.process.num_threads())
        if hasattr(self.process, "num_fds"):
            metrics["proc_num_fds"] = float(self.process.num_fds())

    def _sample_cpu_metrics(self, metrics: dict[str, float]) -> None:
        """Records host and process CPU percentages and POSIX load averages."""
        metrics["cpu_pct"]      = float(psutil.cpu_percent(None, percpu=False))
        metrics["proc_cpu_pct"] = float(self.process.cpu_percent(None))
        if hasattr(os, "getloadavg"):
            la1, la5, la15         = os.getloadavg()
            metrics["loadavg_1m"]  = float(la1)
            metrics["loadavg_5m"]  = float(la5)
            metrics["loadavg_15m"] = float(la15)

    def _get_shm_usage(self) -> tuple[float, float]:
        """Returns shared memory usage as (used_gb, percent), or zeros when unavailable."""
        shm_path = Path(monitor_constants.shm_path)
        if not shm_path.exists():
            return 0.0, 0.0
        usage = psutil.disk_usage(str(shm_path))
        return self._bytes_to_gb(usage.used), float(usage.percent)

    def _sample_shm_metrics(self, metrics: dict[str, float]) -> None:
        """Records shared memory usage into `metrics`."""
        shm_used_gb, shm_pct   = self._get_shm_usage()
        metrics["shm_used_gb"] = shm_used_gb
        metrics["shm_pct"]     = shm_pct

    def _sample_disk_io_metrics(self, metrics: dict[str, float]) -> None:
        """Computes read and write disk throughput in MB/s since the previous sample."""
        now = time.time()
        io  = psutil.disk_io_counters()
        dt  = max(now - self._last_disk_t, monitor_constants.min_dt_s)
        if io is not None and self._last_disk_io is not None:
            metrics["disk_read_mb_s"]  = (io.read_bytes - self._last_disk_io.read_bytes) / dt / monitor_constants.bytes_per_mb
            metrics["disk_write_mb_s"] = (io.write_bytes - self._last_disk_io.write_bytes) / dt / monitor_constants.bytes_per_mb
        self._last_disk_io = io
        self._last_disk_t  = now

    def _sample_gpu_metrics(self, metrics: dict[str, float]) -> tuple[float, float]:
        """Records per-GPU VRAM usage and returns aggregate (used_gb, total_gb)."""
        gpu_used  = 0.0
        gpu_total = 0.0

        for i in range(self._gpu_count):
            free, total = torch.cuda.mem_get_info(i)
            used        = total - free
            used_gb     = self._bytes_to_gb(used)
            total_gb    = self._bytes_to_gb(total)

            metrics[f"gpu{i}_vram_used_gb"]  = used_gb
            metrics[f"gpu{i}_vram_free_gb"]  = self._bytes_to_gb(free)
            metrics[f"gpu{i}_vram_total_gb"] = total_gb
            metrics[f"gpu{i}_vram_pct"]      = monitor_constants.pct_scale * used / max(total, 1)
            metrics[f"gpu{i}_alloc_gb"]      = self._bytes_to_gb(torch.cuda.memory_allocated(i))
            metrics[f"gpu{i}_reserved_gb"]   = self._bytes_to_gb(torch.cuda.memory_reserved(i))
            metrics[f"gpu{i}_max_alloc_gb"]  = self._bytes_to_gb(torch.cuda.max_memory_allocated(i))

            gpu_used  += used_gb
            gpu_total += total_gb

        return gpu_used, gpu_total

    @staticmethod
    def _bytes_to_gb(value: float) -> float:
        """Converts a byte count into gibibytes."""
        return float(value) / monitor_constants.bytes_per_gb

    def _update_peak_metrics(self, metrics: dict[str, float]) -> None:
        """Updates run-long peak records with any higher values from `metrics`."""
        for key in list(self.peak.keys()):
            if key in metrics and metrics[key] > self.peak[key]:
                self.peak[key] = float(metrics[key])

    def _maybe_warn(self, key: str, message: str) -> None:
        """Logs a warning for `key` if the per-key cooldown period has elapsed."""
        if self.logger is None:
            return

        now  = time.time()
        last = self._last_warn_t.get(key, 0.0)
        if now - last < self.warn_cooldown_s:
            return

        self._last_warn_t[key] = now
        self.logger.warning(f"[ResourceMonitor] {message}")

    def _check_warnings(self, metrics: dict[str, float]) -> None:
        """Checks sampled resource percentages against configured warning thresholds."""
        if metrics["ram_pct"] >= self.warn_ram_pct:
            self._maybe_warn("ram", f"RAM usage {metrics['ram_pct']:.1f}% ({metrics['ram_used_gb']:.2f}/{metrics['ram_total_gb']:.2f} GB) >= threshold {self.warn_ram_pct:.1f}% (proc RSS {metrics.get('proc_rss_gb', 0.0):.2f} GB, shm {metrics['shm_used_gb']:.2f} GB)")

        if metrics["vram_pct"] >= self.warn_vram_pct and metrics["vram_used_gb"] > 0.0:
            self._maybe_warn("vram", f"VRAM usage {metrics['vram_pct']:.1f}% ({metrics['vram_used_gb']:.2f} GB) >= threshold {self.warn_vram_pct:.1f}%")

        if metrics["swap_pct"] >= self.warn_swap_pct:
            self._maybe_warn("swap", f"Swap usage {metrics['swap_pct']:.1f}% ({metrics['swap_used_gb']:.2f} GB) >= threshold {self.warn_swap_pct:.1f}%")

        if metrics["shm_pct"] >= self.warn_shm_pct:
            self._maybe_warn("shm", f"/dev/shm usage {metrics['shm_pct']:.1f}% ({metrics['shm_used_gb']:.2f} GB) >= threshold {self.warn_shm_pct:.1f}% (DataLoader workers may exhaust shared memory)")

    def sample(self) -> dict[str, float]:
        """Collects one snapshot of host and GPU metrics, updates peaks and checks warnings.

        Returns:
            Mapping of metric names to floating-point readings.
        """
        metrics: dict[str, float] = {}

        self._sample_ram_metrics(metrics)
        self._sample_swap_metrics(metrics)
        self._sample_process_memory_metrics(metrics)
        self._sample_process_stats(metrics)
        self._sample_cpu_metrics(metrics)
        self._sample_shm_metrics(metrics)
        self._sample_disk_io_metrics(metrics)

        gpu_used, gpu_total = self._sample_gpu_metrics(metrics)

        metrics["vram_used_gb"] = gpu_used
        metrics["vram_pct"]     = (monitor_constants.pct_scale * gpu_used / gpu_total) if gpu_total > 0 else 0.0

        self._update_peak_metrics(metrics)
        self._check_warnings(metrics)

        return metrics

    def _tb_metrics(self, metrics: dict[str, float]) -> dict[str, float]:
        """Filters sampled metrics down to the subset published to TensorBoard."""
        allowed = set(monitor_constants.tb_scalars)
        for i in range(self._gpu_count):
            allowed.update(f"gpu{i}_{suffix}" for suffix in monitor_constants.tb_gpu_scalars)

        return {key: value for key, value in metrics.items() if key in allowed}

    def _publish(self, metrics: dict[str, float]) -> None:
        """Publishes filtered system metrics to TensorBoard when enabled and active."""
        if not (self.log_to_tb and self.tracker is not None and self.tracker.active):
            return

        self.tracker.log_metrics(monitor_constants.system_scope, self._tb_metrics(metrics), int(self.step_getter() or 0))

    def _run(self) -> None:
        """Polling loop executed on the background daemon thread until stopped."""
        while not self._stop_evt.is_set():
            try:
                metrics = self.sample()
                self._publish(metrics)
                self._sample_idx += 1
            except Exception as exc:
                if self.logger is not None:
                    self.logger.warning(f"[ResourceMonitor] sample failed: {exc}")

            self._stop_evt.wait(self.interval)

    def _log_startup_info(self) -> None:
        """Logs the active monitoring configuration table when a logger is attached."""
        if self.logger is None:
            return

        self.logger.section("[Resource Monitor]")
        self.logger.kv_table({
            "Enabled"         : True,
            "Poll interval"   : f"{self.interval:.1f} s",
            "CUDA available"  : f"{self._cuda_ok} ({self._gpu_count} GPUs)",
            "TB logging"      : self.log_to_tb,
            "Warn thresholds" : f"RAM>={self.warn_ram_pct:.0f}%  VRAM>={self.warn_vram_pct:.0f}%  SWAP>={self.warn_swap_pct:.0f}%  SHM>={self.warn_shm_pct:.0f}%",
        })

    def start(self) -> None:
        """Starts the background resource polling thread when monitoring is enabled."""
        if not self.enabled:
            if self.logger is not None:
                self.logger.subsection("[ResourceMonitor] disabled by config")
            return

        if self._thread is not None and self._thread.is_alive():
            return

        self._log_startup_info()

        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run, name=monitor_constants.thread_name, daemon=True)
        self._thread.start()

    def _stop_thread(self) -> None:
        """Signals the background thread to stop and waits for it to join."""
        if self._thread is None:
            return

        self._stop_evt.set()
        self._thread.join(timeout=max(self.interval * monitor_constants.join_timeout_factor, monitor_constants.min_join_timeout_s))
        self._thread = None

    def _publish_peaks(self) -> None:
        """Writes accumulated peak metrics to TensorBoard when a tracker is active."""
        if not (self.tracker is not None and self.tracker.active):
            return

        with self.tracker.scope(monitor_constants.system_scope):
            self.tracker.log_metrics(monitor_constants.peak_prefix, self.peak, int(self.step_getter() or 0))

    def _log_peak_metrics(self) -> None:
        """Logs a formatted summary table of run-long peak resource metrics."""
        if self.logger is None:
            return

        peaks: dict[str, object] = {}
        for key, value in self.peak.items():
            unit                 = monitor_constants.pct_unit if key.endswith(monitor_constants.pct_suffix) else monitor_constants.gb_unit
            peaks[f"peak {key}"] = f"{value:.2f} {unit}"
        peaks["Total samples"] = self._sample_idx

        self.logger.section("[Resource Monitor - Peaks]")
        self.logger.kv_table(peaks)

    def stop(self) -> None:
        """Stops the polling thread, publishes peaks to TensorBoard and logs the peak summary."""
        self._stop_thread()
        self._publish_peaks()
        self._log_peak_metrics()

    def __enter__(self) -> ResourceMonitor:
        """Starts monitoring on context entry and returns self."""
        self.start()
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None) -> bool:
        """Stops monitoring on context exit without suppressing exceptions."""
        self.stop()
        return False
