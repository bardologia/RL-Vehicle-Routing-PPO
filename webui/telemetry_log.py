"""Shared machinery of the background telemetry collectors.

Provides the sampling loop every collector runs, the CPU busy-percentage meter
derived from successive /proc/stat readings, and the bucketed JSONL log that
folds samples into fixed-width buckets persisted atomically across restarts.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Mapping
from dataclasses     import dataclass, field

from proc_stats    import CpuCounters
from project_paths import ProjectPaths
from web_logger    import WebLogger


@dataclass(frozen=True)
class TelemetryLogSettings:
    """Sampling period, bucketing, retention and display spans for telemetry logs.

    Attributes:
        sample_period_s : Seconds between background telemetry samples.
        bucket_s        : Width in seconds of each persisted accumulator bucket.
        retention_s     : Maximum age in seconds of retained buckets.
        spans           : Mapping from view name to (window_s, display_bucket_s) pairs.
        staging_suffix  : Suffix of the temporary file used for atomic JSONL rewrites.
        encoding        : Character encoding for JSONL files.
        pct_scale       : Multiplier converting a ratio to a percentage.
        cpu_decimals    : Rounding precision for CPU busy percentage.
    """

    sample_period_s : float                       = 30.0
    bucket_s        : int                         = 300
    retention_s     : int                         = 30 * 86400
    spans           : dict[str, tuple[int, int]]  = field(default_factory=lambda: {
        "day"   : (86400,      300),
        "week"  : (7 * 86400,  3600),
        "month" : (30 * 86400, 4 * 3600),
    })
    staging_suffix  : str                         = ".tmp"
    encoding        : str                         = "utf-8"
    pct_scale       : float                       = 100.0
    cpu_decimals    : int                         = 1


telemetry_log_settings = TelemetryLogSettings()


class CpuBusyMeter:
    """Total CPU busy percentage between successive /proc/stat readings.

    Attributes:
        prev : Previous aggregate CPU counters, None before the first reading.
    """

    def __init__(self) -> None:
        """Starts without a previous reading."""
        self.prev: tuple[int, int] | None = None

    def percent(self) -> float:
        """Returns the total CPU busy percentage since the previous call, 0.0 on the first."""
        current   = CpuCounters.read().get("cpu")
        prev      = self.prev
        self.prev = current

        if current is None or prev is None or current[1] <= prev[1]:
            return 0.0
        return round(telemetry_log_settings.pct_scale * (current[0] - prev[0]) / (current[1] - prev[1]), telemetry_log_settings.cpu_decimals)


class TelemetrySampler:
    """Background sampling loop shared by the telemetry collectors.

    Subclasses provide a `sample` method, a `sample_period_s` attribute, a
    `label` naming the collector in failure log lines, and a `logger` attribute.
    """

    def sample_loop(self) -> None:
        """Samples every `sample_period_s` seconds forever, logging any sampling failure."""
        while True:
            try:
                self.sample()
            except Exception as error:
                self.logger.error(f"{self.label} sampling failed: {error}")

            time.sleep(self.sample_period_s)


class BucketedTelemetryLog(TelemetrySampler):
    """Fixed-width bucket table persisted as JSONL, shared by the telemetry logs.

    Samples fold into fixed-width buckets keyed by their start time, pruned
    to the configured retention window. Whenever a bucket closes the table is
    written to a staging file and atomically renamed over the JSONL file, so a
    crash mid-write can never leave a truncated file behind for the next start.
    Subclasses build one sample, hand it to `_fold`, and implement `_accumulate`
    to merge it into the payload of the open bucket.

    Attributes:
        monitor         : Host monitor supplying the telemetry.
        logger          : Console logger.
        settings        : Sampling period, bucket width, retention and spans.
        sample_period_s : Background loop sleep period in seconds.
        label           : Collector name printed in sampling failure logs.
        path            : JSONL file holding the persisted buckets.
        lock            : Guards the bucket table against concurrent readers.
        buckets         : Bucket payloads keyed by bucket start time in epoch seconds.
        names           : Last seen device name, keyed by device index as a string.
        open_at         : Start time of the bucket samples are currently folded into.
    """

    def __init__(self, monitor: object, paths: ProjectPaths, logger: WebLogger, file_name: str, label: str, settings: TelemetryLogSettings = telemetry_log_settings) -> None:
        """Loads the persisted buckets and prepares the bucket table.

        Args:
            monitor   : Host monitor supplying the telemetry.
            paths     : Project paths supplying the telemetry directory.
            logger    : Console logger.
            file_name : JSONL filename under `paths.telemetry_dir`.
            label     : Collector label used in error log messages.
            settings  : Sampling, bucketing and retention configuration.
        """
        self.monitor                     = monitor
        self.logger                      = logger
        self.settings                    = settings
        self.sample_period_s             = settings.sample_period_s
        self.label                       = label
        self.path                        = paths.telemetry_dir / file_name
        self.lock                        = threading.Lock()
        self.buckets: dict[int, dict[str, object]] = {}
        self.names:   dict[str, str]               = {}
        self.open_at: int | None                   = None

        self._load()

    def _adopt(self, record: Mapping[str, object]) -> None:
        """Takes the device names out of one reloaded bucket.

        Collectors whose buckets hold no per-device table override this with a
        no-op.

        Args:
            record : One persisted bucket, its start time under "t".
        """
        for key, entry in record["gpus"].items():
            self.names[key] = entry["name"]

    def _load(self) -> None:
        """Reads the persisted buckets, dropping any that fall outside the window."""
        if not self.path.is_file():
            return

        cutoff = time.time() - self.settings.retention_s
        for line in self.path.read_text(encoding=self.settings.encoding).splitlines():
            if not line.strip():
                continue

            record = json.loads(line)
            if record["t"] < cutoff:
                continue

            self.buckets[record["t"]] = {key: value for key, value in record.items() if key != "t"}
            self._adopt(record)

    def _prune(self, now: float) -> None:
        """Drops every bucket that starts before the retention covering the given time."""
        cutoff = now - self.settings.retention_s
        for start in [start for start in self.buckets if start < cutoff]:
            del self.buckets[start]

    def _persist(self) -> None:
        """Atomically rewrites the JSONL file with the buckets currently held in memory."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines   = [json.dumps({"t": start, **bucket}) for start, bucket in sorted(self.buckets.items())]
        staging = self.path.with_suffix(self.settings.staging_suffix)
        staging.write_text("\n".join(lines) + ("\n" if lines else ""), encoding=self.settings.encoding)
        staging.replace(self.path)

    def _fold(self, now: float, sample: object) -> None:
        """Folds one sample into the bucket covering now, persisting on a roll-over.

        Args:
            now    : Wall-clock time of the sample in epoch seconds.
            sample : Sample payload handed to the subclass's `_accumulate`.
        """
        start  = int(now // self.settings.bucket_s) * self.settings.bucket_s
        rolled = self.open_at is not None and start != self.open_at

        with self.lock:
            self._accumulate(start, sample)
            self._prune(now)
            self.open_at = start

            if rolled:
                self._persist()
