"""Persistent month-long host telemetry: CPU, RAM, network and per-GPU health.

Samples the host in the background, keeps the raw samples of the last hour in
memory for fine-grained strips (per-GPU temperature and power, network
throughput), and folds them into fixed-width buckets persisted as JSONL so the
console can plot a day, a week or a month of host history across restarts.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses     import dataclass

from proc_stats    import MemInfo
from project_paths import ProjectPaths
from telemetry_log import BucketedTelemetryLog, CpuBusyMeter, TelemetryLogSettings, telemetry_log_settings
from web_logger    import WebLogger


@dataclass(frozen=True)
class HostHistorySpec:
    """Ring capacity, /proc network paths, schema keys and rounding settings for host history.

    Attributes:
        recent_samples   : Number of raw samples kept in memory for the "hour" view.
        file_name        : JSONL filename storing persisted host history buckets.
        label            : Collector label used in sampling failure logs.
        host_keys        : Host metric keys accumulated per bucket.
        gpu_keys         : Per-GPU metric keys accumulated per bucket.
        net_dev_path     : Kernel file reporting per-interface network byte counters.
        net_header_lines : Number of header lines skipped in `/proc/net/dev`.
        loopback_iface   : Loopback interface name excluded from host throughput.
        rx_field_idx     : Column index of received bytes in `/proc/net/dev`.
        tx_field_idx     : Column index of transmitted bytes in `/proc/net/dev`.
        bytes_per_mib    : Bytes per mebibyte for network throughput conversion.
        pct_scale        : Multiplier converting a ratio to a percentage.
        rate_decimals    : Rounding precision for network throughput in MB/s.
        pct_decimals     : Rounding precision for GPU memory percentage.
        bucket_decimals  : Rounding precision for re-bucketed mean values.
    """

    recent_samples   : int             = 120
    file_name        : str             = "host_history.jsonl"
    label            : str             = "host history"
    host_keys        : tuple[str, ...] = ("cpu", "ram", "rx", "tx")
    gpu_keys         : tuple[str, ...] = ("util", "mem", "temp", "power")
    net_dev_path     : str             = "/proc/net/dev"
    net_header_lines : int             = 2
    loopback_iface   : str             = "lo"
    rx_field_idx     : int             = 0
    tx_field_idx     : int             = 8
    bytes_per_mib    : float           = 1024.0 ** 2
    pct_scale        : float           = 100.0
    rate_decimals    : int             = 3
    pct_decimals     : int             = 1
    bucket_decimals  : int             = 2


host_history_spec = HostHistorySpec()


class HostHistoryLog(BucketedTelemetryLog):
    """Bucketed, persisted history of host and GPU telemetry.

    Every sample records total CPU busy percent, RAM used percent, network
    receive and transmit rates summed over the physical interfaces, and per GPU
    the utilisation, memory percentage, temperature and power draw. Samples land
    in a bounded in-memory ring (the "hour" view) and accumulate into buckets
    persisted as JSONL whenever a bucket closes.

    Attributes:
        spec      : Ring capacity, network paths and metric key specification.
        recent    : Raw samples of the last hour, oldest first.
        cpu_meter : CPU busy-percentage meter over successive /proc/stat readings.
        prev_net  : Previous (rx, tx) byte totals for throughput deltas.
        prev_t    : Monotonic timestamp of the previous network sample.
    """

    def __init__(self, monitor: object, paths: ProjectPaths, logger: WebLogger, spec: HostHistorySpec = host_history_spec, settings: TelemetryLogSettings = telemetry_log_settings) -> None:
        """Loads the persisted buckets and prepares the sampling state.

        Args:
            monitor  : Host monitor exposing the GPU devices and memory counters.
            paths    : Project paths supplying the telemetry directory.
            logger   : Console logger.
            spec     : Ring capacity, network paths and metric keys.
            settings : Shared telemetry bucketing and retention settings.
        """
        self.spec                                     = spec
        self.recent:   list[dict[str, object]]        = []
        self.cpu_meter                                = CpuBusyMeter()
        self.prev_net: tuple[int, int] | None         = None
        self.prev_t:   float | None                   = None

        super().__init__(monitor, paths, logger, file_name=spec.file_name, label=spec.label, settings=settings)

    def _net_rates(self, now: float) -> tuple[float, float]:
        """Returns the receive and transmit rates in MB/s summed over physical interfaces.

        Args:
            now : Monotonic timestamp of this sample.

        Returns:
            Tuple of (rx, tx) in MB/s; zeros on the first sample or when
            `/proc/net/dev` cannot be read.
        """
        rx, tx = 0, 0
        try:
            with open(self.spec.net_dev_path, encoding=self.settings.encoding) as handle:
                lines = handle.read().splitlines()[self.spec.net_header_lines :]
            for line in lines:
                name, _, counters = line.partition(":")
                name              = name.strip()
                if name == self.spec.loopback_iface or not counters:
                    continue
                fields = counters.split()
                rx    += int(fields[self.spec.rx_field_idx])
                tx    += int(fields[self.spec.tx_field_idx])
        except (OSError, ValueError, IndexError):
            return 0.0, 0.0

        prev          = self.prev_net
        prev_t        = self.prev_t
        self.prev_net = (rx, tx)
        self.prev_t   = now
        if prev is None or prev_t is None or now <= prev_t:
            return 0.0, 0.0

        dt = now - prev_t
        return (
            round(max(0, rx - prev[0]) / dt / self.spec.bytes_per_mib, self.spec.rate_decimals),
            round(max(0, tx - prev[1]) / dt / self.spec.bytes_per_mib, self.spec.rate_decimals),
        )

    def _gpu_states(self) -> dict[str, dict[str, object]]:
        """Returns the current telemetry of every device, keyed by index as a string."""
        devices = self.monitor._gpu_devices()
        if devices is None:
            return {}

        states: dict[str, dict[str, object]] = {}
        for device in devices:
            if device["index"] is None:
                continue

            key         = str(device["index"])
            mem_pct     = round(self.spec.pct_scale * device["mem_used"] / device["mem_total"], self.spec.pct_decimals) if device["mem_total"] and device["mem_used"] is not None else 0.0
            states[key] = {
                "name"  : device["name"],
                "util"  : device["util"] if device["util"] is not None else 0.0,
                "mem"   : mem_pct,
                "temp"  : device["temp"] if device["temp"] is not None else 0.0,
                "power" : device["power"] if device["power"] is not None else 0.0,
            }
        return states

    def _accumulate(self, start: int, sample: Mapping[str, object]) -> None:
        """Folds one sample into the bucket starting at the given time.

        Args:
            start  : Bucket start time in epoch seconds.
            sample : Raw sample as appended to the ring.
        """
        bucket = self.buckets.setdefault(start, {"host": {"n": 0, **{key: 0.0 for key in self.spec.host_keys}}, "gpus": {}})

        bucket["host"]["n"] += 1
        for key in self.spec.host_keys:
            bucket["host"][key] += sample[key]

        for index, state in sample["gpus"].items():
            entry         = bucket["gpus"].setdefault(index, {"name": state["name"], "n": 0, **{key: 0.0 for key in self.spec.gpu_keys}})
            entry["name"] = state["name"]
            entry["n"]   += 1
            for key in self.spec.gpu_keys:
                entry[key] += state[key]

            self.names[index] = str(state["name"])

    def sample(self) -> None:
        """Takes one sample, appends it to the ring and folds it into the open bucket."""
        now    = time.time()
        rx, tx = self._net_rates(time.monotonic())
        sample = {
            "t"    : now,
            "cpu"  : self.cpu_meter.percent(),
            "ram"  : MemInfo.used_percent() or 0.0,
            "rx"   : rx,
            "tx"   : tx,
            "gpus" : self._gpu_states(),
        }

        with self.lock:
            self.recent.append(sample)
            del self.recent[: max(0, len(self.recent) - self.spec.recent_samples)]

        self._fold(now, sample)

    def _recent_state(self) -> dict[str, object]:
        """Returns the raw last-hour samples in the same shape as the bucketed spans."""
        with self.lock:
            samples = list(self.recent)

        now  = time.time()
        host = [{"t": sample["t"], **{key: sample[key] for key in self.spec.host_keys}} for sample in samples]

        per_gpu: dict[str, list[dict[str, object]]] = {}
        for sample in samples:
            for index, state in sample["gpus"].items():
                per_gpu.setdefault(index, []).append({"t": sample["t"], **{key: state[key] for key in self.spec.gpu_keys}})

        gpus = [{"index": int(index), "name": self.names.get(index, ""), "buckets": buckets} for index, buckets in sorted(per_gpu.items(), key=lambda item: int(item[0]))]
        return {"span": "hour", "bucket_s": self.settings.sample_period_s, "window_s": int(self.spec.recent_samples * self.settings.sample_period_s), "now": now, "host": host, "gpus": gpus}

    def _merge_span_buckets(self, cutoff: float, step_s: int) -> tuple[dict[int, dict[str, float]], dict[str, dict[int, dict[str, float]]]]:
        """Re-buckets persisted host and GPU accumulators newer than `cutoff` into slots of width `step_s`."""
        host_slots : dict[int, dict[str, float]]             = {}
        gpu_slots  :  dict[str, dict[int, dict[str, float]]] = {}

        for start, bucket in sorted(self.buckets.items()):
            if start + self.settings.bucket_s <= cutoff:
                continue

            slot      = int(start // step_s) * step_s
            acc       = host_slots.setdefault(slot, {"n": 0.0, **{key: 0.0 for key in self.spec.host_keys}})
            acc["n"] += bucket["host"]["n"]
            for key in self.spec.host_keys:
                acc[key] += bucket["host"][key]

            for index, entry in bucket["gpus"].items():
                gacc       = gpu_slots.setdefault(index, {}).setdefault(slot, {"n": 0.0, **{key: 0.0 for key in self.spec.gpu_keys}})
                gacc["n"] += entry["n"]
                for key in self.spec.gpu_keys:
                    gacc[key] += entry[key]

        return host_slots, gpu_slots

    def state(self, span: str = "day") -> dict[str, object]:
        """Returns the host and per-GPU history over one span's window.

        The "hour" span serves the raw in-memory samples; the persisted spans
        re-bucket the accumulators into display buckets and serve their means.

        Args:
            span : One of "hour" or a key of `settings.spans`.

        Returns:
            Payload with the span name, bucket width and window length in
            seconds, the current epoch time, the host series and per-device
            buckets.

        Raises:
            KeyError : If the span is neither "hour" nor a key of `settings.spans`.
        """
        if span == "hour":
            return self._recent_state()

        window_s, step_s = self.settings.spans[span]

        with self.lock:
            now                   = time.time()
            host_slots, gpu_slots = self._merge_span_buckets(now - window_s, step_s)
            host                  = [{"t": slot, **{key: round(acc[key] / max(acc["n"], 1), self.spec.bucket_decimals) for key in self.spec.host_keys}} for slot, acc in sorted(host_slots.items())]
            gpus                  = [
                {
                    "index"   : int(index),
                    "name"    : self.names.get(index, ""),
                    "buckets" : [{"t": slot, **{key: round(acc[key] / max(acc["n"], 1), self.spec.bucket_decimals) for key in self.spec.gpu_keys}} for slot, acc in sorted(slots.items())],
                }
                for index, slots in sorted(gpu_slots.items(), key=lambda item: int(item[0]))
            ]
            return {"span": span, "bucket_s": step_s, "window_s": window_s, "now": now, "host": host, "gpus": gpus}
