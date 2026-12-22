"""Persistent month-long record of which GPUs were busy and who was holding them.

Samples the live GPU occupancy in the background, folds the samples into fixed-width
time buckets and keeps them on disk so the console can show a day, a week or a month
of GPU activity even across restarts of the web server.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses     import dataclass

from project_paths import ProjectPaths
from telemetry_log import BucketedTelemetryLog, TelemetryLogSettings, telemetry_log_settings
from web_logger    import WebLogger


@dataclass(frozen=True)
class GpuActivitySpec:
    """Threshold, storage filename and rounding settings for GPU activity logs.

    Attributes:
        busy_util      : Utilisation percentage at or above which a GPU counts as busy.
        file_name      : JSONL filename storing persisted GPU activity buckets.
        label          : Collector label used in sampling failure logs.
        share_decimals : Rounding precision for busy/mine/others shares.
        util_decimals  : Rounding precision for mean utilisation percentage.
    """

    busy_util      : float = 5.0
    file_name      : str   = "gpu_activity.jsonl"
    label          : str   = "gpu activity"
    share_decimals : int   = 3
    util_decimals  : int   = 1


gpu_activity_spec = GpuActivitySpec()


class GpuActivityLog(BucketedTelemetryLog):
    """Bucketed history of per-GPU occupancy over the configured retention window.

    Every sample folds the live occupancy of each device into the bucket
    covering the current wall-clock time. A bucket records how large a share of
    its samples saw the device busy, split into work owned by this user and work
    owned by others, together with the mean utilisation and the holder names
    seen. Closed buckets are written to a JSONL file under the telemetry
    directory and re-read on start.

    Attributes:
        spec : Activity threshold, filename and rounding specification.
    """

    def __init__(self, monitor: object, paths: ProjectPaths, logger: WebLogger, spec: GpuActivitySpec = gpu_activity_spec, settings: TelemetryLogSettings = telemetry_log_settings) -> None:
        """Loads persisted GPU activity buckets and prepares the accumulator table."""
        self.spec = spec
        super().__init__(monitor, paths, logger, file_name=spec.file_name, label=spec.label, settings=settings)

    def _device_state(self, device: Mapping[str, object]) -> dict[str, object]:
        """Summarises one GPU device's occupancy into busy flags and holder names."""
        holders            : list[str] = []
        mine               = False
        others             = False

        for proc in device["procs"]:
            owner = proc["owner"]
            if owner is None:
                continue

            if owner == self.monitor.user:
                mine = True
            else:
                others = True

            if owner not in holders:
                holders.append(owner)

        util = float(device["util"]) if device["util"] is not None else 0.0
        return {
            "index"   : device["index"],
            "name"    : device["name"],
            "util"    : util,
            "busy"    : bool(device["procs"]) or util >= self.spec.busy_util,
            "mine"    : mine,
            "others"  : others,
            "holders" : holders,
        }

    def _states(self) -> list[dict[str, object]] | None:
        """Returns the busy state of every device now, None when nvidia-smi did not answer."""
        occupancy = self.monitor.gpu_occupancy()
        if occupancy is None:
            return None

        return [self._device_state(device) for device in occupancy if device["index"] is not None]

    def _accumulate(self, start: int, states: Sequence[Mapping[str, object]]) -> None:
        """Folds one round of device states into the bucket starting at the given time.

        Args:
            start  : Bucket start time in epoch seconds.
            states : Device states returned by `_states`.
        """
        bucket = self.buckets.setdefault(start, {"gpus": {}})
        for state in states:
            key   = str(state["index"])
            entry = bucket["gpus"].setdefault(key, {"name": state["name"], "n": 0, "busy": 0, "mine": 0, "others": 0, "util": 0.0, "holders": []})

            entry["name"]    = state["name"]
            entry["n"]      += 1
            entry["busy"]   += 1 if state["busy"] else 0
            entry["mine"]   += 1 if state["mine"] else 0
            entry["others"] += 1 if state["others"] else 0
            entry["util"]   += state["util"]

            for holder in state["holders"]:
                if holder not in entry["holders"]:
                    entry["holders"].append(holder)

            self.names[key] = str(state["name"])

    def sample(self) -> None:
        """Folds one occupancy reading into the current bucket, persisting closed buckets."""
        states = self._states()
        if states is None:
            return

        self._fold(time.time(), states)

    def _merge_buckets(self, cutoff: float, step_s: int) -> dict[str, dict[int, dict[str, object]]]:
        """Re-buckets persisted accumulators newer than `cutoff` into display slots of width `step_s`."""
        merged: dict[str, dict[int, dict[str, object]]] = {}

        for start, bucket in sorted(self.buckets.items()):
            if start + self.settings.bucket_s <= cutoff:
                continue

            slot = int(start // step_s) * step_s
            for key, entry in bucket["gpus"].items():
                acc            = merged.setdefault(key, {}).setdefault(slot, {"n": 0, "busy": 0, "mine": 0, "others": 0, "util": 0.0, "holders": []})
                acc["n"]      += entry["n"]
                acc["busy"]   += entry["busy"]
                acc["mine"]   += entry["mine"]
                acc["others"] += entry["others"]
                acc["util"]   += entry["util"]

                for holder in entry["holders"]:
                    if holder not in acc["holders"]:
                        acc["holders"].append(holder)

        return merged

    def _format_device_buckets(self, merged: Mapping[str, Mapping[int, Mapping[str, object]]]) -> dict[str, list[dict[str, object]]]:
        """Converts merged per-slot accumulators into rounded display buckets per device."""
        devices: dict[str, list[dict[str, object]]] = {}

        for key, slots in merged.items():
            for slot, acc in sorted(slots.items()):
                count = acc["n"] or 1
                devices.setdefault(key, []).append({
                    "t"       : slot,
                    "busy"    : round(acc["busy"] / count, self.spec.share_decimals),
                    "mine"    : round(acc["mine"] / count, self.spec.share_decimals),
                    "others"  : round(acc["others"] / count, self.spec.share_decimals),
                    "util"    : round(acc["util"] / count, self.spec.util_decimals),
                    "holders" : list(acc["holders"]),
                })

        return devices

    def state(self, span: str = "day") -> dict[str, object]:
        """Returns the bucketed activity of every known device over one span's window.

        Args:
            span : View name from `settings.spans`, one of "day", "week" or "month".

        Returns:
            Payload with the span name, the display bucket width and window length in
            seconds, the current epoch time, and one entry per device carrying its index,
            name and display buckets.

        Raises:
            KeyError : If the span is not a key of `settings.spans`.
        """
        window_s, step_s = self.settings.spans[span]

        with self.lock:
            now     = time.time()
            merged  = self._merge_buckets(now - window_s, step_s)
            devices = self._format_device_buckets(merged)

            return {
                "span"     : span,
                "bucket_s" : step_s,
                "window_s" : window_s,
                "now"      : now,
                "gpus"     : [{"index": int(key), "name": self.names.get(key, ""), "buckets": buckets} for key, buckets in sorted(devices.items(), key=lambda item: int(item[0]))],
            }
