"""Catalog of the run checkpoints: each one is restored once per modification time, which both judges its loadability and serves its policy to the console's model agents."""

import pickle
import threading
from dataclasses import dataclass
from pathlib     import Path

from model.policy_model import Policy, PolicyCheckpoint
from project_paths      import RunLayout
from web_errors         import ApiError


@dataclass(frozen=True)
class CheckpointCatalogConfig:
    """Configuration for restoring and caching run checkpoints.

    Attributes:
        device             : Target device on which checkpoints are restored.
        reason_length      : Maximum length of stored load-failure messages.
        not_found_status   : HTTP status raised for missing runs or checkpoints.
        bad_request_status : HTTP status raised for unloadable checkpoints.
        refused_errors     : Exception types treated as an unloadable checkpoint.
    """

    device             : str                          = "cpu"
    reason_length      : int                          = 300
    not_found_status   : int                          = 404
    bad_request_status : int                          = 400
    refused_errors     : tuple[type[Exception], ...]  = (ValueError, KeyError, RuntimeError, EOFError, pickle.UnpicklingError)


class CheckpointCatalog:
    """Restores the checkpoint of every run on the CPU and keeps the policy or the reason it does not load.

    A checkpoint loads when `PolicyCheckpoint.restore` accepts it: its training state carries the assignment-v1 task marker and the model widths, and its weights fit the policy built from those widths.

    Attributes:
        layout : RunLayout naming the checkpoint file of a run.
        config : CheckpointCatalogConfig holding device, limits and error statuses.
        lock   : Guards the restore cache.
        cache  : Restored entry per checkpoint path, as (mtime, policy or None, training state or None, reason or None).
    """

    def __init__(self, layout: RunLayout, config: CheckpointCatalogConfig | None = None) -> None:
        """Keep the run layout and start with an empty restore cache."""
        self.layout = layout
        self.config = config or CheckpointCatalogConfig()
        self.lock   = threading.Lock()
        self.cache  : dict[str, tuple[float, Policy | None, dict[str, object] | None, str | None]] = {}

    def _restore(self, path: Path) -> tuple[Policy | None, dict[str, object] | None, str | None]:
        """Return (policy, training state, None) for a checkpoint that loads, or (None, None, reason) for one that does not."""
        try:
            policy, checkpoint = PolicyCheckpoint().restore(path.name, str(path.parent), self.config.device)
        except self.config.refused_errors as error:
            return None, None, " ".join(str(error).split())[:self.config.reason_length] or type(error).__name__

        return policy, checkpoint["training_state"], None

    def _entry(self, path: Path) -> tuple[float, Policy | None, dict[str, object] | None, str | None]:
        """Return the cached restore of a checkpoint, restoring it again when its modification time changed."""
        mtime = path.stat().st_mtime

        with self.lock:
            cached = self.cache.get(str(path))
            if cached is None or cached[0] != mtime:
                cached                = (mtime, *self._restore(path))
                self.cache[str(path)] = cached

        return cached

    def status(self, run_dir: Path) -> dict[str, object]:
        """Return the checkpoint status of a run directory.

        Args:
            run_dir : Path of the run directory.

        Returns:
            {"has_checkpoint", "loadable" (None without a checkpoint), "reason" (why it does not load, else None), "mtime" (epoch seconds or None), "update_index", "episode_index"}; the counters come from the checkpoint's training state and are None when it does not load.
        """
        path = self.layout.checkpoint(run_dir)
        if not path.exists():
            return {"has_checkpoint": False, "loadable": None, "reason": None, "mtime": None, "update_index": None, "episode_index": None}

        mtime, policy, state, reason = self._entry(path)

        return {
            "has_checkpoint" : True,
            "loadable"       : policy is not None,
            "reason"         : reason,
            "mtime"          : mtime,
            "update_index"   : None if state is None else int(state["update_index"]),
            "episode_index"  : None if state is None else int(state["episode_index"]),
        }

    def policy(self, run_name: str | None) -> Policy:
        """Return the restored policy of a run, in eval mode on the CPU.

        Args:
            run_name : Name of the run whose checkpoint should be restored.

        Returns:
            The restored policy model in evaluation mode on the CPU.

        Raises:
            ApiError : The run does not exist or holds no checkpoint (404), or its checkpoint does not load (400).
        """
        run_dir = self.layout.run_dir(run_name or "")
        if run_dir is None:
            raise ApiError(self.config.not_found_status, f"unknown run '{run_name}'")

        path = self.layout.checkpoint(run_dir)
        if not path.exists():
            raise ApiError(self.config.not_found_status, f"run '{run_name}' has no checkpoint")

        _, policy, _, reason = self._entry(path)
        if policy is None:
            raise ApiError(self.config.bad_request_status, f"the checkpoint of '{run_name}' does not load: {reason}")

        return policy

    def list(self) -> list[dict[str, object]]:
        """Return every run that holds a checkpoint, newest checkpoint first.

        Returns:
            List of {"run", "mtime", "loadable", "reason", "update_index", "episode_index", "reports": [report seed]}.
        """
        entries = []

        for run_dir in self.layout.run_dirs():
            status = self.status(run_dir)
            if not status["has_checkpoint"]:
                continue

            entries.append({
                "run"           : run_dir.name,
                "mtime"         : status["mtime"],
                "loadable"      : status["loadable"],
                "reason"        : status["reason"],
                "update_index"  : status["update_index"],
                "episode_index" : status["episode_index"],
                "reports"       : self.layout.report_seeds(run_dir),
            })

        entries.sort(key=lambda entry: entry["mtime"], reverse=True)
        return entries
