"""Execution engine that walks experiment sequences over the process manager.

Holds the live state of every started sequence, launches a block as soon as all
of its predecessor blocks have finished, launches independent blocks in
parallel, holds checkpoint blocks until they are explicitly released, and skips
the descendants of a failed block.

An isolated sequence gets a fresh workspace directory per execution under the
repository's `runs/sequences` tree; every block's `io.runs_dir` is redirected
into it when it points at the project's runs tree, so repeated executions never
collide and a block whose `io.run_name` or `io.resume_from_run` names a
predecessor's run reads exactly the run this execution produced.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses     import dataclass
from pathlib         import Path

from process_manager import ProcessManager
from run_launcher    import RunLauncher
from sequence_store  import SequenceStore
from web_logger      import WebLogger


@dataclass(frozen=True)
class SequenceRunnerSettings:
    """Polling cadence, terminal job states and workspace IO settings for sequences.

    Attributes:
        interval_s          : Seconds between background advance scans.
        ended_ok            : Job statuses marking a block as done.
        ended_bad           : Job statuses marking a block as failed.
        state_filename      : JSON filename mirroring live execution state in isolated workspaces.
        staging_suffix      : Temporary suffix used for atomic state-file writes.
        runs_field          : Config override path redirected into the isolated workspace.
        sequences_subdir    : Subdirectory under `runs/` holding isolated sequence workspaces.
        slug_pattern        : Compiled regex sanitising sequence names into workspace directory slugs.
        default_slug        : Fallback slug when a sequence name sanitises to empty.
        default_runs_values : Default `io.runs_dir` values redirected into an isolated workspace.
        json_indent         : Indentation spaces used when writing state JSON.
        encoding            : Character encoding for state files.
    """

    interval_s          : float           = 2.0
    ended_ok            : tuple[str, ...] = ("finished",)
    ended_bad           : tuple[str, ...] = ("failed", "cancelled")
    state_filename      : str             = "sequence_state.json"
    staging_suffix      : str             = ".tmp"
    runs_field          : str             = "io.runs_dir"
    sequences_subdir    : str             = "sequences"
    slug_pattern        : re.Pattern      = re.compile(r"[^A-Za-z0-9_-]+")
    default_slug        : str             = "sequence"
    default_runs_values : tuple[str, ...] = ("runs", "runs/")
    json_indent         : int             = 2
    encoding            : str             = "utf-8"


sequence_runner_settings = SequenceRunnerSettings()


class SequenceRunner:
    """Advances started sequences by polling job states and launching ready blocks.

    Attributes:
        store     : Sequence store supplying the current definition of each sequence.
        processes : Process manager whose job table supplies the block job states.
        launcher  : Run launcher executing the blocks.
        logger    : Console logger.
        settings  : Polling cadence, terminal statuses and workspace IO settings.
        active    : Live sequence states keyed by sequence id.
        released  : Released checkpoint block ids per sequence id.
        persisted : Last state-file text written per sequence id, to skip unchanged writes.
        lock      : Guards the active table, the released sets, and state-file writes.
    """

    def __init__(self, store: SequenceStore, processes: ProcessManager, launcher: RunLauncher, logger: WebLogger, settings: SequenceRunnerSettings = sequence_runner_settings) -> None:
        """Stores the collaborators and starts with no active sequences."""
        self.store                                       = store
        self.processes                                   = processes
        self.launcher                                    = launcher
        self.logger                                      = logger
        self.settings                                    = settings
        self.active:    dict[str, dict[str, object]]     = {}
        self.released:  dict[str, set[str]]              = {}
        self.persisted: dict[str, str]                   = {}
        self.lock                                        = threading.Lock()

    @staticmethod
    def _fresh_block_state() -> dict[str, object]:
        """Returns the initial live state of one block."""
        return {"status": "pending", "job_id": None, "error": ""}

    def _resume_workspace(self, entry: Mapping[str, object], resume_dir: str) -> tuple[str, str]:
        """Validates the workspace of a previous execution against the sequences tree."""
        if not entry["isolate"]:
            return "", "the sequence does not isolate its executions, so there is no workspace to resume; turn 'Isolated dir' on"

        workspace = Path(resume_dir).expanduser()
        tree      = self.store.paths.runs_dir / self.settings.sequences_subdir
        if workspace.parent != tree:
            return "", f"the resume workspace must be a directory directly under {tree}"
        if not workspace.is_dir():
            return "", f"the resume workspace does not exist: {workspace}"

        return str(workspace), ""

    def _make_workspace(self, entry: Mapping[str, object]) -> str:
        """Creates and returns a fresh per-execution run directory for an isolated sequence."""
        slug = self.settings.slug_pattern.sub("_", str(entry["name"])).strip("_").lower() or self.settings.default_slug
        base = self.store.paths.runs_dir / self.settings.sequences_subdir / f"{slug}_{time.strftime('%Y-%m-%d_%H-%M-%S')}"

        candidate = base
        counter   = 2
        while candidate.exists():
            candidate = base.with_name(f"{base.name}_{counter}")
            counter  += 1

        candidate.mkdir(parents=True)
        self.logger.ok(f"sequence workspace {candidate}")
        return str(candidate)

    def _job_status(self, job_id: str) -> str:
        """Returns the process manager's status for one job, or "failed" when it is gone."""
        record = self.processes.job_record(job_id)
        return str(record["status"]) if record else "failed"

    def _launch_overrides(self, block: Mapping[str, object], run_dir: str) -> dict[str, str]:
        """Returns the block's overrides with the run-output root redirected into the workspace."""
        overrides = dict(block["overrides"])
        current   = overrides.get(self.settings.runs_field, "runs")

        if run_dir and current in (*self.settings.default_runs_values, str(self.store.paths.runs_dir)):
            overrides[self.settings.runs_field] = run_dir

        return overrides

    def _record_launch(self, entry: Mapping[str, object], block: Mapping[str, object], job_id: str, error: str) -> None:
        """Writes a finished launch back into the live state, stopping the job when the block was stopped meanwhile."""
        with self.lock:
            state       = self.active.get(str(entry["sequence_id"]))
            block_state = state["blocks"].get(str(block["block_id"])) if state else None
            stale       = block_state is None or block_state["status"] != "launching"

            if not stale and error:
                block_state["status"] = "failed"
                block_state["error"]  = error
            elif not stale:
                block_state["status"] = "running"
                block_state["job_id"] = job_id

        if stale:
            if job_id:
                self.processes.stop(job_id)
            self.logger.warning(f"sequence {entry['sequence_id']}: block '{block['title']}' was stopped while launching, {'job ' + job_id + ' stopped' if job_id else 'no job started'}")
        elif error:
            self.logger.error(f"sequence {entry['sequence_id']}: block '{block['title']}' failed to launch: {error}")
        else:
            self.logger.ok(f"sequence {entry['sequence_id']}: launched block '{block['title']}' as job {job_id}")

    def _launch_block(self, entry: Mapping[str, object], block: Mapping[str, object], run_dir: str) -> None:
        """Launches one ready block outside the runner lock and records the outcome."""
        interpreter = str(block["interpreter"]) or self.launcher.preferred_interpreter(str(block["script"]))
        result      = self.launcher.execute(str(block["script"]), interpreter, self._launch_overrides(block, run_dir), None, bool(entry["detach"]), False)

        if not result.get("ok"):
            self._record_launch(entry, block, "", str(result.get("error", "launch failed")))
            return

        self._record_launch(entry, block, str(result["job_id"]), "")

    def _sync_block_table(self, blocks: Mapping[str, Mapping[str, object]], state: MutableMapping[str, object]) -> None:
        """Aligns the live block state map with the current stored block set and refreshes running job states."""
        for block_id in [block_id for block_id in state["blocks"] if block_id not in blocks]:
            state["blocks"].pop(block_id)
        for block_id in blocks:
            state["blocks"].setdefault(block_id, self._fresh_block_state())

        for block_state in state["blocks"].values():
            if block_state["status"] != "running":
                continue
            status = self._job_status(str(block_state["job_id"]))
            if status in self.settings.ended_ok:
                block_state["status"] = "done"
            elif status in self.settings.ended_bad:
                block_state["status"] = "failed"
                block_state["error"]  = f"job {block_state['job_id']} ended as {status}"

    def _schedule_ready_blocks(self, sequence_id: str, entry: Mapping[str, object], blocks: Mapping[str, Mapping[str, object]], state: MutableMapping[str, object]) -> list[tuple[Mapping[str, object], Mapping[str, object], str]]:
        """Marks blocks skipped, bypassed, held or launching in dependency order and returns those to launch."""
        launches: list[tuple[Mapping[str, object], Mapping[str, object], str]] = []
        changed                                                                = True

        while changed:
            changed = False
            for block_id, block in blocks.items():
                block_state = state["blocks"][block_id]
                if block_state["status"] not in ("pending", "held"):
                    continue

                pred_states = [state["blocks"][pred]["status"] for pred in block["predecessors"]]
                if any(pred in ("failed", "skipped", "cancelled") for pred in pred_states):
                    block_state["status"] = "skipped"
                    changed               = True
                    continue

                if any(pred not in ("done", "bypassed") for pred in pred_states):
                    continue

                if block["skip"] or block_id in state["bypass"]:
                    block_state["status"] = "bypassed"
                    changed               = True
                    continue

                if block["checkpoint"] and block_id not in self.released[sequence_id]:
                    block_state["status"] = "held"
                    continue

                block_state["status"] = "launching"
                launches.append((entry, block, str(state["run_dir"])))
                changed = True

        return launches

    @staticmethod
    def _sequence_status(statuses: Sequence[str]) -> str:
        """Derives the overall sequence status from its block statuses."""
        if any(status in ("running", "launching") for status in statuses):
            return "running"
        if any(status == "held" for status in statuses):
            return "held"
        if any(status == "pending" for status in statuses):
            return "running"
        if any(status in ("failed", "skipped", "cancelled") for status in statuses):
            return "failed"
        return "done"

    def _advance(self, sequence_id: str, state: MutableMapping[str, object]) -> list[tuple[Mapping[str, object], Mapping[str, object], str]]:
        """Advances one running sequence: syncs block jobs and marks ready blocks for launch."""
        entry = self.store.get(sequence_id)
        if entry is None:
            state["status"] = "stopped"
            return []

        blocks = {str(block["block_id"]): block for block in entry["blocks"]}
        self._sync_block_table(blocks, state)
        launches        = self._schedule_ready_blocks(sequence_id, entry, blocks, state)
        state["status"] = self._sequence_status([str(block_state["status"]) for block_state in state["blocks"].values()])
        return launches

    def _persist_states(self) -> None:
        """Mirrors every isolated sequence's live state into its workspace when it changed, through a staging file."""
        with self.lock:
            for sequence_id, state in self.active.items():
                if not state["run_dir"]:
                    continue

                snapshot = {**state, "blocks": {block_id: dict(block) for block_id, block in state["blocks"].items()}}
                text     = json.dumps(snapshot, indent=self.settings.json_indent) + "\n"
                if self.persisted.get(sequence_id) == text:
                    continue

                path    = Path(str(state["run_dir"])) / self.settings.state_filename
                staging = path.with_suffix(self.settings.staging_suffix)
                staging.write_text(text, encoding=self.settings.encoding)
                staging.replace(path)
                self.persisted[sequence_id] = text

    def scan(self) -> None:
        """Runs one advance pass over every running or held sequence, then launches what it marked."""
        with self.lock:
            launches: list[tuple[Mapping[str, object], Mapping[str, object], str]] = []
            for sequence_id, state in self.active.items():
                if state["status"] in ("running", "held"):
                    launches += self._advance(sequence_id, state)

        for entry, block, run_dir in launches:
            self._launch_block(entry, block, run_dir)

        self._persist_states()

    def state(self, sequence_id: str) -> dict[str, object] | None:
        """Returns a snapshot of one sequence's live state, or None when never started."""
        with self.lock:
            state = self.active.get(sequence_id)
            if state is None:
                return None
            return {**state, "blocks": {block_id: dict(block) for block_id, block in state["blocks"].items()}}

    def states(self) -> dict[str, dict[str, object]]:
        """Returns a snapshot of every live sequence state keyed by sequence id."""
        with self.lock:
            return {sequence_id: {**state, "blocks": {block_id: dict(block) for block_id, block in state["blocks"].items()}} for sequence_id, state in self.active.items()}

    def start_sequence(self, sequence_id: str, resume_dir: str = "", bypass: Sequence[str] | None = None) -> dict[str, object]:
        """Starts one sequence, in a fresh workspace or resuming a previous one."""
        entry = self.store.get(sequence_id)
        if entry is None:
            return {"ok": False, "error": "sequence not found"}
        if not entry["blocks"]:
            return {"ok": False, "error": "the sequence has no blocks"}

        run_dir, error = self._resume_workspace(entry, resume_dir) if resume_dir else ("", "")
        if error:
            return {"ok": False, "error": error}

        with self.lock:
            state = self.active.get(sequence_id)
            if state is not None and state["status"] in ("running", "held"):
                return {"ok": False, "error": "the sequence is already running"}

            self.active[sequence_id] = {
                "sequence_id" : sequence_id,
                "status"      : "running",
                "started_at"  : time.strftime("%Y-%m-%dT%H:%M:%S"),
                "run_dir"     : run_dir or (self._make_workspace(entry) if entry["isolate"] else ""),
                "bypass"      : sorted(str(block_id) for block_id in (bypass or [])),
                "blocks"      : {block["block_id"]: self._fresh_block_state() for block in entry["blocks"]},
            }
            self.released[sequence_id] = set()

        self.logger.ok(f"started sequence '{entry['name']}' ({sequence_id}) with {len(entry['blocks'])} blocks" + (f", resuming workspace {run_dir}" if run_dir else ""))
        self.scan()
        return {"ok": True, "state": self.state(sequence_id)}

    def resume_scan(self, sequence_id: str, resume_dir: str) -> dict[str, object]:
        """Reads the execution state a previous run recorded into its workspace."""
        entry = self.store.get(sequence_id)
        if entry is None:
            return {"ok": False, "error": "sequence not found"}

        run_dir, error = self._resume_workspace(entry, resume_dir)
        if error:
            return {"ok": False, "error": error}

        path = Path(run_dir) / self.settings.state_filename
        if not path.is_file():
            return {"ok": True, "recorded": False, "run_dir": run_dir, "statuses": {}, "done": []}

        recorded = json.loads(path.read_text(encoding=self.settings.encoding))
        statuses = {block_id: block["status"] for block_id, block in recorded["blocks"].items()}
        current  = {block["block_id"] for block in entry["blocks"]}
        resumed  = set(recorded["bypass"])
        done     = sorted(block_id for block_id, status in statuses.items() if (status == "done" or (status == "bypassed" and block_id in resumed)) and block_id in current)

        return {"ok": True, "recorded": True, "run_dir": run_dir, "statuses": statuses, "done": done}

    def release(self, sequence_id: str, block_id: str) -> dict[str, object]:
        """Releases one held checkpoint block so the next scan launches it."""
        with self.lock:
            state = self.active.get(sequence_id)
            if state is None:
                return {"ok": False, "error": "sequence is not running"}

            block = state["blocks"].get(block_id)
            if block is None or block["status"] != "held":
                return {"ok": False, "error": "block is not held at a checkpoint"}

            self.released[sequence_id].add(block_id)

        self.logger.ok(f"released checkpoint block {block_id} of sequence {sequence_id}")
        self.scan()
        return {"ok": True, "state": self.state(sequence_id)}

    def stop_sequence(self, sequence_id: str) -> dict[str, object]:
        """Stops one sequence, stopping its running blocks and skipping the rest."""
        with self.lock:
            state = self.active.get(sequence_id)
            if state is None or state["status"] not in ("running", "held"):
                return {"ok": False, "error": "sequence is not running"}

            state["status"] = "stopped"
            running         : list[str] = []
            for block in state["blocks"].values():
                if block["status"] in ("running", "launching"):
                    if block["job_id"]:
                        running.append(str(block["job_id"]))
                    block["status"] = "cancelled"
                elif block["status"] in ("pending", "held"):
                    block["status"] = "skipped"

        for job_id in running:
            self.processes.stop(job_id)

        self._persist_states()
        self.logger.warning(f"stopped sequence {sequence_id}, {len(running)} running block(s) stopped")
        return {"ok": True, "state": self.state(sequence_id)}

    def clear_state(self, sequence_id: str) -> dict[str, object]:
        """Discards one sequence's finished execution state so the board returns to idle."""
        with self.lock:
            state = self.active.get(sequence_id)
            if state is not None and state["status"] in ("running", "held"):
                return {"ok": False, "error": "stop the sequence before clearing its state"}

            cleared = self.active.pop(sequence_id, None) is not None
            self.released.pop(sequence_id, None)
            self.persisted.pop(sequence_id, None)

        if cleared:
            self.logger.muted(f"cleared execution state of sequence {sequence_id}")
        return {"ok": True, "cleared": cleared}

    def _watch(self) -> None:
        """Scans on the fixed interval forever, logging any scan failure instead of exiting."""
        while True:
            time.sleep(self.settings.interval_s)
            try:
                self.scan()
            except Exception as exc:
                self.logger.error(f"sequence runner error: {exc}")

    def start(self) -> None:
        """Starts the background polling thread that advances sequences forever."""
        worker = threading.Thread(target=self._watch, daemon=True)
        worker.start()
