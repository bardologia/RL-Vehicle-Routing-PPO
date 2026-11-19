import io
import json
import sys
import time
from pathlib import Path

import pytest

WEBUI_DIR = Path(__file__).resolve().parents[2] / "webui"
if str(WEBUI_DIR) not in sys.path:
    sys.path.insert(0, str(WEBUI_DIR))

from core.inference     import EvaluationPipeline, InferencePipeline
from model.policy_model import Policy, PolicyCheckpoint
from tools.logger       import NullLogger

from politeness         import JobPoliteness
from process_manager    import ProcessManager
from sequence_decisions import SequenceDecisions
from system_monitor     import SystemMonitor
from web_logger         import WebLogger

WEBUI_ROOT = WEBUI_DIR
SLEEP_LONG = "import time\ntime.sleep(30)\n"
ARGS_DUMP  = "import pathlib, sys\npathlib.Path('argv.txt').write_text(' '.join(sys.argv[1:]))\n"


class FakeHandler:
    """Stand-in for a BaseHTTPRequestHandler capturing the response it is sent.

    Attributes:
        command : HTTP method of the simulated request.
        path    : Request path including any query string.
        headers : Request headers, always carrying Content-Length.
        rfile   : Readable stream over the request body.
        wfile   : Writable stream collecting the response body.
        status  : Status code passed to send_response.
        sent    : Response headers passed to send_header, keyed by name.
    """

    def __init__(self, command: str, path: str, body: bytes = b"", headers: dict | None = None) -> None:
        """Builds a simulated request with the given method, path, raw body and extra headers."""
        self.command = command
        self.path    = path
        self.headers = {"Content-Length": str(len(body)), **(headers or {})}
        self.rfile   = io.BytesIO(body)
        self.wfile   = io.BytesIO()
        self.status  = 0
        self.sent    = {}

    def send_response(self, status: int) -> None:
        """Records the response status code."""
        self.status = status

    def send_header(self, name: str, value: str) -> None:
        """Records a response header."""
        self.sent[name] = value

    def end_headers(self) -> None:
        """Ends the header block, which the fake does not need to act on."""
        return

    def payload(self) -> dict:
        """Returns the response body decoded as JSON."""
        return json.loads(self.wfile.getvalue().decode("utf-8"))


class StubPaths:
    """Minimal stand-in for the console path registry rooted at a temporary directory.

    Attributes:
        repo_root      : Root of the fake repository.
        webui_dir      : The real webui directory, where the value renderer lives.
        main_dir       : Directory holding the entry-point scripts.
        config_dir     : Directory standing in for the configuration package.
        runs_dir       : Root of the run-output tree.
        logs_dir       : Root of the console's state tree.
        jobs_dir       : Directory of the attached jobs' transcripts.
        telemetry_dir  : Directory of the persisted histories.
        saved_runs_dir : Directory for saved run definitions.
        templates_dir  : Directory for config templates.
        sequences_dir  : Directory for experiment sequence definitions.
    """

    def __init__(self, root: Path) -> None:
        """Derives the standard subdirectories from a root path."""
        self.repo_root      = root
        self.webui_dir      = WEBUI_DIR
        self.main_dir       = root / "main"
        self.config_dir     = root / "configuration"
        self.runs_dir       = root / "runs"
        self.logs_dir       = root / "logs" / "webui"
        self.jobs_dir       = self.logs_dir / "jobs"
        self.telemetry_dir  = self.logs_dir / "telemetry"
        self.saved_runs_dir = self.logs_dir / "saved_runs"
        self.templates_dir  = self.logs_dir / "config_templates"
        self.sequences_dir  = self.logs_dir / "sequences"

    def has_script(self, key: str) -> bool:
        """Returns whether an entry script exists for the given key."""
        return (self.main_dir / f"{key}.py").exists()

    def script_entry(self, key: str) -> dict:
        """Returns the absolute path and repo-relative path of an entry script."""
        return {"path": self.main_dir / f"{key}.py", "rel": f"main/{key}.py", "config_module": "configuration", "config_class": "Config"}


class StubDescriber:
    """Job describer stand-in returning a fixed sentence per script key."""

    def describe(self, key: str, interpreter: str, overrides: dict | None) -> str:
        """Returns a constant description mentioning the script key."""
        return f"stub description for {key}"


LEAVES = {
    "train"    : {"io.run_name": "None", "training.num_updates": "100", "training.device": "cuda", "training.num_epochs": "5"},
    "evaluate" : {"io.run_name": "None", "evaluation.episodes": "200", "training.device": "cuda"},
}


class FakeResolver:
    """Config-resolver stand-in returning fixed leaves with default values per entry-point key.

    Attributes:
        leaves_by_key : Leaf path-to-default mappings keyed by entry-point key.
    """

    def __init__(self, leaves_by_key: dict) -> None:
        """Stores the per-key leaf defaults."""
        self.leaves_by_key = leaves_by_key

    def resolve(self, key: str, interpreter: str) -> dict:
        """Returns the configured leaves for the key, or a failed result when absent."""
        leaves = self.leaves_by_key.get(key)
        if leaves is None:
            return {"ok": False, "error": "unresolvable"}
        return {"ok": True, "leaves": [{"path": path, "value": value} for path, value in leaves.items()]}


class FakeInterpreters:
    """Launcher stand-in exposing only the interpreter choice the decision engine needs."""

    def preferred_interpreter(self, key: str = "") -> str:
        """Returns a fixed interpreter path."""
        return "/usr/bin/python3"


def decision_engine(leaves: dict | None = None) -> SequenceDecisions:
    """Returns a decision engine resolving against the fake leaf table.

    Args:
        leaves : Leaf defaults keyed by entry-point key; the shared table when omitted.
    """
    return SequenceDecisions(FakeResolver(LEAVES if leaves is None else leaves), FakeInterpreters(), WebLogger())


def job_record(manager: ProcessManager, job_id: str) -> dict:
    """Returns a snapshot copy of a job record taken under the manager lock."""
    with manager.lock:
        return dict(manager.jobs[job_id])


def wait_for_status(manager: ProcessManager, job_id: str, status: str, timeout: float = 10.0) -> bool:
    """Polls until a job reaches a given status, returning whether it did before the timeout."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if job_record(manager, job_id)["status"] == status:
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def make_manager(tmp_path):
    """Yields a factory building a ProcessManager over named throwaway scripts, stopping all jobs on teardown."""
    built = []

    def build(scripts: dict) -> ProcessManager:
        directory = tmp_path / "main"
        directory.mkdir(parents=True, exist_ok=True)

        for name, body in scripts.items():
            (directory / f"{name}.py").write_text(body)

        paths   = StubPaths(tmp_path)
        logger  = WebLogger()
        manager = ProcessManager(paths, logger, StubDescriber(), JobPoliteness(paths, logger), {name: name.replace("_", " ").title() for name in scripts})
        built.append(manager)

        return manager

    yield build

    for manager in built:
        manager.stop_all()


@pytest.fixture
def monitor(tmp_path, monkeypatch):
    """Returns a SystemMonitor over a temporary root; its sampling threads are never started."""
    return SystemMonitor(StubPaths(tmp_path), WebLogger())


class TempPaths:
    """Project paths of the analysis services rooted at a temporary directory.

    Attributes:
        repo_root     : Root of the fake project.
        static_dir    : Frontend files served under /static.
        runs_dir      : Run directories.
        episodes_dir  : Recordings of the episode service.
        scenarios_dir : Saved Lab scenarios.
        buildings_dir : Cached building tiles.
    """

    def __init__(self, root: Path) -> None:
        """Derives the directories from the root and creates the runs and static ones."""
        self.repo_root     = root
        self.static_dir    = root / "static"
        self.runs_dir      = root / "runs"
        self.episodes_dir  = root / "state" / "episodes"
        self.scenarios_dir = root / "state" / "scenarios"
        self.buildings_dir = root / "state" / "buildings"

        self.runs_dir.mkdir(parents=True)
        self.static_dir.mkdir(parents=True)

    def run_dir(self, name: str) -> Path:
        """Returns the directory of the run called `name`."""
        return self.runs_dir / name


@pytest.fixture
def paths(tmp_path):
    """Returns analysis paths rooted at a temporary directory."""
    return TempPaths(tmp_path)


def save_checkpoint(run_dir: Path, config, training_state: dict | None = None) -> None:
    """Writes a freshly initialised assignment-v1 checkpoint into a run directory."""
    run_dir.mkdir(parents=True, exist_ok=True)
    PolicyCheckpoint().save(Policy(config.model), config.model, config.io.checkpoint_filename, str(run_dir), training_state=training_state or {"scenario_seed": 42, "episode_index": 64, "update_index": 1})


@pytest.fixture
def evaluated_run(paths, cpu_config, seeded, fake_vroom):
    """Returns run_a under the temporary runs directory with a checkpoint, a real four-scenario evaluation report at seed 1,000,000 and a real inference trace at seed 2,000,000, all played on the fake VROOM."""
    run_dir = paths.run_dir("run_a")
    save_checkpoint(run_dir, cpu_config)

    cpu_config.io.runs_dir         = str(paths.runs_dir)
    cpu_config.io.run_name         = "run_a"
    cpu_config.env.jobs_min        = 4
    cpu_config.env.jobs_max        = 8
    cpu_config.evaluation.episodes = 4
    cpu_config.evaluation.workers  = 2

    EvaluationPipeline(cpu_config, repo_root=paths.repo_root, logger=NullLogger()).run()
    InferencePipeline(cpu_config, repo_root=paths.repo_root, logger=NullLogger()).run()
    return run_dir
