import io
import json
import time
from pathlib import Path

import pytest

from core.inference     import EvaluationPipeline, InferencePipeline
from model.policy_model import Policy, PolicyCheckpoint
from tools.logger       import NullLogger

from politeness         import JobPoliteness
from process_manager    import ProcessManager
from sequence_decisions import SequenceDecisions
from system_monitor     import SystemMonitor
from web_logger         import WebLogger

WEBUI_DIR  = Path(__file__).resolve().parents[2] / "webui"
WEBUI_ROOT = WEBUI_DIR
SLEEP_LONG = "import time\ntime.sleep(30)\n"
ARGS_DUMP  = "import pathlib, sys\npathlib.Path('argv.txt').write_text(' '.join(sys.argv[1:]))\n"


class FakeHandler:
    def __init__(self, command: str, path: str, body: bytes = b"", headers: dict[str, str] | None = None) -> None:
        self.command = command
        self.path    = path
        self.headers = {"Content-Length": str(len(body)), **(headers or {})}
        self.rfile   = io.BytesIO(body)
        self.wfile   = io.BytesIO()
        self.status  = 0
        self.sent    : dict[str, str] = {}

    def send_response(self, status: int) -> None:
        self.status = status

    def send_header(self, name: str, value: str) -> None:
        self.sent[name] = value

    def end_headers(self) -> None:
        return

    def payload(self) -> dict[str, object]:
        return json.loads(self.wfile.getvalue().decode("utf-8"))


class StubPaths:
    def __init__(self, root: Path) -> None:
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
        return (self.main_dir / f"{key}.py").exists()

    def script_entry(self, key: str) -> dict[str, object]:
        return {"path": self.main_dir / f"{key}.py", "rel": f"main/{key}.py", "config_module": "configuration", "config_class": "Config"}


class StubDescriber:
    def describe(self, key: str, interpreter: str, overrides: dict[str, object] | None) -> str:
        return f"stub description for {key}"


LEAVES = {
    "train"    : {"io.run_name": "None", "training.num_updates": "100", "training.device": "cuda", "training.num_epochs": "5"},
    "evaluate" : {"io.run_name": "None", "evaluation.episodes": "200", "training.device": "cuda"},
}


class FakeResolver:
    def __init__(self, leaves_by_key: dict[str, dict[str, str]]) -> None:
        self.leaves_by_key = leaves_by_key

    def resolve(self, key: str, interpreter: str) -> dict[str, object]:
        leaves = self.leaves_by_key.get(key)
        if leaves is None:
            return {"ok": False, "error": "unresolvable"}
        return {"ok": True, "leaves": [{"path": path, "value": value} for path, value in leaves.items()]}


class FakeInterpreters:
    def preferred_interpreter(self, key: str = "") -> str:
        return "/usr/bin/python3"


def decision_engine(leaves: dict[str, dict[str, str]] | None = None) -> SequenceDecisions:
    return SequenceDecisions(FakeResolver(LEAVES if leaves is None else leaves), FakeInterpreters(), WebLogger())


def job_record(manager: ProcessManager, job_id: str) -> dict[str, object]:
    with manager.lock:
        return dict(manager.jobs[job_id])


def wait_for_status(manager: ProcessManager, job_id: str, status: str, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if job_record(manager, job_id)["status"] == status:
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def make_manager(tmp_path):
    built = []

    def build(scripts: dict[str, str]) -> ProcessManager:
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
    return SystemMonitor(StubPaths(tmp_path), WebLogger())


class TempPaths:
    def __init__(self, root: Path) -> None:
        self.repo_root     = root
        self.static_dir    = root / "static"
        self.runs_dir      = root / "runs"
        self.episodes_dir  = root / "state" / "episodes"
        self.scenarios_dir = root / "state" / "scenarios"
        self.buildings_dir = root / "state" / "buildings"

        self.runs_dir.mkdir(parents=True)
        self.static_dir.mkdir(parents=True)

    def run_dir(self, name: str) -> Path:
        return self.runs_dir / name


@pytest.fixture
def paths(tmp_path):
    return TempPaths(tmp_path)


def save_checkpoint(run_dir: Path, config, training_state: dict[str, object] | None = None) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    PolicyCheckpoint().save(Policy(config.model), config.model, config.io.checkpoint_filename, str(run_dir), training_state=training_state or {"scenario_seed": 42, "episode_index": 64, "update_index": 1})


@pytest.fixture
def evaluated_run(paths, cpu_config, seeded, fake_vroom):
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
