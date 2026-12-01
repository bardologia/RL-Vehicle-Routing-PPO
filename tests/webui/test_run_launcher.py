from __future__ import annotations

import json
import sys

import pytest

from routers.dispatch       import HttpExchange
from routers.launch_routers import JobRouter
from run_launcher           import RunLauncher
from web_logger             import WebLogger

from tests.webui.conftest import FakeHandler


class SpyProcesses:

    def __init__(self) -> None:
        self.calls = []

    def launch(self, key, interpreter, overrides=None, follow_up=None, detach=False) -> dict:
        if any(" " in path for path in (overrides or {})):
            raise ValueError("invalid override key 'bad key'")
        self.calls.append(("launch", key, interpreter, overrides, follow_up, detach))
        return {"ok": True, "job_id": "job-1"}

    def enqueue(self, key, interpreter, overrides=None, follow_up=None, detach=False) -> dict:
        self.calls.append(("enqueue", key, interpreter, overrides, follow_up, detach))
        return {"ok": True, "job_id": "job-2", "queued": True}

    def adopt_orphans(self) -> int:
        return 0

    def list_jobs(self) -> list:
        return []


class InterpreterPaths:

    def discover_interpreters(self) -> list:
        return [{"label": "conda:routing-ppo", "path": sys.executable, "current": True}]

    def preferred_interpreter(self, interpreters: list, key: str = "") -> str:
        return interpreters[0]["path"]

    def has_script(self, key: str) -> bool:
        return key in ("train", "evaluate", "infer")


@pytest.fixture
def launcher():
    return RunLauncher(InterpreterPaths(), WebLogger(), SpyProcesses())


def test_an_unknown_interpreter_is_refused(launcher):
    result = launcher.execute("train", "/usr/bin/nope", {}, None, False, False)

    assert result["ok"] is False and "unknown interpreter" in result["error"]
    assert launcher.processes.calls == []


def test_queue_selects_enqueue_and_otherwise_launches(launcher):
    launcher.execute("train", sys.executable, {"training.num_updates": "4"}, "evaluate", False, False)
    launcher.execute("evaluate", sys.executable, {}, None, True, True)

    assert launcher.processes.calls == [
        ("launch", "train", sys.executable, {"training.num_updates": "4"}, "evaluate", False),
        ("enqueue", "evaluate", sys.executable, {}, None, True),
    ]


def test_a_malformed_override_key_is_a_failed_result(launcher):
    result = launcher.execute("train", sys.executable, {"bad key": "1"}, None, False, False)

    assert result == {"ok": False, "error": "invalid override key 'bad key'"}


def _post(router: JobRouter, body: dict) -> FakeHandler:
    handler  = FakeHandler("POST", "/api/run", json.dumps(body).encode(), {"Content-Type": "application/json"})
    exchange = HttpExchange.of(handler)
    exchange.read_body()
    assert router.handle(exchange)
    return handler


def test_the_run_route_passes_the_launch_body_through(launcher):
    router  = JobRouter(InterpreterPaths(), launcher.processes, launcher, None)
    handler = _post(router, {"script_key": "infer", "overrides": {"io.run_name": "remake_ppo"}, "follow_up": "", "detach": True, "queue": False})

    assert handler.status == 200 and handler.payload() == {"ok": True, "job_id": "job-1"}
    assert launcher.processes.calls == [("launch", "infer", sys.executable, {"io.run_name": "remake_ppo"}, None, True)]


def test_the_run_route_refuses_an_unknown_entry_point(launcher):
    router  = JobRouter(InterpreterPaths(), launcher.processes, launcher, None)
    handler = _post(router, {"script_key": "nope"})

    assert handler.status == 404
    assert launcher.processes.calls == []
