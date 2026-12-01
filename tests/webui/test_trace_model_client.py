from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest


def test_the_client_trace_model_passes_its_node_suite() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed on this machine, so the client trace model suite cannot run")

    script = Path(__file__).with_name("trace_model_client_test.mjs")
    result = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=120)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "all " in result.stdout and " passing" in result.stdout
