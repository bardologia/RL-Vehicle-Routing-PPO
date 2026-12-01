from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest


def test_the_client_diagnose_statistics_pass_their_node_suite() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed on this machine, so the client statistics suite cannot run")

    script = Path(__file__).with_name("diagnose_statistics_client_test.mjs")
    result = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=120)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "all " in result.stdout and " passing" in result.stdout
