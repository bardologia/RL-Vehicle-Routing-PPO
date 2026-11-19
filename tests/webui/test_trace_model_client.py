"""Runs the browser-side trace model tests under node.

The Episode and Lab views read assignment-v1 traces through
``static/js/episode/trace_model.js`` and name lanes through
``static/js/episode/encoding.js``. ``trace_model_client_test.mjs`` exercises
both on synthetic traces; this test runs that script and reports its outcome.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name("trace_model_client_test.mjs")


def test_the_client_trace_model_passes_its_node_suite():
    """Every case of the node suite passes; skipped only where node is not installed."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed on this machine, so the client trace model suite cannot run")

    result = subprocess.run([node, str(SCRIPT)], capture_output=True, text=True, timeout=120)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "all " in result.stdout and " passing" in result.stdout
