"""Runs the browser-side Diagnose statistics tests under node.

The Diagnose and Overview views draw Student t intervals and the paired
difference by scenario size through ``static/js/diagnose/statistics.js``.
``diagnose_statistics_client_test.mjs`` checks its quantiles against scipy and
its groups on a synthetic report; this test runs that script and reports its
outcome.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name("diagnose_statistics_client_test.mjs")


def test_the_client_diagnose_statistics_pass_their_node_suite():
    """Every case of the node suite passes; skipped only where node is not installed."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed on this machine, so the client statistics suite cannot run")

    result = subprocess.run([node, str(SCRIPT)], capture_output=True, text=True, timeout=120)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "all " in result.stdout and " passing" in result.stdout
