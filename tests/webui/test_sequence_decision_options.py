from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from config_value_render import ConfigValueRenderer

HARNESS = Path(__file__).with_name("literal_split.mjs")

DICT_VALUES = [
    {"distance_weight": 1.5, "unassigned_penalty_weight": 1.0},
    {"profile": "car", "geometry": True},
]

TYPED = ["(-46.63, -23.55)", "[4, 8, 16]", "'insertions, full'"]


def _split(fields: list, tmp_path: Path) -> list:
    payload = tmp_path / "fields.json"
    payload.write_text(json.dumps(fields), encoding="utf-8")

    result = subprocess.run([shutil.which("node"), str(HARNESS), str(payload)], capture_output=True, text=True, timeout=60)

    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is required to run the front-end literal helper")
def test_rendered_dicts_and_bracketed_candidates_stay_one_candidate_each(tmp_path):
    options = [ConfigValueRenderer.render(value) for value in DICT_VALUES] + TYPED

    assert _split([", ".join(options)], tmp_path) == [options]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is required to run the front-end literal helper")
def test_scalar_candidates_split_at_every_comma_and_drop_blanks(tmp_path):
    assert _split(["50, 200 ,, 400", "", "cuda"], tmp_path) == [["50", "200", "400"], [], ["cuda"]]
