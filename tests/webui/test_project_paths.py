from __future__ import annotations

import sys

import pytest

from project_paths import ProjectPaths, project_path_spec


def _root(path):
    for name in project_path_spec.required_dirs:
        (path / name).mkdir(parents=True)
    return path


def test_a_root_override_moves_every_state_directory(tmp_path):
    paths = ProjectPaths(_root(tmp_path))

    assert paths.repo_root == tmp_path
    assert paths.runs_dir == tmp_path / "runs"
    for directory in (paths.jobs_dir, paths.saved_runs_dir, paths.templates_dir, paths.sequences_dir, paths.telemetry_dir, paths.episodes_dir):
        assert directory.parent == tmp_path / "logs" / "webui"
    assert paths.static_dir == ProjectPaths().static_dir


def test_a_root_that_is_not_a_checkout_is_refused(tmp_path):
    with pytest.raises(ValueError, match="missing main, configuration, core, webui"):
        ProjectPaths(tmp_path)


def test_the_entry_registry_names_the_three_scripts(tmp_path):
    paths = ProjectPaths(_root(tmp_path))
    entry = paths.script_entry("infer")

    assert [key for key in ("pretrain", "train", "evaluate", "infer", "diagnose", "tune") if paths.has_script(key)] == ["train", "evaluate", "infer"]
    assert (entry["path"], entry["rel"], entry["config_module"], entry["config_class"]) == (tmp_path / "main" / "infer.py", "main/infer.py", "configuration", "Config")
    for key in ("pretrain", "diagnose"):
        with pytest.raises(KeyError):
            paths.script_entry(key)


def test_the_routing_environment_is_preferred(tmp_path):
    paths = ProjectPaths(_root(tmp_path))
    found = [{"label": "conda:base", "path": "/base/python"}, {"label": "conda:routing-ppo", "path": "/env/python"}]

    assert paths.preferred_interpreter(found) == "/env/python"
    assert paths.preferred_interpreter(found[:1]) == "/base/python"
    assert paths.preferred_interpreter([]) == sys.executable
