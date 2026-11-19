"""Tests of the checkpoint catalog: loadability through PolicyCheckpoint.restore, the restore cache keyed by modification time, the policy it serves and the refusals it answers."""

import os

import pytest
import torch

from checkpoint_catalog import CheckpointCatalog
from project_paths      import RunLayout
from web_errors         import ApiError
from tests.webui.conftest import save_checkpoint


def catalog(paths):
    """Returns a catalog over the temporary runs directory."""
    return CheckpointCatalog(RunLayout(paths))


def rewrite(run_dir, mutate):
    """Loads a run's checkpoint, applies a mutation and saves it back with a later modification time."""
    path       = run_dir / "graph_ppo_policy.pt"
    checkpoint = torch.load(path, weights_only=False)
    mutate(checkpoint)
    torch.save(checkpoint, path)
    os.utime(path, (path.stat().st_mtime + 10, path.stat().st_mtime + 10))


def test_an_assignment_checkpoint_loads_with_its_counters(paths, cpu_config):
    save_checkpoint(paths.run_dir("good"), cpu_config, {"episode_index": 1920, "update_index": 30})
    paths.run_dir("empty").mkdir()

    entries = catalog(paths).list()

    assert [entry["run"] for entry in entries] == ["good"]
    assert (entries[0]["loadable"], entries[0]["reason"], entries[0]["update_index"], entries[0]["episode_index"], entries[0]["reports"]) == (True, None, 30, 1920, [])


def test_a_checkpoint_without_the_task_marker_is_refused_with_the_reason(paths, cpu_config):
    run_dir = paths.run_dir("old")
    save_checkpoint(run_dir, cpu_config)
    rewrite(run_dir, lambda checkpoint: checkpoint["training_state"].pop("task"))

    status = catalog(paths).status(run_dir)

    assert (status["has_checkpoint"], status["loadable"], status["update_index"]) == (True, False, None)
    assert "not an assignment-v1 checkpoint" in status["reason"]


def test_weights_that_do_not_fit_the_stored_widths_are_refused(paths, cpu_config):
    run_dir = paths.run_dir("bent")
    save_checkpoint(run_dir, cpu_config)
    rewrite(run_dir, lambda checkpoint: checkpoint["model_state_dict"].update({"extra.weight": torch.zeros(1)}))

    status = catalog(paths).status(run_dir)

    assert status["loadable"] is False
    assert "extra.weight" in status["reason"]


def test_the_restore_is_cached_until_the_file_changes(paths, cpu_config, monkeypatch):
    run_dir = paths.run_dir("good")
    save_checkpoint(run_dir, cpu_config)

    built   = catalog(paths)
    calls   = []
    restore = built._restore
    monkeypatch.setattr(built, "_restore", lambda path: calls.append(path) or restore(path))

    first = built.policy("good")
    assert built.policy("good") is first
    assert built.status(run_dir)["loadable"] is True
    assert len(calls) == 1
    assert not first.training

    rewrite(run_dir, lambda checkpoint: checkpoint["training_state"].update({"task": "dynamic-routing"}))
    assert built.status(run_dir)["loadable"] is False
    assert len(calls) == 2


def test_a_run_without_a_checkpoint_has_no_verdict(paths):
    paths.run_dir("empty").mkdir()

    status = catalog(paths).status(paths.run_dir("empty"))

    assert status == {"has_checkpoint": False, "loadable": None, "reason": None, "mtime": None, "update_index": None, "episode_index": None}


def test_policy_refuses_unknown_runs_missing_and_unloadable_checkpoints(paths, cpu_config):
    paths.run_dir("empty").mkdir()
    save_checkpoint(paths.run_dir("old"), cpu_config)
    rewrite(paths.run_dir("old"), lambda checkpoint: checkpoint["training_state"].pop("task"))

    for name, status in (("nope", 404), ("../old", 404), (None, 404), ("empty", 404), ("old", 400)):
        with pytest.raises(ApiError) as raised:
            catalog(paths).policy(name)
        assert raised.value.status == status, name
