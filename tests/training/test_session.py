import os

import pytest
import torch

from core.shared import AssignmentEnvironment
from core.training import RunDirectory, Trainer, TrainingPipeline
from tools.logger import NullLogger
from tools.tracker import NullTracker, Tracker
from tests.conftest import FakeWriter


def small_run(cpu_config, tmp_path, name="run"):
    run_dir = tmp_path / name
    run_dir.mkdir()

    cpu_config.io.logdir                    = str(run_dir)
    cpu_config.training.num_updates         = 2
    cpu_config.training.episodes_per_update = 2
    cpu_config.training.minibatch_size      = 8
    cpu_config.training.num_epochs          = 1
    cpu_config.monitor.enabled              = False
    return run_dir


def test_run_directory_creates_a_fresh_run_with_an_active_tracker(cpu_config, tmp_path):
    session = RunDirectory(cpu_config, str(tmp_path)).prepare()

    assert os.path.isdir(session.path)
    assert cpu_config.io.logdir == session.path
    assert session.tracker.active is True

    session.writer.close()


def test_run_directory_uses_the_configured_run_name(cpu_config, tmp_path):
    cpu_config.io.run_name = "named_run"

    session = RunDirectory(cpu_config, str(tmp_path)).prepare()

    assert session.path == os.path.join(str(tmp_path), "named_run")
    session.writer.close()


def test_run_directory_refuses_to_resume_a_missing_run(cpu_config, tmp_path):
    cpu_config.io.resume_from_run = "ghost_run"

    with pytest.raises(FileNotFoundError):
        RunDirectory(cpu_config, str(tmp_path)).prepare()


def test_run_directory_resumes_an_existing_run(cpu_config, tmp_path):
    (tmp_path / "run_prior").mkdir()
    cpu_config.io.resume_from_run = "run_prior"

    session = RunDirectory(cpu_config, str(tmp_path)).prepare()

    assert session.path == str(tmp_path / "run_prior")
    session.writer.close()


def test_a_fresh_run_refuses_to_reuse_an_existing_directory(cpu_config, tmp_path):
    (tmp_path / "taken").mkdir()
    cpu_config.io.run_name = "taken"

    with pytest.raises(FileExistsError):
        RunDirectory(cpu_config, str(tmp_path)).prepare()


def test_training_writes_telemetry_summary_and_a_marked_checkpoint(cpu_config, seeded, fake_vroom, tmp_path):
    run_dir = small_run(cpu_config, tmp_path)
    writer  = FakeWriter()

    Trainer(cpu_config, NullLogger(), Tracker(writer=writer)).train()

    tags = {tag for tag, _, _ in writer.scalars}
    assert {"episode/return", "episode/route_hours", "episode/unassigned"} <= tags
    assert {"rollout/return", "rollout/route_hours", "rollout/unassigned", "rollout/decisions", "rollout/seconds"} <= tags
    assert {"ppo/entropy", "ppo/kl", "ppo/value_loss", "ppo/policy_loss", "ppo/explained_variance", "ppo/learning_rate", "ppo/seconds"} <= tags
    assert sorted(step for tag, _, step in writer.scalars if tag == "episode/return") == [0, 1, 2, 3]
    assert sorted(step for tag, _, step in writer.scalars if tag == "rollout/return") == [0, 1]

    checkpoint = torch.load(run_dir / cpu_config.io.checkpoint_filename, weights_only=False)
    assert checkpoint["training_state"]["task"] == AssignmentEnvironment.TASK
    assert checkpoint["training_state"]["scenario_seed"] == cpu_config.env.scenario_seed
    assert checkpoint["training_state"]["update_index"] == 2
    assert checkpoint["training_state"]["episode_index"] == 4
    assert "optimizer_state_dict" in checkpoint
    assert (run_dir / "model_summary.md").exists()


def test_resume_continues_from_the_checkpoint_counters_and_weights(cpu_config, seeded, fake_vroom, tmp_path):
    run_dir = small_run(cpu_config, tmp_path, name="run_x")
    first   = Trainer(cpu_config, NullLogger(), NullTracker())
    first.train()

    cpu_config.io.resume_from_run   = "run_x"
    cpu_config.training.num_updates = 3
    second                          = Trainer(cpu_config, NullLogger(), NullTracker())

    assert second.update_index == 2
    assert second.episode_index == 4
    assert all(torch.equal(a, b) for a, b in zip(first.policy.state_dict().values(), second.policy.state_dict().values()))

    second.train()

    checkpoint = torch.load(run_dir / cpu_config.io.checkpoint_filename, weights_only=False)
    assert checkpoint["training_state"]["update_index"] == 3
    assert checkpoint["training_state"]["episode_index"] == 6


def test_resume_refuses_another_scenario_seed(cpu_config, seeded, fake_vroom, tmp_path):
    small_run(cpu_config, tmp_path, name="run_y")
    Trainer(cpu_config, NullLogger(), NullTracker()).train()

    cpu_config.io.resume_from_run = "run_y"
    cpu_config.env.scenario_seed += 1

    with pytest.raises(ValueError, match="resume it with --env.scenario_seed 42"):
        Trainer(cpu_config, NullLogger(), NullTracker())


def test_pipeline_trains_into_a_named_run_under_the_runs_root(cpu_config, seeded, fake_vroom, tmp_path):
    small_run(cpu_config, tmp_path, name="scratch")
    cpu_config.io.runs_dir          = str(tmp_path / "runs")
    cpu_config.io.run_name          = "simp_pipeline"
    cpu_config.training.num_updates = 1

    TrainingPipeline(cpu_config, repo_root=tmp_path).run()

    run_dir = tmp_path / "runs" / "simp_pipeline"
    assert (run_dir / cpu_config.io.checkpoint_filename).exists()
    assert (run_dir / "training.log").exists()
    assert any(name.startswith("events.out.tfevents") for name in os.listdir(run_dir))
