import pytest

from model.policy_model import Policy, PolicyCheckpoint


@pytest.fixture
def trained_run(cpu_config, tmp_path, seeded, fake_vroom):
    """A run directory under tmp_path/runs holding a freshly initialised assignment-v1 checkpoint, with cpu_config.io pointing at it."""
    run_dir = tmp_path / "runs" / "run"
    run_dir.mkdir(parents=True)

    PolicyCheckpoint().save(Policy(cpu_config.model), cpu_config.model, cpu_config.io.checkpoint_filename, str(run_dir), training_state={"scenario_seed": 42, "episode_index": 64, "update_index": 1})

    cpu_config.io.runs_dir          = str(tmp_path / "runs")
    cpu_config.io.run_name          = "run"
    cpu_config.env.jobs_min         = 4
    cpu_config.env.jobs_max         = 8
    cpu_config.evaluation.episodes  = 4
    cpu_config.evaluation.workers   = 2
    return run_dir
