"""Run output directory and checkpoint I/O configuration."""

from dataclasses import dataclass


@dataclass
class IOConfig:
    """Paths and filenames controlling where a run writes checkpoints and logs.

    Attributes:
        runs_dir            : Root directory containing individual run folders.
        run_name            : Optional explicit folder name for the run; timestamped when None.
        logdir              : Optional explicit TensorBoard log directory override.
        checkpoint_filename : Filename of the saved policy checkpoint inside a run folder.
        resume_from_run     : Optional name of a previous run whose checkpoint seeds this run.
    """

    runs_dir            : str        = "runs"
    run_name            : str | None = None
    logdir              : str | None = None
    checkpoint_filename : str        = "graph_ppo_policy.pt"
    resume_from_run     : str | None = None
