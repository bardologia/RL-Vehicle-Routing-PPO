"""Model inference of the assignment-v1 task: the run directory lookup, the policy restored from a run, and the pipeline that records one model episode."""

import os
from typing import Dict

from model.policy_model import PolicyCheckpoint
from tools.logger       import Logger
from .agents            import ModelAgent
from .recording         import EpisodeRecorder, TraceFile


class RunLocator:
    """Finds the run directory that `io.run_name` names under `io.runs_dir`.

    Attributes:
        io_config : IOConfig naming the run and the runs directory.
        repo_root : Repository root a relative `io.runs_dir` resolves against.
    """

    def __init__(self, io_config, repo_root):
        """Keep the io section and the repository root."""
        self.io_config = io_config
        self.repo_root = repo_root

    def resolve(self) -> str:
        """Return the absolute run directory.

        Raises:
            ValueError        : When `io.run_name` is not set.
            FileNotFoundError : When the run directory does not exist.
        """
        if not self.io_config.run_name:
            raise ValueError("io.run_name must name the run directory whose checkpoint is loaded")

        runs_root = self.io_config.runs_dir if os.path.isabs(self.io_config.runs_dir) else os.path.join(str(self.repo_root), self.io_config.runs_dir)
        run_dir   = os.path.join(runs_root, self.io_config.run_name)

        if not os.path.isdir(run_dir):
            raise FileNotFoundError(f"Run directory not found: {run_dir}")
        return run_dir


class ModelInference:
    """The policy of one run, restored from its checkpoint on the CPU, where single-graph forward passes are faster than on the GPU.

    Attributes:
        run_dir    : Run directory holding the checkpoint.
        policy     : Policy in eval mode, built with the widths stored in the checkpoint.
        checkpoint : Checkpoint dict; its training_state carries the task, the model widths and the episode and update counters.
    """

    DEVICE = "cpu"

    def __init__(self, run_dir: str, checkpoint_filename: str):
        """Restore the run's policy.

        Raises:
            ValueError : When the checkpoint is not an assignment-v1 checkpoint.
        """
        self.run_dir                 = run_dir
        self.policy, self.checkpoint = PolicyCheckpoint().restore(checkpoint_filename, run_dir, self.DEVICE)

    @property
    def training_state(self) -> Dict:
        """Return the checkpoint's training state."""
        return self.checkpoint["training_state"]

    def agent(self, greedy: bool = True) -> ModelAgent:
        """Return the model agent playing the restored policy."""
        return ModelAgent(self.policy, greedy)


class InferencePipeline:
    """Entry pipeline of main/infer.py: records the run's policy on the scenario of `inference.seed` and writes the trace to inference_seed<seed>.json in the run directory.

    Attributes:
        config    : Config of the inference, after the command-line overrides.
        repo_root : Repository root that a relative `io.runs_dir` resolves against.
        logger    : Logger receiving the summary and the step table.
        run_dir   : Resolved run directory.
        inference : ModelInference of the run.
        trace     : Recorded trace.
        path      : Path of the written trace file.
    """

    def __init__(self, config, repo_root, logger=None):
        """Keep the config and the repository root."""
        self.config    = config
        self.repo_root = repo_root
        self.logger    = logger or Logger(name="inference")

        self.run_dir   = None
        self.inference = None
        self.trace     = None
        self.path      = None

    def _resolve_run(self) -> None:
        """Resolve the run directory."""
        self.run_dir = RunLocator(self.config.io, self.repo_root).resolve()

    def _load_model(self) -> None:
        """Restore the run's policy."""
        self.inference = ModelInference(self.run_dir, self.config.io.checkpoint_filename)

    def _record(self) -> None:
        """Record the model on the scenario sampled for `inference.seed`."""
        seed       = self.config.inference.seed
        recorder   = EpisodeRecorder(self.config, logger=self.logger)
        scenario   = recorder.environment.sampler.sample(seed)
        self.trace = recorder.record(self.inference.agent(self.config.inference.greedy), scenario, seed)

    def _write_trace(self) -> None:
        """Write the trace into the run directory."""
        self.path = TraceFile().write(os.path.join(self.run_dir, f"inference_seed{self.config.inference.seed}.json"), self.trace)

    def _report(self) -> None:
        """Log one line per step and the episode summary."""
        self.logger.section("[Inference]")

        for frame in self.trace["steps"]:
            chosen = frame["probabilities"][frame["vehicle"]]
            placed = f"+{frame['cost_increase'] / 3600.0:.3f} h" if frame["fitted"] else "unassigned"
            self.logger.info(f"Job {frame['job_id']:>2} -> vehicle {frame['vehicle']} (p {chosen:.2f}, greedy {frame['best']}): {placed}, reward {frame['reward']:+.3f}, regret {frame['regret']:.3f}, route hours {frame['route_hours']:.3f}")

        self.logger.kv_table({key: round(value, 3) if isinstance(value, float) else value for key, value in self.trace["summary"].items()}, title=f"Inference: {self.config.io.run_name}, seed {self.config.inference.seed}")
        self.logger.info(f"Trace written to {self.path}")

    def run(self) -> Dict:
        """Restore the policy, record the episode, write the trace and report; return the trace."""
        self._resolve_run()
        self._load_model()
        self._record()
        self._write_trace()
        self._report()
        return self.trace
