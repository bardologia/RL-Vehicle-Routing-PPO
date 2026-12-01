"""Run directory and pipeline of a training run: resolves the directory, opens the TensorBoard writer and the log, and starts the trainer."""

import os
from dataclasses import dataclass
from datetime    import datetime
from pathlib     import Path
from typing      import Self

from torch.utils.tensorboard import SummaryWriter

from configuration      import Config
from model.policy_model import Policy
from tools.logger       import Logger
from tools.tracker      import Tracker
from .training          import Trainer


@dataclass(frozen=True)
class SessionSpec:
    """Directory-naming and logging constants of a training session.

    Attributes:
        run_name_format : Strftime format for unnamed fresh runs.
        logger_name     : Logger name for the training log file.
        logger_level    : Logging level for the training logger.
    """

    run_name_format : str = "run_%Y%m%d-%H%M%S"
    logger_name     : str = "training"
    logger_level    : str = "INFO"


class RunDirectory:
    """Resolves the directory of a fresh or resumed run and opens its TensorBoard writer.

    Attributes:
        config    : Config whose io section names the run; `io.logdir` is set to the resolved path.
        runs_root : Absolute directory holding the runs.
        spec      : SessionSpec holding default run naming format.
        path      : Resolved run directory, None until `prepare`.
        writer    : SummaryWriter of the run, None until `prepare`.
        tracker   : Tracker over the writer, None until `prepare`.
    """

    def __init__(self, config: Config, runs_root: str, spec: SessionSpec = SessionSpec()) -> None:
        """Keep the config and the runs root."""
        self.config    = config
        self.runs_root = runs_root
        self.spec      = spec

        self.path    : str | None           = None
        self.writer  : SummaryWriter | None = None
        self.tracker : Tracker | None       = None

    def _resolve_path(self) -> str:
        """Return the run directory: the existing one of `io.resume_from_run`, or a new one named `io.run_name` or by the start time.

        Raises:
            FileNotFoundError : When the run to resume does not exist.
            FileExistsError   : When a fresh run would reuse an existing directory.
        """
        resume_name = self.config.io.resume_from_run

        if resume_name:
            path = os.path.join(self.runs_root, resume_name)
            if not os.path.isdir(path):
                raise FileNotFoundError(f"Cannot resume run '{resume_name}': directory does not exist at {path}")
            return path

        run_name = self.config.io.run_name or datetime.now().strftime(self.spec.run_name_format)
        path     = os.path.join(self.runs_root, run_name)

        if os.path.isdir(path):
            raise FileExistsError(f"Run directory already exists at {path}; choose another io.run_name or set io.resume_from_run to continue it")
        return path

    def _open_writer(self) -> None:
        """Create the directory and open the writer and the tracker."""
        os.makedirs(self.path, exist_ok=True)

        self.writer  = SummaryWriter(log_dir=self.path)
        self.tracker = Tracker(writer=self.writer)

    def prepare(self) -> Self:
        """Resolve the run directory, point `io.logdir` at it and open the writer."""
        self.path             = self._resolve_path()
        self.config.io.logdir = self.path

        self._open_writer()
        return self


class TrainingPipeline:
    """Entry pipeline of main/train.py.

    Attributes:
        config    : Config of the run, after the command-line overrides.
        repo_root : Repository root that a relative `io.runs_dir` resolves against.
        spec      : SessionSpec holding session naming and logger constants.
        runs_root : Absolute runs directory.
        session   : RunDirectory of the run.
        logger    : Logger writing training.log in the run directory.
        trainer   : Trainer of the run.
    """

    def __init__(self, config: Config, repo_root: str | Path, spec: SessionSpec = SessionSpec()) -> None:
        """Keep the config and the repository root."""
        self.config    = config
        self.repo_root = repo_root
        self.spec      = spec

        self.runs_root : str | None          = None
        self.session   : RunDirectory | None = None
        self.logger    : Logger | None       = None
        self.trainer   : Trainer | None      = None

    def _resolve_paths(self) -> None:
        """Make `io.runs_dir` absolute."""
        runs_dir                = self.config.io.runs_dir
        self.runs_root          = runs_dir if os.path.isabs(runs_dir) else os.path.join(str(self.repo_root), runs_dir)
        self.config.io.runs_dir = self.runs_root

    def _open_session(self) -> None:
        """Resolve the run directory and open its writer."""
        self.session = RunDirectory(self.config, self.runs_root, spec=self.spec).prepare()

    def _build_logger(self) -> None:
        """Open training.log, appending when the run resumes."""
        self.logger = Logger(log_dir=self.config.io.logdir, name=self.spec.logger_name, level=self.spec.logger_level, append=bool(self.config.io.resume_from_run))

    def _build_trainer(self) -> None:
        """Build the trainer on the session's tracker."""
        self.trainer = Trainer(config=self.config, logger=self.logger, tracker=self.session.tracker)

    def run(self) -> Policy:
        """Prepare the run and train; return the trained policy."""
        self._resolve_paths()
        self._open_session()
        self._build_logger()
        self._build_trainer()

        try:
            return self.trainer.train()
        finally:
            self.session.tracker.close()
