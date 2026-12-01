"""Command-line entry point for held-out policy evaluation."""

from dataclasses import dataclass
from pathlib     import Path

from _bootstrap import repo_root

from configuration     import Config, config
from configuration.cli import ConfigCli
from core.inference    import EvaluationPipeline
from tools.logger      import Logger


@dataclass(frozen=True)
class EvaluateEntrySettings:
    """Default logger settings for the evaluation entry point.

    Attributes:
        logger_name : Name assigned to the evaluation console logger.
    """

    logger_name : str = "evaluation"


evaluate_entry_settings = EvaluateEntrySettings()


class EvaluateEntry:
    """Applies CLI overrides and runs the held-out evaluation pipeline.

    Attributes:
        config      : Root configuration passed to the evaluation pipeline.
        repo_root   : Repository root directory used for resolving relative run paths.
        logger_name : Logger identifier used for evaluation output.
    """

    def __init__(self, target_config: Config = config, root: Path = repo_root, logger_name: str = evaluate_entry_settings.logger_name) -> None:
        """Stores the target configuration, repository root and logger name."""
        self.config      = target_config
        self.repo_root   = root
        self.logger_name = logger_name

    def run(self) -> None:
        """Applies command-line overrides and executes the evaluation pipeline."""
        ConfigCli(self.config).apply()
        logger = Logger(name=self.logger_name)
        EvaluationPipeline(config=self.config, repo_root=self.repo_root, logger=logger).run()


if __name__ == "__main__":
    EvaluateEntry().run()
