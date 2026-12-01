"""Command-line entry point for single-episode policy inference."""

from dataclasses import dataclass
from pathlib     import Path

from _bootstrap import repo_root

from configuration     import Config, config
from configuration.cli import ConfigCli
from core.inference    import InferencePipeline
from tools.logger      import Logger


@dataclass(frozen=True)
class InferEntrySettings:
    """Default logger settings for the inference entry point.

    Attributes:
        logger_name : Name assigned to the inference console logger.
    """

    logger_name : str = "inference"


infer_entry_settings = InferEntrySettings()


class InferEntry:
    """Applies CLI overrides and runs the single-episode inference pipeline.

    Attributes:
        config      : Root configuration passed to the inference pipeline.
        repo_root   : Repository root directory used for resolving relative run paths.
        logger_name : Logger identifier used for inference output.
    """

    def __init__(self, target_config: Config = config, root: Path = repo_root, logger_name: str = infer_entry_settings.logger_name) -> None:
        """Stores the target configuration, repository root and logger name."""
        self.config      = target_config
        self.repo_root   = root
        self.logger_name = logger_name

    def run(self) -> None:
        """Applies command-line overrides and executes the inference pipeline."""
        ConfigCli(self.config).apply()
        logger = Logger(name=self.logger_name)
        InferencePipeline(config=self.config, repo_root=self.repo_root, logger=logger).run()


if __name__ == "__main__":
    InferEntry().run()
