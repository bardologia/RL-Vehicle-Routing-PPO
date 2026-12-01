"""Command-line entry point for PPO policy training."""

from pathlib import Path

from _bootstrap import repo_root

from configuration     import Config, config
from configuration.cli import ConfigCli
from core.training     import TrainingPipeline


class TrainEntry:
    """Applies CLI overrides and runs the training pipeline.

    Attributes:
        config    : Root configuration passed to the training pipeline.
        repo_root : Repository root directory used for resolving relative run paths.
    """

    def __init__(self, target_config: Config = config, root: Path = repo_root) -> None:
        """Stores the target configuration and repository root."""
        self.config    = target_config
        self.repo_root = root

    def run(self) -> None:
        """Applies command-line overrides and executes the training pipeline."""
        ConfigCli(self.config).apply()
        TrainingPipeline(config=self.config, repo_root=self.repo_root).run()


if __name__ == "__main__":
    TrainEntry().run()
