"""Top-level configuration package assembling every section dataclass."""

from dataclasses import dataclass, field

from configuration.service     import ServiceConfig
from configuration.io          import IOConfig
from configuration.environment import EnvironmentConfig
from configuration.evaluation  import EvaluationConfig
from configuration.model       import ModelConfig
from configuration.learning    import LearningRate, Entropy
from configuration.ppo         import PPOConfig
from configuration.training    import TrainingConfig
from configuration.reward      import RewardConfig
from configuration.inference   import InferenceConfig
from configuration.monitor     import MonitorConfig


@dataclass
class Config:
    """Root configuration aggregating every section dataclass for a run.

    Attributes:
        service    : Routing service endpoints and solve cache settings.
        io         : Run output directories, checkpoint filename and resume settings.
        env        : Scenario distribution parameters.
        lr         : Per-module learning rates and schedule settings.
        entropy    : Policy entropy bonus annealing settings.
        model      : Policy and critic network widths and depth.
        training   : PPO training loop sizing and worker counts.
        reward     : Per-step reward scaling and unassigned penalty.
        ppo        : Clipped PPO objective and GAE hyperparameters.
        evaluation : Held-out evaluation sizing and worker settings.
        inference  : Single-episode recorded inference settings.
        monitor    : System resource monitoring and alert thresholds.
    """

    service    : ServiceConfig     = field(default_factory=ServiceConfig)
    io         : IOConfig          = field(default_factory=IOConfig)
    env        : EnvironmentConfig = field(default_factory=EnvironmentConfig)
    lr         : LearningRate      = field(default_factory=LearningRate)
    entropy    : Entropy           = field(default_factory=Entropy)
    model      : ModelConfig       = field(default_factory=ModelConfig)
    training   : TrainingConfig    = field(default_factory=TrainingConfig)
    reward     : RewardConfig      = field(default_factory=RewardConfig)
    ppo        : PPOConfig         = field(default_factory=PPOConfig)
    evaluation : EvaluationConfig  = field(default_factory=EvaluationConfig)
    inference  : InferenceConfig   = field(default_factory=InferenceConfig)
    monitor    : MonitorConfig     = field(default_factory=MonitorConfig)


config = Config()


__all__ = [
    "ServiceConfig",
    "IOConfig",
    "EnvironmentConfig",
    "EvaluationConfig",
    "ModelConfig",
    "LearningRate",
    "Entropy",
    "PPOConfig",
    "TrainingConfig",
    "RewardConfig",
    "InferenceConfig",
    "MonitorConfig",
    "Config",
    "config",
]
