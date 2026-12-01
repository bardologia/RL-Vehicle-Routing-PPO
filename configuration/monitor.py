"""System resource monitor polling and warning threshold configuration."""

from dataclasses import dataclass


@dataclass
class MonitorConfig:
    """Settings controlling background host and GPU resource monitoring.

    Attributes:
        enabled            : Whether background resource monitoring is started during training.
        poll_interval_sec  : Seconds between consecutive resource samples.
        log_to_tensorboard : Whether sampled system metrics are written to TensorBoard.
        warn_ram_pct       : Host RAM usage percentage that triggers a warning.
        warn_vram_pct      : GPU VRAM usage percentage that triggers a warning.
        warn_swap_pct      : Swap usage percentage that triggers a warning.
        warn_shm_pct       : Shared memory usage percentage that triggers a warning.
        warn_cooldown_sec  : Minimum seconds between repeated warnings for the same resource.
    """

    enabled            : bool  = True
    poll_interval_sec  : float = 10.0
    log_to_tensorboard : bool  = True
    warn_ram_pct       : float = 90.0
    warn_vram_pct      : float = 90.0
    warn_swap_pct      : float = 50.0
    warn_shm_pct       : float = 80.0
    warn_cooldown_sec  : float = 30.0
