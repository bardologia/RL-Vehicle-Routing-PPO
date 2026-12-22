"""PPO training loop of the assignment-v1 task: lockstep episode collection with the current policy, the update, telemetry and checkpoints."""

import os
import time
from collections        import deque
from collections.abc    import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses        import dataclass, field

import numpy as np
import torch
from torch_geometric.data import HeteroData

from configuration          import Config
from core.shared            import AssignmentEnvironment, EpisodeDriver, RoutingState, TaskSpec
from model.policy_model     import Decision, Policy, PolicyCheckpoint
from tools.inspection       import ModelSummary
from tools.logger           import Logger, NullLogger
from tools.resource_monitor import ResourceMonitor
from tools.telemetry        import PPOTelemetry
from tools.tracker          import NullTracker, Tracker
from .ppo                   import PPO, RolloutMemory


@dataclass(frozen=True)
class TrainingSpec:
    """Fixed naming and unit-conversion constants of rollout collection and training.

    Attributes:
        seconds_per_hour   : Conversion factor from route seconds to hours.
        thread_name_prefix : Worker thread name prefix for the rollout commit pool.
        summary_filename   : Filename of the markdown model summary written into the run directory.
        summary_title      : Heading written at the top of the markdown model summary.
    """

    seconds_per_hour   : float = 3600.0
    thread_name_prefix : str   = "rollout"
    summary_filename   : str   = "model_summary.md"
    summary_title      : str   = "Policy Summary"


@dataclass
class EpisodeRollout:
    """One episode played by the policy: its decisions and its outcome.

    Attributes:
        index          : Global episode index; the scenario and the action sampling are both seeded by `env.scenario_seed + index`.
        seed           : Seed of the scenario and of the action sampling.
        graphs         : Observation graph of every decision.
        actions        : Chosen vehicle index of every decision.
        log_probs      : Log-probability of every chosen vehicle, in nats.
        values         : Critic estimate at every decision, in reward units.
        rewards        : Step reward of every decision.
        episode_return : Summed step rewards.
        route_hours    : Total travel duration of the final plan, in hours.
        unassigned     : Number of jobs that fit no route.
    """

    index          : int
    seed           : int
    graphs         : list[HeteroData] = field(default_factory=list)
    actions        : list[int]        = field(default_factory=list)
    log_probs      : list[float]      = field(default_factory=list)
    values         : list[float]      = field(default_factory=list)
    rewards        : list[float]      = field(default_factory=list)
    episode_return : float            = 0.0
    route_hours    : float            = 0.0
    unassigned     : int              = 0

    def add(self, graph: HeteroData, decision: Decision, reward: float) -> None:
        """Append one committed decision."""
        self.graphs.append(graph)
        self.actions.append(decision.vehicle)
        self.log_probs.append(decision.log_prob)
        self.values.append(decision.value)
        self.rewards.append(float(reward))

    def finish(self, plan: RoutingState) -> None:
        """Record the outcome of the final plan."""
        self.episode_return = float(sum(self.rewards))
        self.route_hours    = plan.cost / TrainingSpec().seconds_per_hour
        self.unassigned     = len(plan.unassigned_ids)


class RunningEpisode:
    """An episode in progress on one environment: the step waiting for a vehicle, the generator of its samples and its record so far.

    Attributes:
        environment : Environment the episode runs on.
        generator   : CPU generator of the vehicle samples, seeded with the episode seed.
        rollout     : Record of the decisions committed so far.
        steps       : EpisodeDriver iterator of the episode.
        step        : Step waiting for a vehicle, None once the episode is over.
    """

    def __init__(self, environment: AssignmentEnvironment, index: int, seed: int) -> None:
        """Sample the scenario of `seed` on the environment and observe its first job."""
        self.environment = environment
        self.generator   = torch.Generator().manual_seed(seed)
        self.rollout     = EpisodeRollout(index=index, seed=seed)
        self.steps       = EpisodeDriver(environment).episode(seed)
        self.step        = next(self.steps)

    def advance(self, decision: Decision) -> bool:
        """Commit the decision on the waiting step, observe the next job and return whether the episode goes on."""
        reward, _ = self.step.commit(decision.vehicle)
        self.rollout.add(self.step.graph, decision, reward)
        self.step = next(self.steps, None)

        if self.step is None:
            self.rollout.finish(self.environment.plan)
        return self.step is not None


class RolloutCollector:
    """Plays episodes of the current policy in lockstep on `training.workers` environments.

    Every lockstep picks a vehicle for all running episodes in one batched forward pass, then commits the picks concurrently on a thread pool, so the VROOM round trips overlap while the forward pass runs once. A finished episode frees its environment for the next pending one. Every episode is reproducible on its own: its scenario comes from its seed and its picks are sampled from a CPU generator seeded with the same value.

    Attributes:
        policy        : Policy picking the vehicles; only read while collecting.
        scenario_seed : Seed of global episode 0.
        environments  : One environment per lockstep slot.
        pool          : Thread pool committing the picks of a lockstep.
    """

    def __init__(self, config: Config, policy: Policy, logger: Logger | NullLogger | None = None, spec: TrainingSpec = TrainingSpec()) -> None:
        """Build one environment per lockstep slot on `config.service`."""
        self.policy        = policy
        self.scenario_seed = config.env.scenario_seed
        self.environments  = [AssignmentEnvironment(config, logger=logger) for _ in range(max(int(config.training.workers), 1))]
        self.pool          = ThreadPoolExecutor(max_workers=len(self.environments), thread_name_prefix=spec.thread_name_prefix)

    def _start(self, idle: list[AssignmentEnvironment], pending: deque[int], running: list[RunningEpisode]) -> None:
        """Start pending episodes on the idle environments."""
        while idle and pending:
            index = pending.popleft()
            running.append(RunningEpisode(idle.pop(), index, self.scenario_seed + index))

    def _advance(self, running: Sequence[RunningEpisode]) -> list[bool]:
        """Pick a vehicle for every running episode in one forward pass, commit the picks concurrently and return which episodes go on."""
        decisions = self.policy.act_batch([episode.step.graph for episode in running], generators=[episode.generator for episode in running])
        return list(self.pool.map(RunningEpisode.advance, running, decisions))

    def collect(self, episode_indices: Sequence[int]) -> list[EpisodeRollout]:
        """Play the episodes and return their records in the order of `episode_indices`."""
        pending  : deque[int]                  = deque(episode_indices)
        idle     : list[AssignmentEnvironment] = list(reversed(self.environments))
        running  : list[RunningEpisode]        = []
        finished : dict[int, EpisodeRollout]   = {}

        while pending or running:
            self._start(idle, pending, running)
            alive = self._advance(running)

            for episode, going in zip(running, alive):
                if not going:
                    finished[episode.rollout.index] = episode.rollout
                    idle.append(episode.environment)

            running = [episode for episode, going in zip(running, alive) if going]

        return [finished[index] for index in episode_indices]

    def close(self) -> None:
        """Stop the commit threads."""
        self.pool.shutdown()


class Trainer:
    """Runs PPO updates on episodes of the assignment-v1 task and checkpoints the policy after every update.

    Attributes:
        config           : Config driving the run.
        logger           : Logger writing the training log.
        tracker          : Tracker writing TensorBoard scalars.
        spec             : TrainingSpec holding summary filename and title constants.
        policy           : Policy being trained.
        ppo              : PPO optimising the policy.
        memory           : RolloutMemory of the running update.
        collector        : RolloutCollector playing the episodes.
        telemetry        : PPOTelemetry writing the scalars.
        checkpoint       : PolicyCheckpoint writing and reading the run's checkpoint.
        resource_monitor : ResourceMonitor sampling host and GPU usage during the run.
        episode_index    : Global index of the next episode to play.
        update_index     : Index of the next update to run.
    """

    def __init__(self, config: Config, logger: Logger | NullLogger, tracker: Tracker | NullTracker, spec: TrainingSpec = TrainingSpec()) -> None:
        """Seed the global generators with `env.scenario_seed`, build the policy, PPO and the collector, and restore the run named by `io.resume_from_run`."""
        self.config  = config
        self.logger  = logger
        self.tracker = tracker
        self.spec    = spec

        torch.manual_seed(config.env.scenario_seed)
        np.random.seed(config.env.scenario_seed)

        self.policy           = Policy(config.model).to(config.training.device).eval()
        self.ppo              = PPO(self.policy, config)
        self.memory           = RolloutMemory()
        self.collector        = RolloutCollector(config, self.policy, logger, spec=spec)
        self.telemetry        = PPOTelemetry(tracker)
        self.checkpoint       = PolicyCheckpoint()
        self.resource_monitor = ResourceMonitor(config.monitor, logger=logger, tracker=tracker, step_getter=lambda: self.update_index)

        self.episode_index = 0
        self.update_index  = 0

        if config.io.resume_from_run:
            self._resume()

    def _resume(self) -> None:
        """Load the weights, the optimizer state and the counters of the run directory's checkpoint.

        Raises:
            ValueError : When `env.scenario_seed` differs from the seed the run started with, which would break its contiguous band of training seeds.
        """
        checkpoint = self.checkpoint.load(self.policy, self.config.io.checkpoint_filename, self.config.io.logdir, map_location=self.policy.device)
        state      = checkpoint["training_state"]

        if int(state["scenario_seed"]) != self.config.env.scenario_seed:
            raise ValueError(f"env.scenario_seed is {self.config.env.scenario_seed} but the run started at {state['scenario_seed']}; resume it with --env.scenario_seed {state['scenario_seed']}")

        self.ppo.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.episode_index = int(state["episode_index"])
        self.update_index  = int(state["update_index"])

        self.logger.section("[Resume]")
        self.logger.subsection(f"Resumed {self.config.io.logdir} at update {self.update_index}, episode {self.episode_index}")

    def _write_summary(self) -> None:
        """Log the run settings and write the parameter table to model_summary.md in the run directory."""
        training = self.config.training
        summary  = ModelSummary(self.policy)
        summary.run()
        summary.save_markdown(os.path.join(self.config.io.logdir, self.spec.summary_filename), title=self.spec.summary_title)

        self.logger.section("[Training]")
        self.logger.kv_table({
            "Task"                : TaskSpec().task,
            "Run directory"       : self.config.io.logdir,
            "Device"              : str(self.policy.device),
            "Rollout workers"     : training.workers,
            "Updates"             : f"{self.update_index} done of {training.num_updates}",
            "Episodes per update" : training.episodes_per_update,
            "Minibatch size"      : training.minibatch_size,
            "Epochs"              : training.num_epochs,
            "Parameters"          : f"{summary.total_params:,}",
        })

    def _collect(self) -> list[EpisodeRollout]:
        """Play the next `training.episodes_per_update` episodes with the current policy and advance the episode index."""
        indices             = list(range(self.episode_index, self.episode_index + self.config.training.episodes_per_update))
        episodes            = self.collector.collect(indices)
        self.episode_index += len(indices)
        return episodes

    def _remember(self, episodes: Sequence[EpisodeRollout]) -> None:
        """Refill the memory with every decision of the episodes, closing each episode with a done flag."""
        self.memory.clear()

        for episode in episodes:
            last = len(episode.actions) - 1
            for step, graph in enumerate(episode.graphs):
                self.memory.add(graph, episode.actions[step], episode.log_probs[step], episode.values[step], episode.rewards[step], step == last)

    def _summarise(self, episodes: Sequence[EpisodeRollout], seconds: float) -> dict[str, float]:
        """Return the update's rollout summary: mean return, route hours and unassigned jobs per episode, decision count and collection time."""
        return {
            "return"      : float(np.mean([episode.episode_return for episode in episodes])),
            "route_hours" : float(np.mean([episode.route_hours for episode in episodes])),
            "unassigned"  : float(np.mean([episode.unassigned for episode in episodes])),
            "decisions"   : len(self.memory),
            "seconds"     : seconds,
        }

    def _report(self, episodes: Sequence[EpisodeRollout], rollout: Mapping[str, float], stats: Mapping[str, float]) -> None:
        """Write the update's telemetry and its line in the training log."""
        self.telemetry.episodes(episodes)
        self.telemetry.update(self.update_index, rollout, stats)

        self.logger.subsection(f"Update {self.update_index + 1}/{self.config.training.num_updates}: return {rollout['return']:.3f}, route hours {rollout['route_hours']:.3f}, unassigned {rollout['unassigned']:.2f}, entropy {stats['entropy']:.3f}, KL {stats['kl']:.4f}, value loss {stats['value_loss']:.4f}, explained variance {stats['explained_variance']:.3f}, epochs {stats['epochs']}, rollout {rollout['seconds']:.1f} s, update {stats['seconds']:.1f} s")

    def state(self) -> dict[str, int]:
        """Return the seed of episode 0 and the counters a resumed run continues from; the training seeds are [scenario_seed, scenario_seed + episode_index), and the checkpoint adds the task marker and the model widths."""
        return {"scenario_seed": self.config.env.scenario_seed, "episode_index": self.episode_index, "update_index": self.update_index}

    def _save(self) -> None:
        """Write the policy, the optimizer and the training state to the run directory."""
        self.checkpoint.save(self.policy, self.config.model, self.config.io.checkpoint_filename, self.config.io.logdir, training_state=self.state(), optimizer=self.ppo.optimizer)

    def _run_update(self) -> None:
        """Collect the update's episodes, optimise the policy on them, report and checkpoint."""
        started  = time.perf_counter()
        episodes = self._collect()
        seconds  = time.perf_counter() - started

        self._remember(episodes)
        rollout = self._summarise(episodes, seconds)

        started          = time.perf_counter()
        stats            = self.ppo.update(self.memory, self.update_index)
        stats["seconds"] = time.perf_counter() - started

        self._report(episodes, rollout, stats)
        self.update_index += 1
        self._save()

    def train(self) -> Policy:
        """Run the remaining updates of the run and return the trained policy."""
        self._write_summary()
        self.resource_monitor.start()

        try:
            while self.update_index < self.config.training.num_updates:
                self._run_update()
        finally:
            self.resource_monitor.stop()
            self.collector.close()
            self.memory.clear()

        self.logger.section("[Training Complete]")
        self.logger.subsection(f"{self.update_index} updates, {self.episode_index} episodes; checkpoint at {os.path.join(self.config.io.logdir, self.config.io.checkpoint_filename)}")
        return self.policy
