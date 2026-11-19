"""Held-out evaluation of an assignment-v1 run: every agent plays the same seeded scenarios, and the report holds the agent table, the paired intervals against greedy insertion, the model's decision statistics, the per-scenario rows and the findings."""

import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses        import asdict
from typing             import Dict, List, Tuple

import numpy as np

from core.shared  import AssignmentEnvironment, Scenario
from tools.logger import Logger
from .agents      import AgentRoster, EpisodeOutcome
from .diagnostics import PairedComparison, ReportFindings
from .inference   import ModelInference, RunLocator


class EvaluationReport:
    """Builds the evaluation report from every agent's outcome on every scenario.

    The gap of an agent on a scenario is 100 * (its route hours - the joint plan's route hours) / the joint plan's route hours; an agent that leaves jobs unassigned drives less, so its gap can be negative. The paired comparison is the agent's return minus greedy insertion's return on the same scenarios.

    Attributes:
        names : Agent names in report order.
        gamma : Discount of the returns to go the critic is scored against.
    """

    SCHEMA    = "assignment-evaluation-v1"
    BASELINE  = "greedy_insertion"
    REFERENCE = "vroom_joint"

    def __init__(self, names: Tuple[str, ...], gamma: float):
        """Keep the agent order and the discount."""
        self.names = tuple(names)
        self.gamma = float(gamma)

    def row(self, index: int, seed: int, scenario: Scenario, outcomes: Dict[str, EpisodeOutcome]) -> Dict:
        """Return the report row of one scenario.

        Raises:
            ValueError : When the joint plan serves no job, so the gap is undefined.
        """
        joint = outcomes[self.REFERENCE].route_hours
        if joint <= 0:
            raise ValueError(f"The joint plan of scenario seed {seed} serves no job; the gap to it is undefined")

        return {
            "index"       : int(index),
            "seed"        : int(seed),
            "jobs"        : len(scenario.jobs),
            "vehicles"    : len(scenario.vehicles),
            "return"      : {name: outcomes[name].episode_return for name in self.names},
            "route_hours" : {name: outcomes[name].route_hours for name in self.names},
            "unassigned"  : {name: outcomes[name].unassigned for name in self.names},
            "gap_pct"     : {name: 100.0 * (outcomes[name].route_hours - joint) / joint for name in self.names},
        }

    def _agent(self, rows: List[Dict], name: str) -> Dict:
        """Return one agent's line of the agent table."""
        returns = np.array([row["return"][name] for row in rows])
        paired  = None if name == self.BASELINE else PairedComparison().compare(list(returns), [row["return"][self.BASELINE] for row in rows])

        return {
            "episodes"         : len(rows),
            "mean_return"      : float(returns.mean()),
            "sem_return"       : float(returns.std(ddof=1) / math.sqrt(len(rows))),
            "mean_route_hours" : float(np.mean([row["route_hours"][name] for row in rows])),
            "mean_unassigned"  : float(np.mean([row["unassigned"][name] for row in rows])),
            "mean_gap_pct"     : float(np.mean([row["gap_pct"][name] for row in rows])),
            "paired"           : paired,
        }

    def _model(self, outcomes: List[EpisodeOutcome]) -> Dict:
        """Return the model's decision statistics: its confidence, its critic against the returns to go and the share of its picks per vehicle index."""
        togo     = np.concatenate([self._returns_to_go(outcome.rewards) for outcome in outcomes])
        choices  = [choice for outcome in outcomes for choice in outcome.choices]
        values   = np.array([choice.value for choice in choices])
        chosen   = [choice.probabilities[choice.vehicle] for choice in choices]
        fleet    = max(len(choice.probabilities) for choice in choices)
        counts   = np.bincount([choice.vehicle for choice in choices], minlength=fleet)
        variance = float(togo.var())

        return {
            "decisions"               : len(choices),
            "mean_chosen_probability" : float(np.mean(chosen)),
            "explained_variance"      : None if variance == 0.0 else float(1.0 - np.var(togo - values) / variance),
            "value_bias"              : float(np.mean(values - togo)),
            "vehicle_share"           : (counts / counts.sum()).tolist(),
        }

    def _returns_to_go(self, rewards: List[float]) -> np.ndarray:
        """Return the discounted sum of the rewards from every step to the episode's end."""
        togo    = np.zeros(len(rewards))
        running = 0.0

        for step in reversed(range(len(rewards))):
            running    = rewards[step] + self.gamma * running
            togo[step] = running

        return togo

    def build(self, meta: Dict, rows: List[Dict], model_outcomes: List[EpisodeOutcome]) -> Dict:
        """Return the report: schema, meta, the agent table, the model's decision statistics, the per-scenario rows and the findings."""
        report = {
            "schema"    : self.SCHEMA,
            "meta"      : meta,
            "agents"    : {name: self._agent(rows, name) for name in self.names},
            "model"     : self._model(model_outcomes),
            "scenarios" : rows,
        }
        report["findings"] = ReportFindings().evaluate(report)
        return report


class EvaluationPipeline:
    """Entry pipeline of main/evaluate.py: every agent plays the held-out scenarios and the report is written to evaluation_seed<seed>.json in the run directory.

    Scenario i is sampled with seed `evaluation.seed + i`, and every agent plays it with that seed for its random picks. `evaluation.workers` threads evaluate scenarios concurrently, each on its own environment and VROOM client; the model agent is shared and serialises its forward passes.

    Attributes:
        config    : Config of the evaluation, after the command-line overrides.
        repo_root : Repository root that a relative `io.runs_dir` resolves against.
        logger    : Logger receiving the progress, the agent table and the findings.
        run_dir   : Resolved run directory.
        inference : ModelInference of the run.
        band      : Training seed range the evaluation band must avoid.
        agents    : Agents by name, in report order.
        builder   : EvaluationReport assembling the report.
        local     : Thread-local storage holding each worker's environment.
        rows      : Report row of every scenario, in scenario order.
        outcomes  : Model outcome of every scenario, in scenario order.
        seconds   : Wall time of the evaluation loop, in seconds.
        report    : Report dict.
        path      : Path of the written report.
    """

    def __init__(self, config, repo_root, logger=None):
        """Keep the config and the repository root."""
        self.config    = config
        self.repo_root = repo_root
        self.logger    = logger or Logger(name="evaluation")

        self.run_dir   = None
        self.inference = None
        self.band      = None
        self.agents    = None
        self.builder   = None
        self.local     = threading.local()
        self.rows      = None
        self.outcomes  = None
        self.seconds   = None
        self.report    = None
        self.path      = None

    def _resolve_run(self) -> None:
        """Resolve the run directory."""
        self.run_dir = RunLocator(self.config.io, self.repo_root).resolve()

    def _load_model(self) -> None:
        """Restore the run's policy."""
        self.inference = ModelInference(self.run_dir, self.config.io.checkpoint_filename)

    def _validate_held_out_seeds(self) -> None:
        """Refuse an evaluation band that overlaps the training seeds or is too small for a paired interval.

        The training band starts at `env.scenario_seed` and covers the larger of the configured budget and the episodes the checkpoint has played.

        Raises:
            ValueError : When the evaluation holds fewer than two scenarios or overlaps the training seeds.
        """
        training   = self.config.training
        evaluation = self.config.evaluation

        if evaluation.episodes < 2:
            raise ValueError(f"evaluation.episodes is {evaluation.episodes}; a paired interval needs at least two scenarios")

        trained   = max(training.num_updates * training.episodes_per_update, int(self.inference.training_state["episode_index"]))
        self.band = range(self.config.env.scenario_seed, self.config.env.scenario_seed + trained)
        held_out  = range(evaluation.seed, evaluation.seed + evaluation.episodes)
        overlap   = range(max(self.band.start, held_out.start), min(self.band.stop, held_out.stop))

        if len(overlap) > 0:
            raise ValueError(f"evaluation seeds [{held_out.start}, {held_out.stop}) overlap the training seeds [{self.band.start}, {self.band.stop}) on {len(overlap)} episodes; the evaluation set is not held out")

    def _build_agents(self) -> None:
        """Build every agent and the report builder."""
        self.agents  = AgentRoster(self.inference.policy, self.config.evaluation.greedy).build_all(AgentRoster.NAMES)
        self.builder = EvaluationReport(AgentRoster.NAMES, self.config.ppo.gamma)

    def _environment(self) -> AssignmentEnvironment:
        """Return the calling worker's environment, built on its first scenario."""
        if not hasattr(self.local, "environment"):
            self.local.environment = AssignmentEnvironment(self.config, logger=self.logger)
        return self.local.environment

    def _evaluate_scenario(self, index: int) -> Tuple[Dict, EpisodeOutcome]:
        """Play every agent on scenario `index` and return its report row and the model's outcome."""
        environment = self._environment()
        seed        = self.config.evaluation.seed + index
        scenario    = environment.sampler.sample(seed)
        outcomes    = {}

        for name, agent in self.agents.items():
            environment.load(scenario)
            outcomes[name] = agent.play(environment, seed)

        return self.builder.row(index, seed, scenario, outcomes), outcomes["model"]

    def _evaluate(self) -> None:
        """Evaluate every scenario on the worker threads, logging progress every tenth of the scenarios."""
        count   = self.config.evaluation.episodes
        every   = max(count // 10, 1)
        results = {}
        started = time.perf_counter()

        with ThreadPoolExecutor(max_workers=max(int(self.config.evaluation.workers), 1), thread_name_prefix="evaluation") as pool:
            futures = {pool.submit(self._evaluate_scenario, index): index for index in range(count)}

            for done, future in enumerate(as_completed(futures), start=1):
                results[futures[future]] = future.result()
                if done % every == 0 or done == count:
                    self.logger.info(f"Evaluated {done}/{count} scenarios in {time.perf_counter() - started:.0f} s")

        self.seconds  = time.perf_counter() - started
        self.rows     = [results[index][0] for index in range(count)]
        self.outcomes = [results[index][1] for index in range(count)]

    def _meta(self) -> Dict:
        """Return the report's meta block: the run, the checkpoint counters, the seed bands and the scenario distribution."""
        evaluation = self.config.evaluation
        state      = self.inference.training_state

        return {
            "task"                : AssignmentEnvironment.TASK,
            "run_name"            : self.config.io.run_name,
            "checkpoint_filename" : self.config.io.checkpoint_filename,
            "update_index"        : int(state["update_index"]),
            "episode_index"       : int(state["episode_index"]),
            "seed"                : evaluation.seed,
            "episodes"            : evaluation.episodes,
            "greedy"              : evaluation.greedy,
            "workers"             : evaluation.workers,
            "training_seeds"      : [self.band.start, self.band.stop],
            "agents"              : list(AgentRoster.NAMES),
            "baseline"            : EvaluationReport.BASELINE,
            "reference"           : EvaluationReport.REFERENCE,
            "env"                 : asdict(self.config.env),
            "reward"              : asdict(self.config.reward),
            "seconds"             : self.seconds,
        }

    def _write_report(self) -> None:
        """Build the report and write it into the run directory."""
        self.report = self.builder.build(self._meta(), self.rows, self.outcomes)
        self.path   = os.path.join(self.run_dir, f"evaluation_seed{self.config.evaluation.seed}.json")

        with open(self.path, "w") as handle:
            json.dump(self.report, handle, indent=1)

    def _agent_line(self, line: Dict) -> str:
        """Return one agent's table entry as text."""
        paired = "baseline" if line["paired"] is None else f"{line['paired']['mean']:+.3f} [{line['paired']['low']:+.3f}, {line['paired']['high']:+.3f}]"
        return f"return {line['mean_return']:.3f} +- {line['sem_return']:.3f}, route hours {line['mean_route_hours']:.3f}, unassigned {line['mean_unassigned']:.3f}, gap {line['mean_gap_pct']:+.2f} %, paired {paired}"

    def _log(self) -> None:
        """Log the agent table, the model's decision statistics and the findings."""
        model = self.report["model"]
        share = ", ".join(f"{value:.0%}" for value in model["vehicle_share"])
        error = "undefined" if model["explained_variance"] is None else f"{model['explained_variance']:.3f}"

        self.logger.section(f"[Evaluation] {self.config.io.run_name}: {self.config.evaluation.episodes} scenarios from seed {self.config.evaluation.seed}")
        self.logger.kv_table({name: self._agent_line(line) for name, line in self.report["agents"].items()}, title=f"Agents (paired return minus {EvaluationReport.BASELINE}, 95% interval)")
        self.logger.kv_table({"decisions": model["decisions"], "mean chosen probability": f"{model['mean_chosen_probability']:.3f}", "explained variance": error, "value bias": f"{model['value_bias']:+.3f}", "vehicle share": share}, title="Model decisions")

        for finding in self.report["findings"]:
            self.logger.info(f"{finding['status']:<7} {finding['title']}: {finding['text']}")
        self.logger.info(f"Evaluation report saved to {self.path} after {self.seconds:.0f} s")

    def run(self) -> Dict:
        """Restore the policy, check the seed bands, evaluate every agent, write the report and log it; return the report."""
        self._resolve_run()
        self._load_model()
        self._validate_held_out_seeds()
        self._build_agents()
        self._evaluate()
        self._write_report()
        self._log()
        return self.report
