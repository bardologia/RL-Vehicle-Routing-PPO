"""Episode traces of the assignment-v1 task: every step of one agent on one scenario with the per-vehicle probes, the routes with their geometry and the joint reference plan, and the trace file format."""

import json
from dataclasses import asdict
from typing      import Dict, List

import torch

from core.shared import AssignmentEnvironment, EpisodeDriver, EpisodeStep, RoutingState, Scenario
from .agents     import Agent, GreedyInsertionAgent


class EpisodeRecorder:
    """Plays one agent on one scenario and returns the JSON trace the console's Episode and Lab views draw.

    Before every commit all vehicles are probed; the commit is then answered from the VROOM cache, so the probe of the chosen vehicle equals its committed cost growth. Every solve asks VROOM for geometry, so each route of the trace carries its polyline. The trace ends with the joint reference plan of the same scenario.

    Attributes:
        config      : Config whose env, reward and service sections drive the environment.
        environment : Environment with geometry on, owned by the recorder.
    """

    SCHEMA = "assignment-trace-v1"
    TIE    = 1e-9

    def __init__(self, config, logger=None):
        """Build the recorder's environment with geometry on."""
        self.config      = config
        self.environment = AssignmentEnvironment(config, logger=logger, geometry=True)

    def _step(self, agent: Agent, step: EpisodeStep, generator: torch.Generator) -> Dict:
        """Let the agent pick, probe every vehicle, commit the pick and return the step's frame."""
        environment = self.environment
        choice      = agent.choose(environment, step.graph, generator)
        probes      = environment.probes()

        reward, info = step.commit(choice.vehicle)
        options      = [environment.reward.step(0 if increase is None else increase, increase is not None) for increase in probes]
        route        = environment.plan.route_of_vehicle(choice.vehicle) if info["fitted"] else None

        return {
            "index"         : step.index,
            "job_id"        : info["job_id"],
            "vehicle"       : choice.vehicle,
            "fitted"        : info["fitted"],
            "probabilities" : choice.probabilities,
            "value"         : choice.value,
            "probes"        : probes,
            "best"          : GreedyInsertionAgent.pick(probes),
            "cost_increase" : info["cost_increase"],
            "reward"        : reward,
            "regret"        : max(options) - reward,
            "route_hours"   : environment.plan.cost / 3600.0,
            "unassigned"    : len(environment.plan.unassigned_ids),
            "route"         : None if route is None else route.to_dict(),
        }

    def _play(self, agent: Agent, seed: int):
        """Play the loaded scenario and return the step frames, the final plan, the episode return and the joint plan."""
        if not agent.SEQUENTIAL:
            outcome = agent.play(self.environment, seed)
            return [], outcome.plan, outcome.episode_return, outcome.plan

        generator = agent.generator(seed)
        steps     = [self._step(agent, step, generator) for step in EpisodeDriver(self.environment).steps()]
        plan      = self.environment.plan.copy()
        return steps, plan, float(sum(frame["reward"] for frame in steps)), self.environment.solve_joint()

    def _summary(self, steps: List[Dict], plan: RoutingState, episode_return: float, joint: RoutingState) -> Dict:
        """Return the trace summary: the agent's and the joint plan's outcomes, the gap between them, and the agreement with and regret against the one-step greedy pick."""
        hours       = plan.cost / 3600.0
        joint_hours = joint.cost / 3600.0
        regrets     = [frame["regret"] for frame in steps]

        return {
            "return"            : episode_return,
            "route_hours"       : hours,
            "unassigned"        : len(plan.unassigned_ids),
            "joint_return"      : self.environment.reward.plan_return(joint),
            "joint_route_hours" : joint_hours,
            "joint_unassigned"  : len(joint.unassigned_ids),
            "gap_pct"           : 100.0 * (hours - joint_hours) / joint_hours if joint.cost > 0 else None,
            "agreement"         : sum(1 for regret in regrets if regret <= self.TIE) / len(regrets) if regrets else None,
            "regret"            : float(sum(regrets)) if regrets else None,
        }

    def record(self, agent: Agent, scenario: Scenario, seed: int) -> Dict:
        """Play the agent on the scenario and return its trace.

        Args:
            agent    : Agent to record; the joint agent yields a trace without steps whose plan is the joint plan.
            scenario : Scenario to play, sampled or built in the Lab.
            seed     : Episode seed of the agent's random picks.

        Returns:
            The trace dict described in the module's handoff: "schema", "agent", "seed", "reward", "scenario", "steps", "plan", "joint" and "summary".

        Raises:
            RuntimeError : When VROOM refuses the joint solve of the scenario.
        """
        self.environment.load(scenario)
        steps, plan, episode_return, joint = self._play(agent, seed)

        return {
            "schema"   : self.SCHEMA,
            "agent"    : agent.NAME,
            "seed"     : int(seed),
            "reward"   : asdict(self.config.reward),
            "scenario" : scenario.to_dict(),
            "steps"    : steps,
            "plan"     : plan.to_payload(),
            "joint"    : joint.to_payload(),
            "summary"  : self._summary(steps, plan, episode_return, joint),
        }


class TraceFile:
    """Writes and reads trace JSON files; reading refuses any schema other than the recorder's."""

    def write(self, path: str, trace: Dict) -> str:
        """Write the trace as JSON and return the path."""
        with open(path, "w") as handle:
            json.dump(trace, handle)
        return path

    def read(self, path: str) -> Dict:
        """Read a trace file.

        Raises:
            ValueError : When the file holds another schema.
        """
        with open(path) as handle:
            trace = json.load(handle)

        if trace.get("schema") != EpisodeRecorder.SCHEMA:
            raise ValueError(f"{path} is not an {EpisodeRecorder.SCHEMA} trace (schema {trace.get('schema')!r}); record it again")
        return trace
