"""Agents of the assignment-v1 task: the trained policy and four references, each playing a loaded scenario behind one interface."""

import threading
from collections.abc import Iterable, Sequence
from dataclasses     import dataclass, field

import numpy as np
import torch
from torch_geometric.data import HeteroData

from core.shared        import AssignmentEnvironment, EpisodeDriver, RoutingState, Vehicle
from model.policy_model import Policy
from tools.auxiliary    import haversine_distance


@dataclass(frozen=True)
class AgentNames:
    """Canonical agent identifiers in report order.

    Attributes:
        model            : Identifier of the trained policy agent.
        random           : Identifier of the uniform random baseline.
        nearest          : Identifier of the nearest-reach heuristic.
        greedy_insertion : Identifier of the greedy single-step VROOM insertion baseline.
        vroom_joint      : Identifier of the full-scenario joint VROOM reference.
        all              : Tuple of all canonical agent names in report order.
    """

    model            : str             = "model"
    random           : str             = "random"
    nearest          : str             = "nearest"
    greedy_insertion : str             = "greedy_insertion"
    vroom_joint      : str             = "vroom_joint"
    all              : tuple[str, ...] = ("model", "random", "nearest", "greedy_insertion", "vroom_joint")


@dataclass(frozen=True)
class OutcomeSpec:
    """Unit conversion constants for episode outcomes.

    Attributes:
        seconds_per_hour : Conversion factor from travel seconds to hours.
    """

    seconds_per_hour : float = 3600.0


@dataclass
class Choice:
    """The vehicle an agent picks for the current job.

    Attributes:
        vehicle       : Index of the chosen vehicle in the scenario's fleet.
        probabilities : Policy probability of every vehicle in fleet order, None for a rule-based agent.
        value         : Critic estimate of the return still to come, in reward units, None for a rule-based agent.
    """

    vehicle       : int
    probabilities : list[float] | None = None
    value         : float | None       = None


@dataclass
class EpisodeOutcome:
    """One scenario played by one agent.

    Attributes:
        agent          : Name of the agent.
        seed           : Episode seed that drove the agent's random picks.
        plan           : Final routes and unassigned jobs.
        episode_return : Summed step rewards, or for the joint solve the return its plan earns.
        choices        : Choice of every step in job order; empty for the joint solve.
        rewards        : Reward of every step in job order; empty for the joint solve.
    """

    agent          : str
    seed           : int
    plan           : RoutingState
    episode_return : float
    choices        : list[Choice] = field(default_factory=list)
    rewards        : list[float]  = field(default_factory=list)

    @property
    def route_hours(self) -> float:
        """Return the total travel duration of the plan, in hours."""
        return self.plan.cost / OutcomeSpec().seconds_per_hour

    @property
    def unassigned(self) -> int:
        """Return the number of jobs no route of the plan serves."""
        return len(self.plan.unassigned_ids)


class Agent:
    """Plays the scenario an environment holds by picking one vehicle per job; subclasses implement `choose`.

    An agent keeps no episode state: `play` seeds a CPU generator with the episode seed and hands it to every `choose`, so one agent can play on several environments from several threads and every episode stays reproducible on its own.
    """

    name       : str  = ""
    sequential : bool = True

    @staticmethod
    def generator(seed: int) -> torch.Generator:
        """Return the CPU generator that drives an episode's random picks."""
        return torch.Generator().manual_seed(int(seed))

    def choose(self, environment: AssignmentEnvironment, graph: HeteroData, generator: torch.Generator) -> Choice:
        """Pick a vehicle for the environment's current job.

        Args:
            environment : Environment holding the scenario, the plan so far and the current job.
            graph       : Observation graph of the current job.
            generator   : CPU generator of the episode's random picks.

        Returns:
            The chosen vehicle, with the policy probabilities and value when the agent has them.
        """
        raise NotImplementedError

    def play(self, environment: AssignmentEnvironment, seed: int) -> EpisodeOutcome:
        """Assign every job of the loaded scenario in order and return the outcome.

        Args:
            environment : Environment with the scenario loaded and no job assigned yet.
            seed        : Episode seed of the agent's random picks.

        Returns:
            The outcome with the final plan, the summed step rewards and every choice.
        """
        generator = self.generator(seed)
        choices   = []
        rewards   = []

        for step in EpisodeDriver(environment).steps():
            choice    = self.choose(environment, step.graph, generator)
            reward, _ = step.commit(choice.vehicle)
            choices.append(choice)
            rewards.append(reward)

        return EpisodeOutcome(agent=self.name, seed=int(seed), plan=environment.plan.copy(), episode_return=float(sum(rewards)), choices=choices, rewards=rewards)


class ModelAgent(Agent):
    """The trained policy: greedy argmax over its vehicle probabilities by default, or a sample from them.

    Attributes:
        policy : Policy in eval mode.
        greedy : Whether the most probable vehicle is taken, lowest index on ties, instead of a sample.
        lock   : Serialises forward passes when several threads share the agent; concurrent passes slow each other down under the interpreter lock.
    """

    name : str = AgentNames().model

    def __init__(self, policy: Policy, greedy: bool = True) -> None:
        """Keep the policy and the pick rule."""
        self.policy = policy
        self.greedy = bool(greedy)
        self.lock   = threading.Lock()

    def choose(self, environment: AssignmentEnvironment, graph: HeteroData, generator: torch.Generator) -> Choice:
        """Return the policy's pick with every vehicle's probability and the critic value."""
        with self.lock:
            decision = self.policy.act(graph, greedy=self.greedy, generator=generator)
        return Choice(vehicle=decision.vehicle, probabilities=decision.probabilities, value=decision.value)


class RandomAgent(Agent):
    """Picks a vehicle uniformly at random from the episode's generator."""

    name : str = AgentNames().random

    def choose(self, environment: AssignmentEnvironment, graph: HeteroData, generator: torch.Generator) -> Choice:
        """Return a uniformly drawn vehicle."""
        return Choice(vehicle=int(torch.randint(environment.num_vehicles, (1,), generator=generator)))


class NearestAgent(Agent):
    """Picks the vehicle that already visits the point closest to the current job: its start or the pickup of a job it serves, by haversine distance, lowest index on ties."""

    name : str = AgentNames().nearest

    def _reach(self, environment: AssignmentEnvironment, vehicle: Vehicle) -> float:
        """Return the haversine distance in metres from the current job to the closest point the vehicle visits."""
        route  = environment.plan.route_of_vehicle(vehicle.id)
        points = [vehicle.start] + ([] if route is None else [environment.scenario.jobs[job_id].location for job_id in route.job_ids])
        target = environment.current_job.location
        return min(haversine_distance(point[0], point[1], target[0], target[1])[0] for point in points)

    def choose(self, environment: AssignmentEnvironment, graph: HeteroData, generator: torch.Generator) -> Choice:
        """Return the vehicle with the smallest reach."""
        reach = [self._reach(environment, vehicle) for vehicle in environment.scenario.vehicles]
        return Choice(vehicle=int(np.argmin(reach)))


class GreedyInsertionAgent(Agent):
    """Re-solves every vehicle with the current job added and picks the smallest route cost growth among the vehicles that fit it, lowest index on ties; when none fits it picks vehicle 0 and the job goes unassigned."""

    name : str = AgentNames().greedy_insertion

    @staticmethod
    def pick(probes: Sequence[int | None]) -> int | None:
        """Return the index of the smallest cost growth among the fitting vehicles, lowest index on ties, or None when no vehicle fits."""
        fitting = [(increase, index) for index, increase in enumerate(probes) if increase is not None]
        return min(fitting)[1] if fitting else None

    def choose(self, environment: AssignmentEnvironment, graph: HeteroData, generator: torch.Generator) -> Choice:
        """Return the greedy insertion pick; the commit of the picked vehicle is answered from the VROOM cache."""
        best = self.pick(environment.probes())
        return Choice(vehicle=0 if best is None else best)


class JointAgent(Agent):
    """The reference plan: one VROOM call with every job and every vehicle of the scenario, not a sequence of picks."""

    name       : str  = AgentNames().vroom_joint
    sequential : bool = False

    def play(self, environment: AssignmentEnvironment, seed: int) -> EpisodeOutcome:
        """Solve the loaded scenario jointly and return the plan with the return it earns; the environment's episode is left untouched.

        Raises:
            RuntimeError : When VROOM refuses the joint request.
        """
        plan = environment.solve_joint()
        return EpisodeOutcome(agent=self.name, seed=int(seed), plan=plan, episode_return=environment.reward.plan_return(plan))


class AgentRoster:
    """Builds agents by name.

    Attributes:
        policy : Policy the model agent plays, None when no run is loaded.
        greedy : Pick rule of the model agent.
        names  : AgentNames holding the canonical agent registry.
    """

    NAMES : tuple[str, ...] = AgentNames().all

    def __init__(self, policy: Policy | None = None, greedy: bool = True, names: AgentNames = AgentNames()) -> None:
        """Keep the policy and the pick rule of the model agent."""
        self.policy     = policy
        self.greedy     = bool(greedy)
        self.names      = names
        self._factories : dict[str, type[Agent]] = {
            names.random           : RandomAgent,
            names.nearest          : NearestAgent,
            names.greedy_insertion : GreedyInsertionAgent,
            names.vroom_joint      : JointAgent,
        }

    def build(self, name: str) -> Agent:
        """Return the agent of one name.

        Raises:
            ValueError : When the name is unknown, or names the model while no policy is loaded.
        """
        if name not in self.names.all:
            raise ValueError(f"Unknown agent {name!r}; choose from {', '.join(self.names.all)}")
        if name == self.names.model and self.policy is None:
            raise ValueError("The model agent needs a policy restored from a run checkpoint")

        return ModelAgent(self.policy, self.greedy) if name == self.names.model else self._factories[name]()

    def build_all(self, names: Iterable[str]) -> dict[str, Agent]:
        """Return the agents of the given names, keyed by name in the given order."""
        return {name: self.build(name) for name in names}
