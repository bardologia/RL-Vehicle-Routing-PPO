"""The assignment-v1 environment: retrieval jobs arrive one at a time and each joins the route of the vehicle the agent picks."""

from dataclasses import dataclass

from torch_geometric.data import HeteroData

from configuration import Config
from tools.logger  import Logger, NullLogger
from .graph        import GraphBuilder
from .rewards      import RewardCalculator
from .sampling     import ScenarioSampler
from .services     import VroomClient
from .state        import Job, Route, RoutingState, Scenario


@dataclass(frozen=True)
class TaskSpec:
    """Task identifier written into checkpoints, training logs and evaluation metadata.

    Attributes:
        task : Canonical identifier of the assignment-v1 task.
    """

    task : str = "assignment-v1"


class AssignmentEnvironment:
    """Presents a scenario's jobs in order and re-solves only the chosen vehicle with VROOM after every pick.

    A pick fits when VROOM serves every job of the chosen vehicle, the new one included, in a single-vehicle solve; otherwise the new job is marked unassigned and the vehicle keeps its previous route. The reward of a step is minus the chosen route's cost growth over `reward.cost_scale_seconds`, minus `reward.unassigned_penalty` when the job did not fit, so the episode return is minus the plan's route hours minus the penalty per unassigned job.

    Attributes:
        config   : Config whose env, reward and service sections drive the environment.
        logger   : Logger handed to the VROOM client.
        vroom    : VroomClient answering the single-vehicle and joint solves.
        geometry : Whether every solve asks VROOM for route polylines.
        sampler  : ScenarioSampler drawing a scenario per seed.
        graph    : GraphBuilder producing the observations.
        reward   : RewardCalculator scoring steps and plans.
        scenario : Scenario of the running episode.
        plan     : Routes and unassigned jobs so far.
        cursor   : Index of the job waiting for a vehicle; equal to the job count once the episode is over.
    """

    def __init__(self, config: Config, vroom: VroomClient | None = None, logger: Logger | NullLogger | None = None, geometry: bool = False) -> None:
        """Build the sampler, the graph builder, the reward and, unless one is given, a VROOM client on `config.service`."""
        self.config   = config
        self.logger   = logger or NullLogger()
        self.vroom    = vroom or VroomClient(config.service, self.logger)
        self.geometry = bool(geometry)
        self.sampler  = ScenarioSampler(config.env)
        self.graph    = GraphBuilder(config.env)
        self.reward   = RewardCalculator(config.reward)

        self.scenario : Scenario | None     = None
        self.plan     : RoutingState | None = None
        self.cursor   : int                 = 0

    @property
    def done(self) -> bool:
        """Return whether every job of the scenario has been presented."""
        return self.cursor >= len(self.scenario.jobs)

    @property
    def current_job(self) -> Job:
        """Return the job waiting for a vehicle.

        Raises:
            RuntimeError : When the episode is over.
        """
        if self.done:
            raise RuntimeError(f"The episode is over: all {len(self.scenario.jobs)} jobs have been presented")
        return self.scenario.jobs[self.cursor]

    @property
    def num_vehicles(self) -> int:
        """Return the fleet size of the scenario."""
        return len(self.scenario.vehicles)

    def load(self, scenario: Scenario) -> None:
        """Start an episode on the scenario with an empty plan and the first job current.

        Raises:
            ValueError : When the scenario has no vehicle.
        """
        if not scenario.vehicles:
            raise ValueError("A scenario needs at least one vehicle")

        self.scenario = scenario
        self.plan     = RoutingState()
        self.cursor   = 0

    def sample_episode(self, seed: int) -> Scenario:
        """Start an episode on the scenario sampled for `seed` and return that scenario; global random generators are left alone."""
        self.load(self.sampler.sample(seed))
        return self.scenario

    def observe(self) -> HeteroData:
        """Return the observation graph of the current job.

        Raises:
            RuntimeError : When the episode is over.
        """
        if self.done:
            raise RuntimeError(f"The episode is over: all {len(self.scenario.jobs)} jobs have been presented")
        return self.graph.build(self.scenario, self.plan, self.cursor)

    def probe(self, vehicle_index: int) -> int | None:
        """Return the route cost growth in seconds if the current job joined the vehicle, or None when it does not fit; the plan is unchanged."""
        route = self._insert(int(vehicle_index))
        return None if route is None else route.cost - self._route_cost(int(vehicle_index))

    def probes(self) -> list[int | None]:
        """Return `probe` for every vehicle of the fleet, in vehicle order."""
        return [self.probe(vehicle_index) for vehicle_index in range(self.num_vehicles)]

    def step(self, vehicle_index: int) -> tuple[float, dict[str, object]]:
        """Assign the current job to the vehicle and advance to the next job.

        Args:
            vehicle_index : Index of the chosen vehicle in the scenario's fleet.

        Returns:
            The step reward and an info dict with "job_id", "vehicle_id", "fitted", "cost_increase" (seconds), "plan_cost" (seconds) and "reward".

        Raises:
            RuntimeError : When the episode is over.
            IndexError   : When the vehicle index is outside the fleet.
        """
        vehicle_index = int(vehicle_index)
        job           = self.current_job
        before        = self._route_cost(vehicle_index)
        route         = self._insert(vehicle_index)

        if route is None:
            self.plan.mark_unassigned(job.id)
        else:
            self.plan.replace_route(route)

        increase     = self._route_cost(vehicle_index) - before
        reward       = self.reward.step(increase, route is not None)
        self.cursor += 1

        info : dict[str, object] = {
            "job_id"        : int(job.id),
            "vehicle_id"    : vehicle_index,
            "fitted"        : route is not None,
            "cost_increase" : int(increase),
            "plan_cost"     : int(self.plan.cost),
            "reward"        : float(reward),
        }
        return reward, info

    def _route_cost(self, vehicle_index: int) -> int:
        """Return the cost of the vehicle's current route in seconds, 0 when it serves no job."""
        route = self.plan.route_of_vehicle(vehicle_index)
        return 0 if route is None else route.cost

    def _insert(self, vehicle_index: int) -> Route | None:
        """Return the vehicle's route re-solved with the current job added, or None when VROOM leaves any of its jobs unserved.

        Raises:
            IndexError : When the vehicle index is outside the fleet.
        """
        if not 0 <= vehicle_index < self.num_vehicles:
            raise IndexError(f"Vehicle index {vehicle_index} outside the fleet of {self.num_vehicles}")

        route    = self.plan.route_of_vehicle(vehicle_index)
        job_ids  = ([] if route is None else route.job_ids) + [self.current_job.id]
        solution = self.vroom.solve(self.scenario, [vehicle_index], job_ids, self.geometry)

        if solution is None or solution.unassigned_ids:
            return None
        return solution.routes[vehicle_index]

    def solve_joint(self) -> RoutingState:
        """Return the reference plan: one VROOM call with every job and every vehicle of the scenario.

        Raises:
            RuntimeError : When VROOM refuses the joint request.
        """
        plan = self.vroom.solve_joint(self.scenario, self.geometry)
        if plan is None:
            raise RuntimeError(f"VROOM refused the joint solve of a scenario with {len(self.scenario.jobs)} jobs and {self.num_vehicles} vehicles")
        return plan
