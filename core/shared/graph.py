"""Observation of the assignment-v1 task: a heterogeneous job/vehicle graph built around the job being assigned."""

from collections.abc import Sequence
from dataclasses     import dataclass

import numpy as np
import torch
from torch_geometric.data import HeteroData

from configuration.environment import EnvironmentConfig
from tools.auxiliary           import LocalProjection
from .state                    import RoutingState, Scenario


@dataclass(frozen=True)
class GraphSpec:
    """Feature names, node types, relations and unit conversions of the observation graph.

    Attributes:
        job_node         : Node type name for retrieval jobs.
        vehicle_node     : Node type name for fleet vehicles.
        statuses         : Ordered job status labels used for one-hot encoding.
        job_features     : Ordered feature names on each job node.
        vehicle_features : Ordered feature names on each vehicle node.
        edge_features    : Ordered feature names on each edge.
        context_features : Ordered feature names on the graph-level context.
        relations        : Directed message-passing edge types connecting jobs and vehicles.
        seconds_per_hour : Conversion factor from seconds to hours for service times.
    """

    job_node         : str                              = "job"
    vehicle_node     : str                              = "vehicle"
    statuses         : tuple[str, ...]                  = ("pending", "current", "assigned", "unassigned")
    job_features     : tuple[str, ...]                  = ("east", "north", "service", "pending", "current", "assigned", "unassigned")
    vehicle_features : tuple[str, ...]                  = ("east", "north", "capacity", "assigned", "duration", "free")
    edge_features    : tuple[str, ...]                  = ("distance", "linked")
    context_features : tuple[str, ...]                  = ("pending", "vehicles")
    relations        : tuple[tuple[str, str, str], ...] = (("job", "link", "job"), ("job", "link", "vehicle"), ("vehicle", "link", "job"))
    seconds_per_hour : float                            = 3600.0

    @property
    def job_dim(self) -> int:
        """Return the width of each job node's feature vector."""
        return len(self.job_features)

    @property
    def vehicle_dim(self) -> int:
        """Return the width of each vehicle node's feature vector."""
        return len(self.vehicle_features)

    @property
    def edge_dim(self) -> int:
        """Return the width of each edge's feature vector."""
        return len(self.edge_features)

    @property
    def context_dim(self) -> int:
        """Return the width of the graph-level context vector."""
        return len(self.context_features)


class GraphBuilder:
    """Builds the graph the policy observes for the current job; `GraphSpec` is the single source of the input dimensions.

    Positions are east/north kilometres from the depot divided by `env.radius`. Job nodes carry their position, their pickup service time in hours and a one-hot of their status. Vehicle nodes carry their start position, their capacity over `env.capacity_max`, their assigned job count over `env.jobs_max`, their route's travel duration over the shift and the fraction of the shift their route leaves free. Three relations connect every job to every other job and every job to every vehicle in both directions; an edge carries a distance over `env.radius` and a link flag. A job-job edge measures the distance between the two jobs and is linked when one vehicle serves both; a job-vehicle edge measures the distance from the job to the nearest point the vehicle already visits (its start or one of its pickups) and is linked when the vehicle serves the job. The graph context holds the count of jobs still to assign, the current one included, over `env.jobs_max` and the fleet size over `env.vehicles_max`. `data["job"].current` is the boolean mask of the current job.

    Attributes:
        spec         : GraphSpec defining node types, feature names and relations.
        radius       : Distance scale, in km.
        capacity_max : Capacity scale, in bikes.
        jobs_max     : Job count scale.
        vehicles_max : Fleet size scale.
    """

    def __init__(self, env_config: EnvironmentConfig, spec: GraphSpec = GraphSpec()) -> None:
        """Keep the scales of the scenario distribution and the graph specification."""
        self.spec         = spec
        self.radius       = float(env_config.radius)
        self.capacity_max = float(env_config.capacity_max)
        self.jobs_max     = float(env_config.jobs_max)
        self.vehicles_max = float(env_config.vehicles_max)

    def statuses(self, scenario: Scenario, plan: RoutingState, cursor: int) -> list[str]:
        """Return the status of every job: pending after the cursor, current at it, assigned or unassigned before it."""
        assignment = plan.assignment
        statuses   = []

        for job in scenario.jobs:
            if job.id > cursor:
                statuses.append("pending")
            elif job.id == cursor:
                statuses.append("current")
            elif job.id in assignment:
                statuses.append("assigned")
            else:
                statuses.append("unassigned")

        return statuses

    def _job_features(self, scenario: Scenario, job_km: np.ndarray, statuses: Sequence[str]) -> np.ndarray:
        """Return the job feature matrix of shape (N, spec.job_dim)."""
        service = np.array([job.service for job in scenario.jobs], dtype=float) / self.spec.seconds_per_hour
        onehot  = np.array([[float(status == name) for name in self.spec.statuses] for status in statuses], dtype=float)
        return np.column_stack([job_km / self.radius, service, onehot])

    def _vehicle_features(self, scenario: Scenario, plan: RoutingState, vehicle_km: np.ndarray) -> np.ndarray:
        """Return the vehicle feature matrix of shape (M, spec.vehicle_dim)."""
        shift = float(scenario.shift_seconds)
        rows  = []

        for vehicle in scenario.vehicles:
            route    = plan.route_of_vehicle(vehicle.id)
            assigned = 0 if route is None else len(route.job_ids)
            duration = 0 if route is None else route.duration
            finish   = 0 if route is None else route.finish
            rows.append([vehicle.capacity / self.capacity_max, assigned / self.jobs_max, duration / shift, max(shift - finish, 0.0) / shift])

        return np.column_stack([vehicle_km / self.radius, np.array(rows, dtype=float)])

    def _context(self, statuses: Sequence[str], scenario: Scenario) -> torch.Tensor:
        """Return the graph context of shape (1, spec.context_dim)."""
        pending = sum(1 for status in statuses if status in ("pending", "current"))
        return torch.tensor([[pending / self.jobs_max, len(scenario.vehicles) / self.vehicles_max]], dtype=torch.float32)

    def _owners(self, scenario: Scenario, plan: RoutingState) -> np.ndarray:
        """Return the id of the vehicle serving each job, -1 for a job no route serves, shape (N,)."""
        assignment = plan.assignment
        return np.array([assignment.get(job.id, -1) for job in scenario.jobs], dtype=int)

    def _vehicle_reach(self, scenario: Scenario, plan: RoutingState, job_km: np.ndarray, vehicle_km: np.ndarray) -> np.ndarray:
        """Return the distance in km from every job to the nearest point each vehicle visits, its start or a pickup, shape (N, M)."""
        reach = np.zeros((len(scenario.jobs), len(scenario.vehicles)))

        for vehicle in scenario.vehicles:
            route                = plan.route_of_vehicle(vehicle.id)
            points               = [vehicle_km[vehicle.id]] + ([] if route is None else [job_km[job_id] for job_id in route.job_ids])
            gaps                 = np.linalg.norm(job_km[:, None, :] - np.array(points)[None, :, :], axis=-1)
            reach[:, vehicle.id] = gaps.min(axis=1)

        return reach

    def _relation(self, distance: np.ndarray, linked: np.ndarray, skip_diagonal: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the edge index (2, E) and edge attributes (E, spec.edge_dim) of a dense relation given its (S, T) distance and link matrices."""
        rows, cols = np.meshgrid(np.arange(distance.shape[0]), np.arange(distance.shape[1]), indexing="ij")
        keep       = rows != cols if skip_diagonal else np.ones(distance.shape, dtype=bool)

        edge_index = torch.tensor(np.stack([rows[keep], cols[keep]]), dtype=torch.long).reshape(2, -1)
        edge_attr  = torch.tensor(np.column_stack([distance[keep] / self.radius, linked[keep].astype(float)]), dtype=torch.float32).reshape(-1, self.spec.edge_dim)
        return edge_index, edge_attr

    def build(self, scenario: Scenario, plan: RoutingState, cursor: int) -> HeteroData:
        """Build the observation of the job at `cursor`.

        Args:
            scenario : Scenario of the episode.
            plan     : Routes and unassigned jobs so far.
            cursor   : Index of the job being assigned.

        Returns:
            HeteroData with job.x (N, job_dim), job.current (N,) bool, vehicle.x (M, vehicle_dim), the three relations with edge_index (2, E) and edge_attr (E, edge_dim), and context (1, context_dim).
        """
        projection = LocalProjection(scenario.depot)
        job_km     = projection.to_km([job.location for job in scenario.jobs])
        vehicle_km = projection.to_km([vehicle.start for vehicle in scenario.vehicles])
        statuses   = self.statuses(scenario, plan, cursor)

        data                             = HeteroData()
        data[self.spec.job_node].x       = torch.tensor(self._job_features(scenario, job_km, statuses), dtype=torch.float32)
        data[self.spec.job_node].current = torch.tensor([status == "current" for status in statuses], dtype=torch.bool)
        data[self.spec.vehicle_node].x   = torch.tensor(self._vehicle_features(scenario, plan, vehicle_km), dtype=torch.float32)
        data.context                     = self._context(statuses, scenario)

        owners   = self._owners(scenario, plan)
        fleet    = np.arange(len(scenario.vehicles))
        job_gaps = np.linalg.norm(job_km[:, None, :] - job_km[None, :, :], axis=-1)
        reach    = self._vehicle_reach(scenario, plan, job_km, vehicle_km)
        same     = (owners[:, None] == owners[None, :]) & (owners[:, None] >= 0)
        serves   = owners[:, None] == fleet[None, :]

        relations = {
            self.spec.relations[0] : self._relation(job_gaps, same, skip_diagonal=True),
            self.spec.relations[1] : self._relation(reach, serves, skip_diagonal=False),
            self.spec.relations[2] : self._relation(reach.T, serves.T, skip_diagonal=False),
        }
        for relation, (edge_index, edge_attr) in relations.items():
            data[relation].edge_index = edge_index
            data[relation].edge_attr  = edge_attr

        return data
