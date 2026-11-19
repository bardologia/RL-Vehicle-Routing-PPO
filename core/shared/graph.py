"""Observation of the assignment-v1 task: a heterogeneous job/vehicle graph built around the job being assigned."""

from typing import List

import numpy as np
import torch
from torch_geometric.data import HeteroData # type: ignore

from tools.auxiliary import LocalProjection
from .state          import RoutingState, Scenario


class GraphBuilder:
    """Builds the graph the policy observes for the current job; the feature name tuples are the only source of the input dimensions.

    Positions are east/north kilometres from the depot divided by `env.radius`. Job nodes carry their position, their pickup service time in hours and a one-hot of their status. Vehicle nodes carry their start position, their capacity over `env.capacity_max`, their assigned job count over `env.jobs_max`, their route's travel duration over the shift and the fraction of the shift their route leaves free. Three relations connect every job to every other job and every job to every vehicle in both directions; an edge carries a distance over `env.radius` and a link flag. A job-job edge measures the distance between the two jobs and is linked when one vehicle serves both; a job-vehicle edge measures the distance from the job to the nearest point the vehicle already visits (its start or one of its pickups) and is linked when the vehicle serves the job. The graph context holds the count of jobs still to assign, the current one included, over `env.jobs_max` and the fleet size over `env.vehicles_max`. `data["job"].current` is the boolean mask of the current job.

    Attributes:
        radius       : Distance scale, in km.
        capacity_max : Capacity scale, in bikes.
        jobs_max     : Job count scale.
        vehicles_max : Fleet size scale.
    """

    STATUSES         = ("pending", "current", "assigned", "unassigned")
    JOB_FEATURES     = ("east", "north", "service") + STATUSES
    VEHICLE_FEATURES = ("east", "north", "capacity", "assigned", "duration", "free")
    EDGE_FEATURES    = ("distance", "linked")
    CONTEXT_FEATURES = ("pending", "vehicles")
    RELATIONS        = (("job", "link", "job"), ("job", "link", "vehicle"), ("vehicle", "link", "job"))

    JOB_DIM     = len(JOB_FEATURES)
    VEHICLE_DIM = len(VEHICLE_FEATURES)
    EDGE_DIM    = len(EDGE_FEATURES)
    CONTEXT_DIM = len(CONTEXT_FEATURES)

    def __init__(self, env_config):
        """Keep the scales of the scenario distribution."""
        self.radius       = float(env_config.radius)
        self.capacity_max = float(env_config.capacity_max)
        self.jobs_max     = float(env_config.jobs_max)
        self.vehicles_max = float(env_config.vehicles_max)

    def statuses(self, scenario: Scenario, plan: RoutingState, cursor: int) -> List[str]:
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

    def _job_features(self, scenario, job_km, statuses):
        """Return the job feature matrix of shape (N, JOB_DIM)."""
        service = np.array([job.service for job in scenario.jobs], dtype=float) / 3600.0
        onehot  = np.array([[float(status == name) for name in self.STATUSES] for status in statuses], dtype=float)
        return np.column_stack([job_km / self.radius, service, onehot])

    def _vehicle_features(self, scenario, plan, vehicle_km):
        """Return the vehicle feature matrix of shape (M, VEHICLE_DIM)."""
        shift = float(scenario.shift_seconds)
        rows  = []

        for vehicle in scenario.vehicles:
            route    = plan.route_of_vehicle(vehicle.id)
            assigned = 0 if route is None else len(route.job_ids)
            duration = 0 if route is None else route.duration
            finish   = 0 if route is None else route.finish
            rows.append([vehicle.capacity / self.capacity_max, assigned / self.jobs_max, duration / shift, max(shift - finish, 0.0) / shift])

        return np.column_stack([vehicle_km / self.radius, np.array(rows, dtype=float)])

    def _context(self, statuses, scenario):
        """Return the graph context of shape (1, CONTEXT_DIM)."""
        pending = sum(1 for status in statuses if status in ("pending", "current"))
        return torch.tensor([[pending / self.jobs_max, len(scenario.vehicles) / self.vehicles_max]], dtype=torch.float32)

    def _owners(self, scenario, plan):
        """Return the id of the vehicle serving each job, -1 for a job no route serves, shape (N,)."""
        assignment = plan.assignment
        return np.array([assignment.get(job.id, -1) for job in scenario.jobs], dtype=int)

    def _vehicle_reach(self, scenario, plan, job_km, vehicle_km):
        """Return the distance in km from every job to the nearest point each vehicle visits, its start or a pickup, shape (N, M)."""
        reach = np.zeros((len(scenario.jobs), len(scenario.vehicles)))

        for vehicle in scenario.vehicles:
            route  = plan.route_of_vehicle(vehicle.id)
            points = [vehicle_km[vehicle.id]] + ([] if route is None else [job_km[job_id] for job_id in route.job_ids])
            gaps   = np.linalg.norm(job_km[:, None, :] - np.array(points)[None, :, :], axis=-1)
            reach[:, vehicle.id] = gaps.min(axis=1)

        return reach

    def _relation(self, distance, linked, skip_diagonal):
        """Return the edge index (2, E) and edge attributes (E, EDGE_DIM) of a dense relation given its (S, T) distance and link matrices."""
        rows, cols = np.meshgrid(np.arange(distance.shape[0]), np.arange(distance.shape[1]), indexing="ij")
        keep       = rows != cols if skip_diagonal else np.ones(distance.shape, dtype=bool)

        edge_index = torch.tensor(np.stack([rows[keep], cols[keep]]), dtype=torch.long).reshape(2, -1)
        edge_attr  = torch.tensor(np.column_stack([distance[keep] / self.radius, linked[keep].astype(float)]), dtype=torch.float32).reshape(-1, self.EDGE_DIM)
        return edge_index, edge_attr

    def build(self, scenario: Scenario, plan: RoutingState, cursor: int) -> HeteroData:
        """Build the observation of the job at `cursor`.

        Args:
            scenario : Scenario of the episode.
            plan     : Routes and unassigned jobs so far.
            cursor   : Index of the job being assigned.

        Returns:
            HeteroData with job.x (N, JOB_DIM), job.current (N,) bool, vehicle.x (M, VEHICLE_DIM), the three RELATIONS with edge_index (2, E) and edge_attr (E, EDGE_DIM), and context (1, CONTEXT_DIM).
        """
        projection = LocalProjection(scenario.depot)
        job_km     = projection.to_km([job.location for job in scenario.jobs])
        vehicle_km = projection.to_km([vehicle.start for vehicle in scenario.vehicles])
        statuses   = self.statuses(scenario, plan, cursor)

        data                = HeteroData()
        data["job"].x       = torch.tensor(self._job_features(scenario, job_km, statuses), dtype=torch.float32)
        data["job"].current = torch.tensor([status == "current" for status in statuses], dtype=torch.bool)
        data["vehicle"].x   = torch.tensor(self._vehicle_features(scenario, plan, vehicle_km), dtype=torch.float32)
        data.context        = self._context(statuses, scenario)

        owners   = self._owners(scenario, plan)
        fleet    = np.arange(len(scenario.vehicles))
        job_gaps = np.linalg.norm(job_km[:, None, :] - job_km[None, :, :], axis=-1)
        reach    = self._vehicle_reach(scenario, plan, job_km, vehicle_km)
        same     = (owners[:, None] == owners[None, :]) & (owners[:, None] >= 0)
        serves   = owners[:, None] == fleet[None, :]

        relations = {
            ("job", "link", "job")     : self._relation(job_gaps, same, skip_diagonal=True),
            ("job", "link", "vehicle") : self._relation(reach, serves, skip_diagonal=False),
            ("vehicle", "link", "job") : self._relation(reach.T, serves.T, skip_diagonal=False),
        }
        for relation, (edge_index, edge_attr) in relations.items():
            data[relation].edge_index = edge_index
            data[relation].edge_attr  = edge_attr

        return data
