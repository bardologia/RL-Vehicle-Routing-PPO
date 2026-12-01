"""Scenario distribution configuration for the assignment-v1 environment."""

from dataclasses import dataclass


@dataclass
class EnvironmentConfig:
    """Scenario distribution of the assignment-v1 task.

    Attributes:
        center        : Centre of the service area as (longitude, latitude) in degrees.
        radius        : Radius of the disc holding job locations and vehicle starts, in km.
        depot_radius  : Radius around `center` inside which the depot is sampled, in km.
        depot_service : Service time of one bike delivery at the depot, in seconds.
        shift_seconds : Length of every vehicle's shift window [0, shift_seconds], in seconds.
        vehicles_min  : Smallest number of vehicles in a scenario.
        vehicles_max  : Largest number of vehicles in a scenario.
        jobs_min      : Smallest number of retrieval jobs in a scenario.
        jobs_max      : Largest number of retrieval jobs in a scenario.
        capacity_min  : Smallest vehicle capacity, in bikes.
        capacity_max  : Largest vehicle capacity, in bikes.
        service_min   : Shortest pickup service time, in seconds.
        service_max   : Longest pickup service time, in seconds.
        scenario_seed : First episode seed of the training band.
    """

    center        : tuple[float, float] = (-46.63, -23.55)
    radius        : float               = 15.0
    depot_radius  : float               = 3.0
    depot_service : int                 = 120
    shift_seconds : int                 = 28_800

    vehicles_min : int = 2
    vehicles_max : int = 4
    jobs_min     : int = 6
    jobs_max     : int = 20
    capacity_min : int = 3
    capacity_max : int = 5
    service_min  : int = 300
    service_max  : int = 900

    scenario_seed : int = 42
