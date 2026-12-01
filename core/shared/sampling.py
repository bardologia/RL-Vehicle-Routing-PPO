"""Seeded sampler of assignment-v1 scenarios."""

import numpy as np

from configuration.environment import EnvironmentConfig
from tools.auxiliary           import LocalProjection
from .state                    import Job, Scenario, Vehicle


class ScenarioSampler:
    """Draws one scenario per seed from the distribution set by the environment config.

    The depot lies within `depot_radius` km of the centre; vehicle starts and job locations are uniform in the disc of `radius` km around the centre. Counts, capacities and service times are uniform integers inside their configured bounds.

    Attributes:
        env_config : EnvironmentConfig holding the scenario distribution.
        projection : Kilometre projection around the centre of the service area.
    """

    def __init__(self, env_config: EnvironmentConfig) -> None:
        """Keep the scenario distribution and build the projection around its centre."""
        self.env_config = env_config
        self.projection = LocalProjection(env_config.center)

    def _depot(self, rng: np.random.Generator) -> tuple[float, float]:
        """Return the depot location."""
        return self._disc(rng, self.env_config.depot_radius, 1)[0]

    def _vehicles(self, rng: np.random.Generator) -> list[Vehicle]:
        """Return the fleet with sampled starts and capacities."""
        env        = self.env_config
        count      = int(rng.integers(env.vehicles_min, env.vehicles_max + 1))
        starts     = self._disc(rng, env.radius, count)
        capacities = rng.integers(env.capacity_min, env.capacity_max + 1, size=count)
        return [Vehicle(id=index, start=starts[index], capacity=int(capacities[index])) for index in range(count)]

    def _jobs(self, rng: np.random.Generator) -> list[Job]:
        """Return the retrieval jobs with sampled locations and service times, in presentation order."""
        env       = self.env_config
        count     = int(rng.integers(env.jobs_min, env.jobs_max + 1))
        locations = self._disc(rng, env.radius, count)
        services  = rng.integers(env.service_min, env.service_max + 1, size=count)
        return [Job(id=index, location=locations[index], service=int(services[index])) for index in range(count)]

    def _disc(self, rng: np.random.Generator, radius_km: float, count: int) -> list[tuple[float, float]]:
        """Return `count` (longitude, latitude) points uniform in the disc of `radius_km` around the centre."""
        theta   = rng.random(count) * 2.0 * np.pi
        radius  = np.sqrt(rng.random(count)) * float(radius_km)
        offsets = np.column_stack([radius * np.cos(theta), radius * np.sin(theta)])
        return [(float(lon), float(lat)) for lon, lat in self.projection.to_degrees(offsets)]

    def sample(self, seed: int) -> Scenario:
        """Draw the scenario of one seed; the same seed always yields the same scenario.

        Args:
            seed : Episode seed.

        Returns:
            The sampled Scenario.
        """
        rng = np.random.default_rng(int(seed))

        return Scenario(
            depot         = self._depot(rng),
            vehicles      = self._vehicles(rng),
            jobs          = self._jobs(rng),
            shift_seconds = int(self.env_config.shift_seconds),
            depot_service = int(self.env_config.depot_service),
        )
