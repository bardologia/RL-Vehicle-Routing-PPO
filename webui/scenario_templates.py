"""Hand-built assignment-v1 scenarios for the Lab, each with the behaviour a good agent should show on it."""

from collections.abc import Sequence
from dataclasses     import dataclass

from configuration import EnvironmentConfig


@dataclass(frozen=True)
class ScenarioTemplateConfig:
    """Schema, default depot and custom shift durations for built-in Lab templates.

    Attributes:
        schema                       : Scenario schema marker.
        default_depot                : Default depot coordinates [longitude, latitude] in Sao Paulo.
        short_shift_seconds          : Shift duration in seconds for the short-shift template.
        out_of_reach_shift_seconds   : Shift duration in seconds for the out-of-reach template.
    """

    schema                     : str                 = "assignment-scenario-v1"
    default_depot              : tuple[float, float] = (-46.640, -23.545)
    short_shift_seconds        : int                 = 8400
    out_of_reach_shift_seconds : int                 = 5400


class ScenarioTemplates:
    """Catalog of small assignment scenarios around Sao Paulo.

    Every template is {"key", "title", "description", "expected", "scenario"}; the scenario is an assignment-scenario-v1 dict whose jobs are listed in presentation order. A template keeps the console's depot service time and shift unless the point it makes needs a shorter shift.

    Attributes:
        center        : Centre of the sampled area as [longitude, latitude], from the console's env section.
        shift_seconds : Default shift length in seconds, from the console's env section.
        depot_service : Depot delivery time in seconds, from the console's env section.
        config        : ScenarioTemplateConfig holding schema, default depot and template shift lengths.
    """

    def __init__(self, env_config: EnvironmentConfig, config: ScenarioTemplateConfig | None = None) -> None:
        """Keep the area centre, the shift and the depot service time of the console's env section."""
        self.center        = [float(env_config.center[0]), float(env_config.center[1])]
        self.shift_seconds = int(env_config.shift_seconds)
        self.depot_service = int(env_config.depot_service)
        self.config        = config or ScenarioTemplateConfig()

    def _two_neighbourhoods(self) -> dict[str, object]:
        """Two vehicles in opposite neighbourhoods, jobs alternating between them."""
        return {
            "key"         : "two_neighbourhoods",
            "title"       : "Two neighbourhoods",
            "description" : "Vehicle 0 starts in Santana in the north, vehicle 1 in Santo Amaro in the south. The jobs alternate between the two neighbourhoods.",
            "expected"    : "Every northern job joins vehicle 0 and every southern job vehicle 1. Nearest, greedy insertion and the joint plan agree; a policy that crosses the city pays for it in route hours.",
            "scenario"    : self._scenario(
                [(-46.628, -23.497, 4), (-46.703, -23.648, 4)],
                [(-46.635, -23.490, 300), (-46.700, -23.655, 300), (-46.620, -23.502, 420), (-46.712, -23.642, 300), (-46.640, -23.485, 600), (-46.695, -23.660, 300)],
            ),
        }

    def _multi_trip(self) -> dict[str, object]:
        """One small van and more jobs than it carries."""
        return {
            "key"         : "multi_trip",
            "title"       : "Multi-trip van",
            "description" : "One van with room for three bikes collects seven bikes around Pinheiros. VROOM plans a depot return whenever the van is full.",
            "expected"    : "Every job fits; the route visits the depot to unload after each third pickup. With one vehicle every agent produces the same plan, so the step rewards show the cost of each extra trip.",
            "scenario"    : self._scenario(
                [(-46.700, -23.562, 3)],
                [(-46.690, -23.560, 300), (-46.682, -23.552, 300), (-46.672, -23.566, 300), (-46.664, -23.548, 300), (-46.695, -23.570, 300), (-46.678, -23.575, 300), (-46.686, -23.545, 300)],
            ),
        }

    def _short_shift(self) -> dict[str, object]:
        """Two vehicles on a shift that only a balanced split of the jobs fits."""
        return {
            "key"         : "short_shift",
            "title"       : "Short shift",
            "description" : "Two vans work a shift of 2 h 20 min. Ten jobs with ten-minute services lie east and west of the centre, so the shift only holds them all when both vans share the work well.",
            "expected"    : "The joint plan, which sees every job, fits all ten. Greedy insertion and nearest, picking one job at a time, each run one van out of shift and leave a job unassigned at the penalty; an agent that keeps shift in reserve can match the joint plan.",
            "scenario"    : self._scenario(
                [(-46.660, -23.550, 5), (-46.620, -23.545, 5)],
                [(-46.700, -23.560, 600), (-46.580, -23.540, 600), (-46.710, -23.540, 600), (-46.570, -23.555, 600), (-46.690, -23.575, 600), (-46.590, -23.530, 600), (-46.720, -23.555, 600), (-46.575, -23.565, 600), (-46.705, -23.530, 600), (-46.585, -23.550, 600)],
                shift_seconds = self.config.short_shift_seconds,
            ),
        }

    def _idle_van(self) -> dict[str, object]:
        """A first job closer in a straight line to a van that is better left idle."""
        return {
            "key"         : "idle_van",
            "title"       : "Idle van",
            "description" : "The first job lies between the two vans, closer in a straight line to vehicle 0 in the west. Every later job lies in the east, on vehicle 1's side, and vehicle 1 passes the depot area anyway.",
            "expected"    : "A van's first job pays its whole drive to the depot, so the best plan leaves vehicle 0 idle: greedy insertion and the joint plan give all five jobs to vehicle 1. Nearest wakes vehicle 0 for the first job and drives about half as many route hours again.",
            "scenario"    : self._scenario(
                [(-46.700, -23.550, 5), (-46.580, -23.550, 5)],
                [(-46.645, -23.552, 300), (-46.590, -23.545, 300), (-46.600, -23.558, 300), (-46.610, -23.548, 300), (-46.595, -23.538, 300)],
            ),
        }

    def _out_of_reach(self) -> dict[str, object]:
        """One job too far to reach within a short shift."""
        return {
            "key"         : "out_of_reach",
            "title"       : "Out of reach",
            "description" : "Two vans work a ninety-minute shift around the centre. One job sits in Jundiai, about 50 km away, which no van can reach and return from within the shift.",
            "expected"    : "The Jundiai job is unassigned for every agent, the joint plan included, and costs the penalty once; the other jobs fit. The step that presents it shows no fitting vehicle in the probes.",
            "scenario"    : self._scenario(
                [(-46.650, -23.540, 4), (-46.620, -23.560, 4)],
                [(-46.660, -23.535, 300), (-46.880, -23.190, 300), (-46.615, -23.565, 300), (-46.645, -23.550, 300)],
                shift_seconds = self.config.out_of_reach_shift_seconds,
            ),
        }

    def blank(self) -> dict[str, object]:
        """Return an empty scenario with its depot at the area centre, the console's shift and its depot service time."""
        return self._scenario([], [], depot=self.center)

    def _scenario(
        self,
        vehicles      : Sequence[tuple[float, float, int]],
        jobs          : Sequence[tuple[float, float, int]],
        shift_seconds : int | None = None,
        depot         : Sequence[float] | None = None,
    ) -> dict[str, object]:
        """Return an assignment-scenario-v1 dict from (lon, lat, capacity) vehicles and (lon, lat, service) jobs, ids following list order."""
        return {
            "schema"        : self.config.schema,
            "depot"         : list(depot) if depot is not None else list(self.config.default_depot),
            "vehicles"      : [{"id": index, "start": [lon, lat], "capacity": capacity} for index, (lon, lat, capacity) in enumerate(vehicles)],
            "jobs"          : [{"id": index, "location": [lon, lat], "service": service} for index, (lon, lat, service) in enumerate(jobs)],
            "shift_seconds" : int(shift_seconds or self.shift_seconds),
            "depot_service" : self.depot_service,
        }

    def catalog(self) -> list[dict[str, object]]:
        """Return the five templates in display order."""
        return [self._two_neighbourhoods(), self._multi_trip(), self._short_shift(), self._idle_van(), self._out_of_reach()]
