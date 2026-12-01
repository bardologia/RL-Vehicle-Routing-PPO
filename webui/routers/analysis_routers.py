"""API routes of the routing analysis services: runs, recordings, traces, Lab scenarios, buildings and service health.

Each router owns one URL section and hands its requests to the service that
answers them. Multi-segment paths are matched as wildcards and split inside
the action, and every segment is percent-decoded before it reaches a service.
"""

from __future__ import annotations

from dataclasses  import dataclass
from urllib.parse import unquote

from building_tiles     import BuildingTiles
from checkpoint_catalog import CheckpointCatalog
from episode_service    import EpisodeService
from findings           import RunFindings
from results_browser    import RunBrowser
from routers.dispatch   import HttpExchange, RouteTable, SubRouter
from scenario_lab       import ScenarioLab
from scenario_store     import ScenarioStore
from trace_store        import TraceStore
from web_errors         import ApiError


@dataclass(frozen=True)
class AnalysisRouteConfig:
    """HTTP statuses, segment counts and cache headers for analysis API routes.

    Attributes:
        bad_request_status    : HTTP status for malformed query or body parameters.
        not_found_status      : HTTP status for invalid wildcard segment shapes.
        evaluation_segment    : Path segment selecting a run's evaluation report.
        evaluation_parts      : Expected segment count for `<run>/evaluation/<seed>`.
        trace_parts           : Expected segment count for `<episode>/<agent_key>`.
        tile_parts            : Expected segment count for `<zoom>/<x>/<y>`.
        json_content_type     : MIME type for building GeoJSON tile responses.
        tile_cache_control    : Cache-Control header sent on building tile responses.
    """

    bad_request_status : int = 400
    not_found_status   : int = 404
    evaluation_segment : str = "evaluation"
    evaluation_parts   : int = 3
    trace_parts        : int = 2
    tile_parts         : int = 3
    json_content_type  : str = "application/json"
    tile_cache_control : str = "max-age=86400"


class PathArgs:
    """Splitting and parsing of wildcard path keys and query parameters."""

    @staticmethod
    def segments(key: str, count: int) -> list[str] | None:
        """Returns the percent-decoded segments of a wildcard key, or None when it does not have exactly `count` of them."""
        parts = key.split("/")
        if len(parts) != count or not all(parts):
            return None
        return [unquote(part) for part in parts]

    @classmethod
    def single(cls, key: str, config: AnalysisRouteConfig | None = None) -> str:
        """Returns the one percent-decoded segment of a wildcard key.

        Args:
            key    : Wildcard path segment extracted by the route table.
            config : Optional AnalysisRouteConfig supplying the 404 status code.

        Returns:
            Percent-decoded single segment.

        Raises:
            ApiError : The key spans more than one segment or is empty (404).
        """
        route_config = config or AnalysisRouteConfig()
        parts        = cls.segments(key, 1)
        if parts is None:
            raise ApiError(route_config.not_found_status, "not found")
        return parts[0]

    @staticmethod
    def query_int(exchange: HttpExchange, name: str, default: int | None, config: AnalysisRouteConfig | None = None) -> int | None:
        """Returns query parameter `name` as an integer, or `default` when it is absent.

        Args:
            exchange : Request exchange holding parsed query parameters.
            name     : Query parameter name.
            default  : Fallback returned when the parameter is absent.
            config   : Optional AnalysisRouteConfig supplying the 400 status code.

        Returns:
            Parsed integer value or `default`.

        Raises:
            ApiError : The parameter is present but not an integer (400).
        """
        route_config = config or AnalysisRouteConfig()
        raw          = exchange.text(name)
        if not raw:
            return default

        try:
            return int(raw)
        except ValueError:
            raise ApiError(route_config.bad_request_status, f"query parameter '{name}' must be an integer")


class HealthRouter(SubRouter):
    """Serves the health of the OSRM and VROOM services.

    Attributes:
        lab : Scenario lab probing both services.
    """

    def __init__(self, lab: ScenarioLab) -> None:
        """Stores the scenario lab and declares the route."""
        self.lab = lab

        super().__init__(("/api/health",))

    def declare(self, table: RouteTable) -> None:
        """Registers the health route."""
        table.add("GET", "/api/health", self.health)

    def health(self, exchange: HttpExchange) -> None:
        """Answers with the reachability of OSRM and VROOM."""
        exchange.send_json(self.lab.health())


class RunRouter(SubRouter):
    """Serves the run list, the checkpoint catalog and every per-run payload.

    Attributes:
        runs        : Run browser reading run directories.
        checkpoints : Checkpoint catalog judging loadability.
        findings    : Run findings over the report, the checkpoint and the curves.
        config      : AnalysisRouteConfig holding route constants.
    """

    def __init__(self, runs: RunBrowser, checkpoints: CheckpointCatalog, findings: RunFindings, config: AnalysisRouteConfig | None = None) -> None:
        """Stores the run services and declares the routes."""
        self.runs        = runs
        self.checkpoints = checkpoints
        self.findings    = findings
        self.config      = config or AnalysisRouteConfig()

        super().__init__(("/api/runs", "/api/checkpoints"))

    def declare(self, table: RouteTable) -> None:
        """Registers the run list, checkpoint list and per-run routes."""
        table.add("GET", "/api/checkpoints", self.checkpoint_list)
        table.add("GET", "/api/runs",        self.run_list)
        table.wildcard("GET", "/api/runs/", "/curves",   self.curves)
        table.wildcard("GET", "/api/runs/", "/health",   self.health)
        table.wildcard("GET", "/api/runs/", "/findings", self.run_findings)
        table.wildcard("GET", "/api/runs/", "",          self.run_item)

    def checkpoint_list(self, exchange: HttpExchange) -> None:
        """Answers with every checkpoint and its loadability."""
        exchange.send_json({"checkpoints": self.checkpoints.list()})

    def run_list(self, exchange: HttpExchange) -> None:
        """Answers with every run directory."""
        exchange.send_json({"runs": self.runs.list_runs()})

    def curves(self, exchange: HttpExchange, key: str) -> None:
        """Answers with the logged training curves of one run."""
        exchange.send_json(self.runs.run_curves(PathArgs.single(key, self.config)))

    def health(self, exchange: HttpExchange, key: str) -> None:
        """Answers with the training-health charts of one run."""
        exchange.send_json(self.runs.health(PathArgs.single(key, self.config)))

    def run_findings(self, exchange: HttpExchange, key: str) -> None:
        """Answers with the findings of one run, for the report seed given in the query when there is one."""
        exchange.send_json({"findings": self.findings.findings(PathArgs.single(key, self.config), PathArgs.query_int(exchange, "seed", None, self.config))})

    def run_item(self, exchange: HttpExchange, key: str) -> None:
        """Answers with a run's detail, or one of its evaluation reports.

        Args:
            exchange : Request being answered.
            key      : Wildcard key, either ``<run>`` or ``<run>/evaluation/<seed>``.

        Returns:
            None. Answers 404 for any other shape of key.
        """
        parts = key.split("/")

        if len(parts) == 1 and parts[0]:
            exchange.send_json(self.runs.run_detail(unquote(parts[0])))
            return

        if len(parts) == self.config.evaluation_parts and parts[0] and parts[1] == self.config.evaluation_segment and parts[2].isdigit():
            exchange.send_json(self.runs.report(unquote(parts[0]), int(parts[2])))
            return

        exchange.not_found()


class EpisodeRouter(SubRouter):
    """Serves the interactive recordings of the Episode and Lab views.

    Attributes:
        episodes : Episode service recording and listing episodes.
        config   : AnalysisRouteConfig holding route constants.
    """

    def __init__(self, episodes: EpisodeService, config: AnalysisRouteConfig | None = None) -> None:
        """Stores the episode service and declares the routes."""
        self.episodes = episodes
        self.config   = config or AnalysisRouteConfig()

        super().__init__(("/api/episodes",))

    def declare(self, table: RouteTable) -> None:
        """Registers the episode list, creation and per-episode routes."""
        table.add("GET",  "/api/episodes", self.listing)
        table.add("POST", "/api/episodes", self.create)
        table.wildcard("GET",  "/api/episodes/", "/scenario", self.scenario)
        table.wildcard("POST", "/api/episodes/", "/agents",   self.agents)
        table.wildcard("POST", "/api/episodes/", "/cancel",   self.cancel)
        table.wildcard("GET",  "/api/episodes/", "",          self.status)

    def listing(self, exchange: HttpExchange) -> None:
        """Answers with the stored recordings and the agent names a lane may play."""
        exchange.send_json({"episodes": self.episodes.list(), "agents": list(self.episodes.agent_names())})

    def create(self, exchange: HttpExchange) -> None:
        """Starts a recording described by the request body."""
        exchange.send_json(self.episodes.create(exchange.body))

    def scenario(self, exchange: HttpExchange, key: str) -> None:
        """Answers with the scenario of one recording."""
        exchange.send_json(self.episodes.scenario(PathArgs.single(key, self.config)))

    def agents(self, exchange: HttpExchange, key: str) -> None:
        """Adds lanes to one recording."""
        exchange.send_json(self.episodes.add_agents(PathArgs.single(key, self.config), exchange.body))

    def cancel(self, exchange: HttpExchange, key: str) -> None:
        """Cancels the queued lanes of one recording."""
        exchange.send_json(self.episodes.cancel(PathArgs.single(key, self.config)))

    def status(self, exchange: HttpExchange, key: str) -> None:
        """Answers with the state of one recording."""
        exchange.send_json(self.episodes.status(PathArgs.single(key, self.config)))


class TraceRouter(SubRouter):
    """Serves the episode traces of a recording's lanes.

    Attributes:
        traces : Trace store reading and presenting traces.
        config : AnalysisRouteConfig holding route constants.
    """

    def __init__(self, traces: TraceStore, config: AnalysisRouteConfig | None = None) -> None:
        """Stores the trace store and declares the routes."""
        self.traces = traces
        self.config = config or AnalysisRouteConfig()

        super().__init__(("/api/traces",))

    def declare(self, table: RouteTable) -> None:
        """Registers the lane trace route."""
        table.wildcard("GET", "/api/traces/episode/", "", self.lane)

    def lane(self, exchange: HttpExchange, key: str) -> None:
        """Answers with the trace of one ``<episode>/<agent_key>`` lane.

        Args:
            exchange : Request being answered.
            key      : Wildcard key holding ``<episode>/<agent_key>``.

        Raises:
            ApiError : The key does not have two segments (404).
        """
        parts = PathArgs.segments(key, self.config.trace_parts)
        if parts is None:
            raise ApiError(self.config.not_found_status, "not found")

        exchange.send_json(self.traces.lane(parts[0], parts[1]))


class ScenarioRouter(SubRouter):
    """Serves the Lab: templates, sampling and the saved scenarios.

    Attributes:
        lab       : Scenario lab serving templates and samples.
        scenarios : Store of saved scenarios.
        config    : AnalysisRouteConfig holding route constants.
    """

    def __init__(self, lab: ScenarioLab, scenarios: ScenarioStore, config: AnalysisRouteConfig | None = None) -> None:
        """Stores the Lab services and declares the routes."""
        self.lab       = lab
        self.scenarios = scenarios
        self.config    = config or AnalysisRouteConfig()

        super().__init__(("/api/scenario", "/api/scenarios"))

    def declare(self, table: RouteTable) -> None:
        """Registers the template, sample and saved-scenario routes."""
        table.add("GET",  "/api/scenario/templates", self.templates)
        table.add("POST", "/api/scenario/sample",    self.sample)
        table.add("GET",  "/api/scenarios",          self.listing)
        table.wildcard("GET",    "/api/scenarios/", "", self.get)
        table.wildcard("PUT",    "/api/scenarios/", "", self.put)
        table.wildcard("DELETE", "/api/scenarios/", "", self.delete)

    def templates(self, exchange: HttpExchange) -> None:
        """Answers with the scenario templates and the empty scenario under the console's shift and depot service."""
        exchange.send_json({"templates": self.lab.list_templates(), "blank": self.lab.blank()})

    def sample(self, exchange: HttpExchange) -> None:
        """Samples the scenario of the seed in the request body.

        Args:
            exchange : Request carrying an optional integer "seed" in its body.

        Raises:
            ApiError : The seed is not a non-negative integer (400).
        """
        seed = exchange.body.get("seed", 0)
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ApiError(self.config.bad_request_status, "seed must be a non-negative integer")

        exchange.send_json(self.lab.sample(seed))

    def listing(self, exchange: HttpExchange) -> None:
        """Answers with the saved scenarios."""
        exchange.send_json({"scenarios": self.scenarios.list()})

    def get(self, exchange: HttpExchange, key: str) -> None:
        """Answers with one saved scenario."""
        exchange.send_json(self.scenarios.get(PathArgs.single(key, self.config)))

    def put(self, exchange: HttpExchange, key: str) -> None:
        """Saves the scenario in the request body under a name."""
        exchange.send_json(self.scenarios.put(PathArgs.single(key, self.config), exchange.body))

    def delete(self, exchange: HttpExchange, key: str) -> None:
        """Deletes one saved scenario."""
        exchange.send_json(self.scenarios.delete(PathArgs.single(key, self.config)))


class BuildingRouter(SubRouter):
    """Serves the building tiles of the map and the state of their cache.

    Attributes:
        buildings : Building tile cache.
        config    : AnalysisRouteConfig holding route constants.
    """

    def __init__(self, buildings: BuildingTiles, config: AnalysisRouteConfig | None = None) -> None:
        """Stores the tile cache and declares the routes."""
        self.buildings = buildings
        self.config    = config or AnalysisRouteConfig()

        super().__init__(("/api/buildings",))

    def declare(self, table: RouteTable) -> None:
        """Registers the cache status and tile routes."""
        table.add("GET", "/api/buildings/status", self.status)
        table.wildcard("GET", "/api/buildings/", ".json", self.tile)

    def status(self, exchange: HttpExchange) -> None:
        """Answers with the state of the tile cache."""
        exchange.send_json(self.buildings.status())

    def tile(self, exchange: HttpExchange, key: str) -> None:
        """Answers with one ``<zoom>/<x>/<y>`` building tile as GeoJSON, or 404 for any other key."""
        parts = PathArgs.segments(key, self.config.tile_parts)
        if parts is None or not all(part.isdigit() for part in parts):
            exchange.not_found()
            return

        payload = self.buildings.tile(int(parts[0]), int(parts[1]), int(parts[2]))
        exchange.send_payload(self.config.json_content_type, payload, self.config.tile_cache_control)
