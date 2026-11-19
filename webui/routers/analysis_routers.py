"""API routes of the routing analysis services: runs, recordings, traces, Lab scenarios, buildings and service health.

Each router owns one URL section and hands its requests to the service that
answers them. Multi-segment paths are matched as wildcards and split inside
the action, and every segment is percent-decoded before it reaches a service.
"""

from __future__ import annotations

from urllib.parse import unquote

from routers.dispatch import HttpExchange, RouteTable, SubRouter
from web_errors       import ApiError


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
    def single(cls, key: str) -> str:
        """Returns the one percent-decoded segment of a wildcard key.

        Raises:
            ApiError : The key spans more than one segment or is empty (404).
        """
        parts = cls.segments(key, 1)
        if parts is None:
            raise ApiError(404, "not found")
        return parts[0]

    @staticmethod
    def query_int(exchange: HttpExchange, name: str, default: int | None) -> int | None:
        """Returns query parameter `name` as an integer, or `default` when it is absent.

        Raises:
            ApiError : The parameter is present but not an integer (400).
        """
        raw = exchange.text(name)
        if not raw:
            return default

        try:
            return int(raw)
        except ValueError:
            raise ApiError(400, f"query parameter '{name}' must be an integer")


class HealthRouter(SubRouter):
    """Serves the health of the OSRM and VROOM services.

    Attributes:
        lab : Scenario lab probing both services.
    """

    def __init__(self, lab) -> None:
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
    """

    def __init__(self, runs, checkpoints, findings) -> None:
        """Stores the run services and declares the routes."""
        self.runs        = runs
        self.checkpoints = checkpoints
        self.findings    = findings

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
        exchange.send_json(self.runs.run_curves(PathArgs.single(key)))

    def health(self, exchange: HttpExchange, key: str) -> None:
        """Answers with the training-health charts of one run."""
        exchange.send_json(self.runs.health(PathArgs.single(key)))

    def run_findings(self, exchange: HttpExchange, key: str) -> None:
        """Answers with the findings of one run, for the report seed given in the query when there is one."""
        exchange.send_json({"findings": self.findings.findings(PathArgs.single(key), PathArgs.query_int(exchange, "seed", None))})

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

        if len(parts) == 3 and parts[0] and parts[1] == "evaluation" and parts[2].isdigit():
            exchange.send_json(self.runs.report(unquote(parts[0]), int(parts[2])))
            return

        exchange.not_found()


class EpisodeRouter(SubRouter):
    """Serves the interactive recordings of the Episode and Lab views.

    Attributes:
        episodes : Episode service recording and listing episodes.
    """

    def __init__(self, episodes) -> None:
        """Stores the episode service and declares the routes."""
        self.episodes = episodes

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
        exchange.send_json({"episodes": self.episodes.list(), "agents": list(self.episodes.AGENTS)})

    def create(self, exchange: HttpExchange) -> None:
        """Starts a recording described by the request body."""
        exchange.send_json(self.episodes.create(exchange.body))

    def scenario(self, exchange: HttpExchange, key: str) -> None:
        """Answers with the scenario of one recording."""
        exchange.send_json(self.episodes.scenario(PathArgs.single(key)))

    def agents(self, exchange: HttpExchange, key: str) -> None:
        """Adds lanes to one recording."""
        exchange.send_json(self.episodes.add_agents(PathArgs.single(key), exchange.body))

    def cancel(self, exchange: HttpExchange, key: str) -> None:
        """Cancels the queued lanes of one recording."""
        exchange.send_json(self.episodes.cancel(PathArgs.single(key)))

    def status(self, exchange: HttpExchange, key: str) -> None:
        """Answers with the state of one recording."""
        exchange.send_json(self.episodes.status(PathArgs.single(key)))


class TraceRouter(SubRouter):
    """Serves episode traces: the lanes of a recording and the inference traces of a run.

    Attributes:
        traces : Trace store reading and presenting traces.
    """

    def __init__(self, traces) -> None:
        """Stores the trace store and declares the routes."""
        self.traces = traces

        super().__init__(("/api/traces",))

    def declare(self, table: RouteTable) -> None:
        """Registers the lane and inference trace routes."""
        table.wildcard("GET", "/api/traces/episode/",   "", self.lane)
        table.wildcard("GET", "/api/traces/inference/", "", self.inference)

    def lane(self, exchange: HttpExchange, key: str) -> None:
        """Answers with the trace of one ``<episode>/<agent_key>`` lane.

        Raises:
            ApiError : The key does not have two segments (404).
        """
        parts = PathArgs.segments(key, 2)
        if parts is None:
            raise ApiError(404, "not found")

        exchange.send_json(self.traces.lane(parts[0], parts[1]))

    def inference(self, exchange: HttpExchange, key: str) -> None:
        """Answers with the inference trace of one ``<run>/<seed>`` key.

        Raises:
            ApiError : The key does not have two segments or the seed is not an integer (404).
        """
        parts = PathArgs.segments(key, 2)
        if parts is None or not parts[1].isdigit():
            raise ApiError(404, "not found")

        exchange.send_json(self.traces.inference(parts[0], int(parts[1])))


class ScenarioRouter(SubRouter):
    """Serves the Lab: templates, sampling and the saved scenarios.

    Attributes:
        lab       : Scenario lab serving templates and samples.
        scenarios : Store of saved scenarios.
    """

    def __init__(self, lab, scenarios) -> None:
        """Stores the Lab services and declares the routes."""
        self.lab       = lab
        self.scenarios = scenarios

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
        """Answers with the scenario templates."""
        exchange.send_json({"templates": self.lab.list_templates()})

    def sample(self, exchange: HttpExchange) -> None:
        """Samples the scenario of the seed in the request body.

        Raises:
            ApiError : The seed is not a non-negative integer (400).
        """
        seed = exchange.body.get("seed", 0)
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ApiError(400, "seed must be a non-negative integer")

        exchange.send_json(self.lab.sample(seed))

    def listing(self, exchange: HttpExchange) -> None:
        """Answers with the saved scenarios."""
        exchange.send_json({"scenarios": self.scenarios.list()})

    def get(self, exchange: HttpExchange, key: str) -> None:
        """Answers with one saved scenario."""
        exchange.send_json(self.scenarios.get(PathArgs.single(key)))

    def put(self, exchange: HttpExchange, key: str) -> None:
        """Saves the scenario in the request body under a name."""
        exchange.send_json(self.scenarios.put(PathArgs.single(key), exchange.body))

    def delete(self, exchange: HttpExchange, key: str) -> None:
        """Deletes one saved scenario."""
        exchange.send_json(self.scenarios.delete(PathArgs.single(key)))


class BuildingRouter(SubRouter):
    """Serves the building tiles of the map and the state of their cache.

    Attributes:
        buildings : Building tile cache.
    """

    def __init__(self, buildings) -> None:
        """Stores the tile cache and declares the routes."""
        self.buildings = buildings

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
        parts = PathArgs.segments(key, 3)
        if parts is None or not all(part.isdigit() for part in parts):
            exchange.not_found()
            return

        payload = self.buildings.tile(int(parts[0]), int(parts[1]), int(parts[2]))
        exchange.send_payload("application/json", payload, "max-age=86400")
