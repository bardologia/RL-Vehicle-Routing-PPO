"""Interactive assignment-v1 recordings: agents played on one scenario each, as the lanes of a recording that the Episode and Lab views compare.

A recording resolves its source (a sampled seed, one scenario of an evaluation report, or a Lab scenario) to one scenario, then records every requested agent on it with `EpisodeRecorder`. Lanes run on a small thread pool, each on its own recorder, and requests return at once and poll for progress. Every recording is persisted under `episodes_dir/<episode_id>/`: `episode.json` with its source, scenario and lanes, and one trace JSON per finished lane.
"""

import json
import re
import threading
import time
import traceback
import uuid
from collections.abc    import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses        import asdict, dataclass, field
from pathlib            import Path

from checkpoint_catalog import CheckpointCatalog
from configuration      import Config, EnvironmentConfig, RewardConfig
from core.inference     import AgentNames, AgentRoster, EpisodeRecorder, TraceFile
from core.shared        import Scenario, ScenarioSampler
from project_paths      import ProjectPaths
from results_browser    import RunBrowser
from web_errors         import ApiError
from web_logger         import WebLogger


@dataclass(frozen=True)
class EpisodeLimitsConfig:
    """Thread pool, scenario bounds, identifiers and HTTP statuses for episode recordings.

    Attributes:
        workers            : Maximum concurrent lane-recording worker threads.
        thread_prefix      : Thread name prefix for the lane pool.
        max_jobs           : Maximum jobs allowed in a Lab scenario.
        max_vehicles       : Maximum vehicles allowed in a Lab scenario.
        max_seed           : Maximum accepted integer seed.
        max_name           : Maximum character length of a Lab scenario name.
        id_hex_length      : Hex prefix length for generated episode identifiers.
        error_max_length   : Maximum character length of stored single-line lane errors.
        run_name_pattern   : Compiled regex validating model run names.
        bad_request_status : HTTP status for malformed request payloads.
        not_found_status   : HTTP status for unknown episodes or lanes.
        conflict_status    : HTTP status for busy or unfinished lanes.
    """

    workers            : int             = 4
    thread_prefix      : str             = "episode-lane"
    max_jobs           : int             = 40
    max_vehicles       : int             = 8
    max_seed           : int             = 2 ** 31 - 1
    max_name           : int             = 64
    id_hex_length      : int             = 12
    error_max_length   : int             = 300
    run_name_pattern   : re.Pattern[str] = field(default_factory=lambda: re.compile(r"^[A-Za-z0-9_.\-]{1,96}$"))
    bad_request_status : int             = 400
    not_found_status   : int             = 404
    conflict_status    : int             = 409


@dataclass(frozen=True)
class EpisodeStorageConfig:
    """Filenames and extensions used to persist recordings and lane traces.

    Attributes:
        episode_filename : Filename holding a recording's state JSON.
        temp_filename    : Temporary filename used for atomic state replacement.
        trace_extension  : File extension for per-lane trace JSON files.
    """

    episode_filename : str = "episode.json"
    temp_filename    : str = "episode.json.tmp"
    trace_extension  : str = ".json"


@dataclass(frozen=True)
class EpisodeStatusConfig:
    """Canonical lifecycle status strings for recording lanes and episodes.

    Attributes:
        queued         : Status of a lane waiting in the pool queue.
        running        : Status of an actively recording lane or episode.
        finished       : Status of a completed lane or episode.
        failed         : Status of a failed lane or episode.
        cancelled      : Status of a cancelled lane or episode.
        active         : Tuple of statuses considered still in progress.
        lane_view_keys : Public lane dictionary fields copied into status views.
    """

    queued         : str             = "queued"
    running        : str             = "running"
    finished       : str             = "finished"
    failed         : str             = "failed"
    cancelled      : str             = "cancelled"
    active         : tuple[str, ...] = ("queued", "running")
    lane_view_keys : tuple[str, ...] = ("agent", "run_name", "greedy", "status", "error", "traceback", "summary")


class EpisodeService:
    """Records agents on the scenario of a recording and keeps every recording's state.

    A lane key is the agent name, or `model~<run>~greedy|sampled` for the policy of a run. A queued lane can be cancelled; a running lane finishes, which takes seconds since every step probes each vehicle with one VROOM solve.

    Attributes:
        paths    : ProjectPaths; recordings live under `episodes_dir/<episode_id>/`.
        config   : Base Config of the console; its service section serves every lane and its env and reward sections serve the seed and Lab sources.
        catalog  : CheckpointCatalog serving the restored policy of a run.
        runs     : RunBrowser serving the evaluation report of an evaluation source.
        logger   : Console logger receiving lane failures and VROOM warnings.
        limits   : EpisodeLimitsConfig holding pool size, bounds and HTTP statuses.
        storage  : EpisodeStorageConfig holding persisted filenames and extensions.
        statuses : EpisodeStatusConfig holding lane lifecycle labels.
        agents   : AgentNames providing canonical agent identifiers.
        files    : TraceFile writing the lane traces.
        episodes : Recordings in memory, keyed by episode id.
        lock     : Re-entrant lock guarding the recordings and their files.
        pool     : Thread pool recording the queued lanes.
    """

    def __init__(
        self,
        paths    : ProjectPaths,
        config   : Config,
        catalog  : CheckpointCatalog,
        runs     : RunBrowser,
        logger   : WebLogger,
        limits   : EpisodeLimitsConfig | None = None,
        storage  : EpisodeStorageConfig | None = None,
        statuses : EpisodeStatusConfig | None = None,
    ) -> None:
        """Keep the services and start the lane pool."""
        self.paths    = paths
        self.config   = config
        self.catalog  = catalog
        self.runs     = runs
        self.logger   = logger
        self.limits   = limits or EpisodeLimitsConfig()
        self.storage  = storage or EpisodeStorageConfig()
        self.statuses = statuses or EpisodeStatusConfig()
        self.agents   = AgentNames()
        self.files    = TraceFile()
        self.episodes : dict[str, dict[str, object]] = {}
        self.lock     = threading.RLock()
        self.pool     = ThreadPoolExecutor(max_workers=self.limits.workers, thread_name_prefix=self.limits.thread_prefix)

    def agent_names(self) -> tuple[str, ...]:
        """Return the canonical agent names a recording lane may play."""
        return self.agents.all

    def _seed_source(self, source: Mapping[str, object]) -> tuple[dict[str, object], dict[str, object], dict[str, object], int, Scenario]:
        """Return the public source, env, reward, episode seed and scenario of a sampled seed under the console's env."""
        seed     = self._int(source.get("seed"), "source.seed", 0, self.limits.max_seed)
        env      = asdict(self.config.env)
        scenario = ScenarioSampler(self.config.env).sample(seed)

        return {"kind": "seed", "seed": seed}, env, asdict(self.config.reward), seed, scenario

    def _evaluation_source(self, source: Mapping[str, object]) -> tuple[dict[str, object], dict[str, object], dict[str, object], int, Scenario]:
        """Return the public source, env, reward, episode seed and scenario of one scenario of an evaluation report, under the report's env and reward."""
        run    = str(source.get("run", ""))
        report = self._int(source.get("report_seed"), "source.report_seed", 0, self.limits.max_seed)
        meta   = self.runs.report(run, report)["meta"]
        index  = self._int(source.get("index"), "source.index", 0, meta["episodes"] - 1)
        seed   = meta["seed"] + index
        env    = self._environment(meta["env"])

        return {"kind": "evaluation", "run": run, "report_seed": report, "index": index, "seed": seed}, asdict(env), meta["reward"], seed, ScenarioSampler(env).sample(seed)

    def _scenario_source(self, source: Mapping[str, object]) -> tuple[dict[str, object], dict[str, object], dict[str, object], int, Scenario]:
        """Return the public source, env, reward, episode seed and scenario of a Lab scenario.

        Args:
            source : Request source mapping holding a Lab scenario, optional name and seed.

        Returns:
            Tuple of (public source, env dict, reward dict, seed, Scenario).

        Raises:
            ApiError : The scenario is malformed, empty or larger than max_jobs jobs or max_vehicles vehicles, or the name is not a short string (400).
        """
        try:
            scenario = Scenario.from_dict(source["scenario"])
        except (KeyError, TypeError, ValueError, IndexError) as error:
            raise ApiError(self.limits.bad_request_status, f"malformed scenario: {error!r}")

        if not 1 <= len(scenario.jobs) <= self.limits.max_jobs or not 1 <= len(scenario.vehicles) <= self.limits.max_vehicles:
            raise ApiError(self.limits.bad_request_status, f"a Lab scenario needs 1 to {self.limits.max_jobs} jobs and 1 to {self.limits.max_vehicles} vehicles, got {len(scenario.jobs)} and {len(scenario.vehicles)}")

        name = source.get("name")
        if name is not None and (not isinstance(name, str) or len(name) > self.limits.max_name):
            raise ApiError(self.limits.bad_request_status, f"source.name must be a string of at most {self.limits.max_name} characters")

        seed = self._int(source.get("seed", 0), "source.seed", 0, self.limits.max_seed)
        return {"kind": "scenario", "name": name, "seed": seed}, asdict(self.config.env), asdict(self.config.reward), seed, scenario

    def _int(self, value: object, name: str, low: int, high: int) -> int:
        """Return an integer field of a request body.

        Args:
            value : Candidate field value.
            name  : Field name reported in validation errors.
            low   : Minimum inclusive bound.
            high  : Maximum inclusive bound.

        Returns:
            Validated integer inside [low, high].

        Raises:
            ApiError : The value is not an integer inside [low, high] (400).
        """
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ApiError(self.limits.bad_request_status, f"{name} must be an integer between {low} and {high}")

        return value

    def _parse_source(self, body: Mapping[str, object]) -> tuple[dict[str, object], dict[str, object], dict[str, object], int, Scenario]:
        """Return the public source, env, reward, episode seed and scenario of a request body.

        Args:
            body : Request body containing a "source" mapping.

        Returns:
            Tuple of (public source, env dict, reward dict, seed, Scenario).

        Raises:
            ApiError : The source kind is unknown or its fields are malformed (400), or it names an unknown run or report (404).
        """
        source = body.get("source") or {}
        kinds  = {"seed": self._seed_source, "evaluation": self._evaluation_source, "scenario": self._scenario_source}

        if source.get("kind") not in kinds:
            raise ApiError(self.limits.bad_request_status, "source.kind must be one of seed, evaluation, scenario")

        return kinds[source["kind"]](source)

    def _parse_agents(self, body: Mapping[str, object]) -> list[dict[str, object]]:
        """Return the lane specs of a request body, checking that every model lane's checkpoint loads.

        Args:
            body : Request body containing an "agents" list.

        Returns:
            List of validated lane spec dictionaries.

        Raises:
            ApiError : An agent is unknown, a model lane lacks a valid run name, greedy is not a boolean or a lane is requested twice (400); the run is unknown or has no checkpoint (404); its checkpoint does not load (400).
        """
        specs = body.get("agents") or []
        if not specs:
            raise ApiError(self.limits.bad_request_status, "at least one agent is required")

        parsed: list[dict[str, object]] = []
        for spec in specs:
            agent = spec.get("agent")
            if agent not in self.agents.all:
                raise ApiError(self.limits.bad_request_status, f"unknown agent '{agent}'; expected one of {', '.join(self.agents.all)}")

            if agent != self.agents.model:
                parsed.append({"key": agent, "agent": agent, "run_name": None, "greedy": None})
                continue

            run_name = spec.get("run_name")
            greedy   = spec.get("greedy", True)
            if not isinstance(run_name, str) or not self.limits.run_name_pattern.match(run_name):
                raise ApiError(self.limits.bad_request_status, "agent 'model' needs the run_name of a run")
            if not isinstance(greedy, bool):
                raise ApiError(self.limits.bad_request_status, "greedy must be true or false")

            self.catalog.policy(run_name)
            parsed.append({"key": f"{self.agents.model}~{run_name}~{'greedy' if greedy else 'sampled'}", "agent": agent, "run_name": run_name, "greedy": greedy})

        keys = [spec["key"] for spec in parsed]
        if len(keys) != len(set(keys)):
            raise ApiError(self.limits.bad_request_status, "the same agent was requested twice")

        return parsed

    def _config(self, episode: Mapping[str, object]) -> Config:
        """Return the Config a lane of the recording is played under: the recording's env and reward with the console's services."""
        return Config(service=self.config.service, env=self._environment(episode["env"]), reward=RewardConfig(**episode["reward"]))

    def _environment(self, env: Mapping[str, object]) -> EnvironmentConfig:
        """Return the EnvironmentConfig of a JSON env block, its centre turned back into a tuple."""
        return EnvironmentConfig(**{**env, "center": tuple(env["center"])})

    def _trace(self, episode: Mapping[str, object], lane: Mapping[str, object]) -> dict[str, object]:
        """Record the lane's agent on the recording's scenario and return the trace."""
        policy   = self.catalog.policy(lane["run_name"]) if lane["agent"] == self.agents.model else None
        agent    = AgentRoster(policy, bool(lane["greedy"]) if lane["agent"] == self.agents.model else True).build(lane["agent"])
        recorder = EpisodeRecorder(self._config(episode), logger=self.logger)

        return recorder.record(agent, Scenario.from_dict(episode["scenario"]), episode["seed"])

    def _record(self, episode_id: str, key: str) -> None:
        """Record one queued lane on a pool thread, storing its trace and summary, or its error when recording fails."""
        with self.lock:
            episode = self.episodes[episode_id]
            lane    = episode["lanes"][key]
            if lane["status"] != self.statuses.queued:
                return

            lane["status"]  = self.statuses.running
            lane["started"] = time.time()
            self._persist(episode)

        try:
            trace   = self._trace(episode, lane)
            self.files.write(str(self._directory(episode_id) / f"{key}{self.storage.trace_extension}"), trace)
            outcome = {"status": self.statuses.finished, "summary": trace["summary"]}
        except Exception as error:
            self.logger.error(f"episode {episode_id} lane {key} failed: {error}")
            outcome = {"status": self.statuses.failed, "error": str(error).splitlines()[0][:self.limits.error_max_length] if str(error) else type(error).__name__, "traceback": traceback.format_exc()}

        with self.lock:
            lane.update(outcome)
            lane["elapsed_s"] = time.time() - lane["started"]
            self._persist(episode)

    def _report_failure(self, future: Future[None]) -> None:
        """Log an error that escaped a lane's own failure handling, such as a recording file that could not be written."""
        error = future.exception()
        if error is not None:
            self.logger.error(f"an episode lane crashed outside its recording: {error!r}")

    def _enqueue(self, episode: dict[str, object], specs: Sequence[Mapping[str, object]]) -> None:
        """Queue the lanes of the given specs, replacing earlier lanes of the same keys, and submit them to the pool."""
        with self.lock:
            for spec in specs:
                episode["lanes"][spec["key"]] = {"agent": spec["agent"], "run_name": spec["run_name"], "greedy": spec["greedy"], "status": self.statuses.queued, "started": None, "elapsed_s": 0.0, "error": None, "traceback": None, "summary": None}
            self._persist(episode)

        for spec in specs:
            self.pool.submit(self._record, episode["episode_id"], spec["key"]).add_done_callback(self._report_failure)

    def create(self, body: Mapping[str, object]) -> dict[str, object]:
        """Start a recording.

        Args:
            body : {"source": {"kind": "seed", "seed"} or {"kind": "evaluation", "run", "report_seed", "index"} or {"kind": "scenario", "scenario": assignment-scenario-v1 dict, "name", "seed"}, "agents": [{"agent", "run_name", "greedy"}]}; run_name and greedy only for the model.

        Returns:
            {"episode_id", "agent_keys"}; the lanes are queued on the pool.

        Raises:
            ApiError : The body is malformed or a checkpoint does not load (400), or it names an unknown run or report (404).
        """
        source, env, reward, seed, scenario = self._parse_source(body)
        specs                               = self._parse_agents(body)

        episode = {
            "episode_id" : uuid.uuid4().hex[:self.limits.id_hex_length],
            "created"    : time.time(),
            "source"     : source,
            "seed"       : seed,
            "env"        : {**env, "center": list(env["center"])},
            "reward"     : reward,
            "scenario"   : scenario.to_dict(),
            "lanes"      : {},
        }

        with self.lock:
            self.episodes[episode["episode_id"]] = episode

        self._enqueue(episode, specs)
        return {"episode_id": episode["episode_id"], "agent_keys": [spec["key"] for spec in specs]}

    def add_agents(self, episode_id: str, body: Mapping[str, object]) -> dict[str, object]:
        """Add lanes to a recording, or record finished lanes again; answers like `create`.

        Args:
            episode_id : Existing recording identifier.
            body       : Request body carrying an "agents" list.

        Returns:
            {"episode_id", "agent_keys"} for the newly queued lanes.

        Raises:
            ApiError : The episode is unknown (404), the agents are malformed (400), or a requested lane is still queued or recording (409).
        """
        episode = self._load(episode_id)
        specs   = self._parse_agents(body)

        with self.lock:
            busy = [spec["key"] for spec in specs if spec["key"] in episode["lanes"] and episode["lanes"][spec["key"]]["status"] in self.statuses.active]
        if busy:
            raise ApiError(self.limits.conflict_status, f"lane {busy[0]} is still recording")

        self._enqueue(episode, specs)
        return {"episode_id": episode_id, "agent_keys": [spec["key"] for spec in specs]}

    def _status(self, lanes: Mapping[str, Mapping[str, object]]) -> str:
        """Return a recording's overall status from its lanes: running while one is queued or running, failed or cancelled when all are, else finished."""
        statuses = [lane["status"] for lane in lanes.values()]

        if any(status in self.statuses.active for status in statuses):
            return self.statuses.running
        if statuses and all(status == self.statuses.failed for status in statuses):
            return self.statuses.failed
        if statuses and all(status == self.statuses.cancelled for status in statuses):
            return self.statuses.cancelled

        return self.statuses.finished

    def _lane_view(self, lane: Mapping[str, object]) -> dict[str, object]:
        """Return the public view of a lane, its elapsed time running while it records."""
        elapsed = time.time() - lane["started"] if lane["status"] == self.statuses.running else lane["elapsed_s"]
        return {key: lane[key] for key in self.statuses.lane_view_keys} | {"elapsed_s": elapsed}

    def status(self, episode_id: str) -> dict[str, object]:
        """Return the state of a recording.

        Args:
            episode_id : Recording identifier.

        Returns:
            {"episode_id", "created", "status", "source", "seed", "jobs", "vehicles", "lanes": {agent_key: {"agent", "run_name", "greedy", "status", "error", "traceback", "summary", "elapsed_s"}}}; a finished lane's summary is its trace summary.

        Raises:
            ApiError : The episode does not exist (404).
        """
        episode = self._load(episode_id)

        with self.lock:
            return {
                "episode_id" : episode["episode_id"],
                "created"    : episode["created"],
                "status"     : self._status(episode["lanes"]),
                "source"     : episode["source"],
                "seed"       : episode["seed"],
                "jobs"       : len(episode["scenario"]["jobs"]),
                "vehicles"   : len(episode["scenario"]["vehicles"]),
                "lanes"      : {key: self._lane_view(lane) for key, lane in episode["lanes"].items()},
            }

    def scenario(self, episode_id: str) -> dict[str, object]:
        """Return the scenario a recording plays, {"scenario": assignment-scenario-v1 dict, "source", "seed"}, so the Lab can open it.

        Args:
            episode_id : Recording identifier.

        Returns:
            Dictionary carrying the scenario, source metadata and seed.

        Raises:
            ApiError : The episode does not exist (404).
        """
        episode = self._load(episode_id)
        return {"scenario": episode["scenario"], "source": episode["source"], "seed": episode["seed"]}

    def list(self) -> list[dict[str, object]]:
        """Return the stored recordings, newest first, as {"episode_id", "created", "status", "source", "seed", "jobs", "vehicles", "lanes": {agent_key: {"agent", "run_name", "greedy", "status", "return"}}}."""
        if not self.paths.episodes_dir.is_dir():
            return []

        entries = []
        for directory in self.paths.episodes_dir.iterdir():
            if not (directory / self.storage.episode_filename).exists():
                continue

            status          = self.status(directory.name)
            status["lanes"] = {key: {"agent": lane["agent"], "run_name": lane["run_name"], "greedy": lane["greedy"], "status": lane["status"], "return": None if lane["summary"] is None else lane["summary"]["return"]} for key, lane in status["lanes"].items()}
            entries.append(status)

        entries.sort(key=lambda entry: entry["created"], reverse=True)
        return entries

    def cancel(self, episode_id: str) -> dict[str, bool]:
        """Cancel the queued lanes of a recording; a running lane finishes its episode.

        Args:
            episode_id : Recording identifier.

        Returns:
            {"ok": True}.

        Raises:
            ApiError : The episode does not exist (404).
        """
        episode = self._load(episode_id)

        with self.lock:
            for lane in episode["lanes"].values():
                if lane["status"] == self.statuses.queued:
                    lane["status"] = self.statuses.cancelled
            self._persist(episode)

        return {"ok": True}

    def trace_path(self, episode_id: str, agent_key: str) -> Path:
        """Return the trace file of a finished lane.

        Args:
            episode_id : Recording identifier.
            agent_key  : Lane agent key within the recording.

        Returns:
            Path to the lane's trace JSON file.

        Raises:
            ApiError : The episode or the lane is unknown (404), or the lane has not finished (409).
        """
        episode = self._load(episode_id)

        with self.lock:
            lane = episode["lanes"].get(agent_key)
            if lane is None:
                raise ApiError(self.limits.not_found_status, f"episode '{episode_id}' has no lane '{agent_key}'")
            if lane["status"] != self.statuses.finished:
                raise ApiError(self.limits.conflict_status, f"lane '{agent_key}' is {lane['status']}, not finished")

        return self._directory(episode_id) / f"{agent_key}{self.storage.trace_extension}"

    def _directory(self, episode_id: str) -> Path:
        """Return the directory of a recording."""
        return self.paths.episodes_dir / episode_id

    def _persist(self, episode: Mapping[str, object]) -> None:
        """Write the recording's state to episode.json, replacing the previous file atomically."""
        with self.lock:
            directory = self._directory(episode["episode_id"])
            directory.mkdir(parents=True, exist_ok=True)

            temporary = directory / self.storage.temp_filename
            temporary.write_text(json.dumps(episode))
            temporary.replace(directory / self.storage.episode_filename)

    def _load(self, episode_id: str) -> dict[str, object]:
        """Return a recording from memory, or from disk with every lane that was recording when the console stopped marked cancelled.

        Args:
            episode_id : Recording identifier.

        Returns:
            In-memory recording dictionary.

        Raises:
            ApiError : The episode does not exist (404).
        """
        with self.lock:
            if episode_id in self.episodes:
                return self.episodes[episode_id]

            path = self._directory(episode_id) / self.storage.episode_filename if episode_id.isalnum() else None
            if path is None or not path.exists():
                raise ApiError(self.limits.not_found_status, f"unknown episode '{episode_id}'")

            episode = json.loads(path.read_text())
            for lane in episode["lanes"].values():
                if lane["status"] in self.statuses.active:
                    lane["status"] = self.statuses.cancelled
                    lane["error"]  = "the console restarted while this lane was recording"

            self.episodes[episode_id] = episode
            return episode
