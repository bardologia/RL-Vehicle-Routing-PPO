"""Interactive assignment-v1 recordings: agents played on one scenario each, as the lanes of a recording that the Episode and Lab views compare.

A recording resolves its source (a sampled seed, one scenario of an evaluation report, or a Lab scenario) to one scenario, then records every requested agent on it with `EpisodeRecorder`. Lanes run on a small thread pool, each on its own recorder, and requests return at once and poll for progress. Every recording is persisted under `episodes_dir/<episode_id>/`: `episode.json` with its source, scenario and lanes, and one trace JSON per finished lane.
"""

import json
import re
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses        import asdict

from configuration      import Config, EnvironmentConfig, RewardConfig
from core.inference     import AgentRoster, EpisodeRecorder, TraceFile
from core.shared        import ScenarioSampler, Scenario
from web_errors         import ApiError


class EpisodeService:
    """Records agents on the scenario of a recording and keeps every recording's state.

    A lane key is the agent name, or `model~<run>~greedy|sampled` for the policy of a run. A queued lane can be cancelled; a running lane finishes, which takes seconds since every step probes each vehicle with one VROOM solve.

    Attributes:
        paths    : ProjectPaths; recordings live under `episodes_dir/<episode_id>/`.
        config   : Base Config of the console; its service section serves every lane and its env and reward sections serve the seed and Lab sources.
        catalog  : CheckpointCatalog serving the restored policy of a run.
        runs     : RunBrowser serving the evaluation report of an evaluation source.
        logger   : Console logger receiving lane failures and VROOM warnings.
        files    : TraceFile writing the lane traces.
        episodes : Recordings in memory, keyed by episode id.
        lock     : Re-entrant lock guarding the recordings and their files.
        pool     : Thread pool recording the queued lanes.
    """

    AGENTS       = AgentRoster.NAMES
    WORKERS      = 4
    MAX_JOBS     = 40
    MAX_VEHICLES = 8
    MAX_SEED     = 2 ** 31 - 1
    MAX_NAME     = 64
    ACTIVE       = ("queued", "running")
    RUN_NAME     = re.compile(r"^[A-Za-z0-9_.\-]{1,96}$")

    def __init__(self, paths, config, catalog, runs, logger):
        """Keep the services and start the lane pool."""
        self.paths    = paths
        self.config   = config
        self.catalog  = catalog
        self.runs     = runs
        self.logger   = logger
        self.files    = TraceFile()
        self.episodes = {}
        self.lock     = threading.RLock()
        self.pool     = ThreadPoolExecutor(max_workers=self.WORKERS, thread_name_prefix="episode-lane")

    def _int(self, value, name, low, high):
        """Return an integer field of a request body.

        Raises:
            ApiError : The value is not an integer inside [low, high] (400).
        """
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ApiError(400, f"{name} must be an integer between {low} and {high}")

        return value

    def _seed_source(self, source):
        """Return the public source, env, reward, episode seed and scenario of a sampled seed under the console's env."""
        seed     = self._int(source.get("seed"), "source.seed", 0, self.MAX_SEED)
        env      = asdict(self.config.env)
        scenario = ScenarioSampler(self.config.env).sample(seed)

        return {"kind": "seed", "seed": seed}, env, asdict(self.config.reward), seed, scenario

    def _evaluation_source(self, source):
        """Return the public source, env, reward, episode seed and scenario of one scenario of an evaluation report, under the report's env and reward."""
        run    = str(source.get("run", ""))
        report = self._int(source.get("report_seed"), "source.report_seed", 0, self.MAX_SEED)
        meta   = self.runs.report(run, report)["meta"]
        index  = self._int(source.get("index"), "source.index", 0, meta["episodes"] - 1)
        seed   = meta["seed"] + index
        env    = self._environment(meta["env"])

        return {"kind": "evaluation", "run": run, "report_seed": report, "index": index, "seed": seed}, asdict(env), meta["reward"], seed, ScenarioSampler(env).sample(seed)

    def _scenario_source(self, source):
        """Return the public source, env, reward, episode seed and scenario of a Lab scenario.

        Raises:
            ApiError : The scenario is malformed, empty or larger than MAX_JOBS jobs or MAX_VEHICLES vehicles, or the name is not a short string (400).
        """
        try:
            scenario = Scenario.from_dict(source["scenario"])
        except (KeyError, TypeError, ValueError, IndexError) as error:
            raise ApiError(400, f"malformed scenario: {error!r}")

        if not 1 <= len(scenario.jobs) <= self.MAX_JOBS or not 1 <= len(scenario.vehicles) <= self.MAX_VEHICLES:
            raise ApiError(400, f"a Lab scenario needs 1 to {self.MAX_JOBS} jobs and 1 to {self.MAX_VEHICLES} vehicles, got {len(scenario.jobs)} and {len(scenario.vehicles)}")

        name = source.get("name")
        if name is not None and (not isinstance(name, str) or len(name) > self.MAX_NAME):
            raise ApiError(400, f"source.name must be a string of at most {self.MAX_NAME} characters")

        seed = self._int(source.get("seed", 0), "source.seed", 0, self.MAX_SEED)
        return {"kind": "scenario", "name": name, "seed": seed}, asdict(self.config.env), asdict(self.config.reward), seed, scenario

    def _parse_source(self, body):
        """Return the public source, env, reward, episode seed and scenario of a request body.

        Raises:
            ApiError : The source kind is unknown or its fields are malformed (400), or it names an unknown run or report (404).
        """
        source = body.get("source") or {}
        kinds  = {"seed": self._seed_source, "evaluation": self._evaluation_source, "scenario": self._scenario_source}

        if source.get("kind") not in kinds:
            raise ApiError(400, "source.kind must be one of seed, evaluation, scenario")

        return kinds[source["kind"]](source)

    def _parse_agents(self, body):
        """Return the lane specs of a request body, checking that every model lane's checkpoint loads.

        Raises:
            ApiError : An agent is unknown, a model lane lacks a valid run name, greedy is not a boolean or a lane is requested twice (400); the run is unknown or has no checkpoint (404); its checkpoint does not load (400).
        """
        specs = body.get("agents") or []
        if not specs:
            raise ApiError(400, "at least one agent is required")

        parsed = []
        for spec in specs:
            agent = spec.get("agent")
            if agent not in self.AGENTS:
                raise ApiError(400, f"unknown agent '{agent}'; expected one of {', '.join(self.AGENTS)}")

            if agent != "model":
                parsed.append({"key": agent, "agent": agent, "run_name": None, "greedy": None})
                continue

            run_name = spec.get("run_name")
            greedy   = spec.get("greedy", True)
            if not isinstance(run_name, str) or not self.RUN_NAME.match(run_name):
                raise ApiError(400, "agent 'model' needs the run_name of a run")
            if not isinstance(greedy, bool):
                raise ApiError(400, "greedy must be true or false")

            self.catalog.policy(run_name)
            parsed.append({"key": f"model~{run_name}~{'greedy' if greedy else 'sampled'}", "agent": agent, "run_name": run_name, "greedy": greedy})

        keys = [spec["key"] for spec in parsed]
        if len(keys) != len(set(keys)):
            raise ApiError(400, "the same agent was requested twice")

        return parsed

    def _environment(self, env):
        """Return the EnvironmentConfig of a JSON env block, its centre turned back into a tuple."""
        return EnvironmentConfig(**{**env, "center": tuple(env["center"])})

    def _directory(self, episode_id):
        """Return the directory of a recording."""
        return self.paths.episodes_dir / episode_id

    def _persist(self, episode):
        """Write the recording's state to episode.json, replacing the previous file atomically."""
        with self.lock:
            directory = self._directory(episode["episode_id"])
            directory.mkdir(parents=True, exist_ok=True)

            temporary = directory / "episode.json.tmp"
            temporary.write_text(json.dumps(episode))
            temporary.replace(directory / "episode.json")

    def _load(self, episode_id):
        """Return a recording from memory, or from disk with every lane that was recording when the console stopped marked cancelled.

        Raises:
            ApiError : The episode does not exist (404).
        """
        with self.lock:
            if episode_id in self.episodes:
                return self.episodes[episode_id]

            path = self._directory(episode_id) / "episode.json" if episode_id.isalnum() else None
            if path is None or not path.exists():
                raise ApiError(404, f"unknown episode '{episode_id}'")

            episode = json.loads(path.read_text())
            for lane in episode["lanes"].values():
                if lane["status"] in self.ACTIVE:
                    lane["status"] = "cancelled"
                    lane["error"]  = "the console restarted while this lane was recording"

            self.episodes[episode_id] = episode
            return episode

    def _config(self, episode):
        """Return the Config a lane of the recording is played under: the recording's env and reward with the console's services."""
        return Config(service=self.config.service, env=self._environment(episode["env"]), reward=RewardConfig(**episode["reward"]))

    def _trace(self, episode, lane):
        """Record the lane's agent on the recording's scenario and return the trace."""
        policy   = self.catalog.policy(lane["run_name"]) if lane["agent"] == "model" else None
        agent    = AgentRoster(policy, bool(lane["greedy"]) if lane["agent"] == "model" else True).build(lane["agent"])
        recorder = EpisodeRecorder(self._config(episode), logger=self.logger)

        return recorder.record(agent, Scenario.from_dict(episode["scenario"]), episode["seed"])

    def _record(self, episode_id, key):
        """Record one queued lane on a pool thread, storing its trace and summary, or its error when recording fails."""
        with self.lock:
            episode = self.episodes[episode_id]
            lane    = episode["lanes"][key]
            if lane["status"] != "queued":
                return

            lane["status"]  = "running"
            lane["started"] = time.time()
            self._persist(episode)

        try:
            trace   = self._trace(episode, lane)
            self.files.write(str(self._directory(episode_id) / f"{key}.json"), trace)
            outcome = {"status": "finished", "summary": trace["summary"]}
        except Exception as error:
            self.logger.error(f"episode {episode_id} lane {key} failed: {error}")
            outcome = {"status": "failed", "error": str(error).splitlines()[0][:300] if str(error) else type(error).__name__, "traceback": traceback.format_exc()}

        with self.lock:
            lane.update(outcome)
            lane["elapsed_s"] = time.time() - lane["started"]
            self._persist(episode)

    def _report_failure(self, future):
        """Log an error that escaped a lane's own failure handling, such as a recording file that could not be written."""
        error = future.exception()
        if error is not None:
            self.logger.error(f"an episode lane crashed outside its recording: {error!r}")

    def _enqueue(self, episode, specs):
        """Queue the lanes of the given specs, replacing earlier lanes of the same keys, and submit them to the pool."""
        with self.lock:
            for spec in specs:
                episode["lanes"][spec["key"]] = {"agent": spec["agent"], "run_name": spec["run_name"], "greedy": spec["greedy"], "status": "queued", "started": None, "elapsed_s": 0.0, "error": None, "traceback": None, "summary": None}
            self._persist(episode)

        for spec in specs:
            self.pool.submit(self._record, episode["episode_id"], spec["key"]).add_done_callback(self._report_failure)

    def create(self, body):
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
            "episode_id" : uuid.uuid4().hex[:12],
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

    def add_agents(self, episode_id, body):
        """Add lanes to a recording, or record finished lanes again; answers like `create`.

        Raises:
            ApiError : The episode is unknown (404), the agents are malformed (400), or a requested lane is still queued or recording (409).
        """
        episode = self._load(episode_id)
        specs   = self._parse_agents(body)

        with self.lock:
            busy = [spec["key"] for spec in specs if spec["key"] in episode["lanes"] and episode["lanes"][spec["key"]]["status"] in self.ACTIVE]
        if busy:
            raise ApiError(409, f"lane {busy[0]} is still recording")

        self._enqueue(episode, specs)
        return {"episode_id": episode_id, "agent_keys": [spec["key"] for spec in specs]}

    def _status(self, lanes):
        """Return a recording's overall status from its lanes: running while one is queued or running, failed or cancelled when all are, else finished."""
        statuses = [lane["status"] for lane in lanes.values()]

        if any(status in self.ACTIVE for status in statuses):
            return "running"
        if statuses and all(status == "failed" for status in statuses):
            return "failed"
        if statuses and all(status == "cancelled" for status in statuses):
            return "cancelled"

        return "finished"

    def _lane_view(self, lane):
        """Return the public view of a lane, its elapsed time running while it records."""
        elapsed = time.time() - lane["started"] if lane["status"] == "running" else lane["elapsed_s"]
        return {key: lane[key] for key in ("agent", "run_name", "greedy", "status", "error", "traceback", "summary")} | {"elapsed_s": elapsed}

    def status(self, episode_id):
        """Return the state of a recording.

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

    def scenario(self, episode_id):
        """Return the scenario a recording plays, {"scenario": assignment-scenario-v1 dict, "source", "seed"}, so the Lab can open it.

        Raises:
            ApiError : The episode does not exist (404).
        """
        episode = self._load(episode_id)
        return {"scenario": episode["scenario"], "source": episode["source"], "seed": episode["seed"]}

    def list(self):
        """Return the stored recordings, newest first, as {"episode_id", "created", "status", "source", "seed", "jobs", "vehicles", "lanes": {agent_key: {"agent", "run_name", "greedy", "status", "return"}}}."""
        if not self.paths.episodes_dir.is_dir():
            return []

        entries = []
        for directory in self.paths.episodes_dir.iterdir():
            if not (directory / "episode.json").exists():
                continue

            status          = self.status(directory.name)
            status["lanes"] = {key: {"agent": lane["agent"], "run_name": lane["run_name"], "greedy": lane["greedy"], "status": lane["status"], "return": None if lane["summary"] is None else lane["summary"]["return"]} for key, lane in status["lanes"].items()}
            entries.append(status)

        entries.sort(key=lambda entry: entry["created"], reverse=True)
        return entries

    def cancel(self, episode_id):
        """Cancel the queued lanes of a recording; a running lane finishes its episode.

        Raises:
            ApiError : The episode does not exist (404).
        """
        episode = self._load(episode_id)

        with self.lock:
            for lane in episode["lanes"].values():
                if lane["status"] == "queued":
                    lane["status"] = "cancelled"
            self._persist(episode)

        return {"ok": True}

    def trace_path(self, episode_id, agent_key):
        """Return the trace file of a finished lane.

        Raises:
            ApiError : The episode or the lane is unknown (404), or the lane has not finished (409).
        """
        episode = self._load(episode_id)

        with self.lock:
            lane = episode["lanes"].get(agent_key)
            if lane is None:
                raise ApiError(404, f"episode '{episode_id}' has no lane '{agent_key}'")
            if lane["status"] != "finished":
                raise ApiError(409, f"lane '{agent_key}' is {lane['status']}, not finished")

        return self._directory(episode_id) / f"{agent_key}.json"
