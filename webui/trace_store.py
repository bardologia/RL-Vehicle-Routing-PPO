"""Read side of the assignment-v1 episode traces: the lanes of the console's recordings."""

from dataclasses import dataclass
from pathlib     import Path

from core.inference  import TraceFile
from episode_service import EpisodeService
from web_errors      import ApiError


@dataclass(frozen=True)
class TraceStoreConfig:
    """HTTP status codes raised when reading trace files.

    Attributes:
        not_found_status : HTTP status when the trace file is missing.
        conflict_status  : HTTP status when the trace schema is unsupported.
    """

    not_found_status : int = 404
    conflict_status  : int = 409


class TraceStore:
    """Locates a trace and serves it exactly as the recorder wrote it.

    Every route keeps the encoded VROOM polyline in "geometry" (Google encoded polyline, precision 5, decoding to [lat, lon] pairs in driving order); a decoded path is about seven times larger, so the browser decodes it.

    Attributes:
        episodes : EpisodeService locating the lane traces of a recording.
        config   : TraceStoreConfig holding error HTTP statuses.
        files    : TraceFile reading trace JSON and refusing other schemas.
    """

    def __init__(self, episodes: EpisodeService, config: TraceStoreConfig | None = None) -> None:
        """Keep the lane trace locator."""
        self.episodes = episodes
        self.config   = config or TraceStoreConfig()
        self.files    = TraceFile()

    def _read(self, path: Path) -> dict[str, object]:
        """Read a trace file.

        Args:
            path : Path to the trace JSON file.

        Returns:
            Parsed assignment-trace-v1 dictionary.

        Raises:
            ApiError : The file does not exist (404) or holds another schema (409).
        """
        if not path.exists():
            raise ApiError(self.config.not_found_status, f"no trace at {path.name}")

        try:
            return self.files.read(str(path))
        except ValueError as error:
            raise ApiError(self.config.conflict_status, str(error))

    def lane(self, episode_id: str, agent_key: str) -> dict[str, object]:
        """Return the trace of one finished lane of a recording.

        Args:
            episode_id : Recording identifier.
            agent_key  : Lane agent key within the recording.

        Returns:
            Parsed assignment-trace-v1 dictionary of the finished lane.

        Raises:
            ApiError : The episode or lane is unknown (404), or the lane has not finished (409).
        """
        return self._read(self.episodes.trace_path(episode_id, agent_key))
