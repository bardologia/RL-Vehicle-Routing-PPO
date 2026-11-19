"""Read side of the assignment-v1 episode traces: the lanes of the console's recordings."""

from core.inference import TraceFile
from web_errors     import ApiError


class TraceStore:
    """Locates a trace and serves it exactly as the recorder wrote it.

    Every route keeps the encoded VROOM polyline in "geometry" (Google encoded polyline, precision 5, decoding to [lat, lon] pairs in driving order); a decoded path is about seven times larger, so the browser decodes it.

    Attributes:
        episodes : EpisodeService locating the lane traces of a recording.
        files    : TraceFile reading trace JSON and refusing other schemas.
    """

    def __init__(self, episodes):
        """Keep the lane trace locator."""
        self.episodes = episodes
        self.files    = TraceFile()

    def _read(self, path):
        """Read a trace file.

        Raises:
            ApiError : The file does not exist (404) or holds another schema (409).
        """
        if not path.exists():
            raise ApiError(404, f"no trace at {path.name}")

        try:
            return self.files.read(str(path))
        except ValueError as error:
            raise ApiError(409, str(error))

    def lane(self, episode_id, agent_key):
        """Return the trace of one finished lane of a recording.

        Raises:
            ApiError : The episode or lane is unknown (404), or the lane has not finished (409).
        """
        return self._read(self.episodes.trace_path(episode_id, agent_key))
