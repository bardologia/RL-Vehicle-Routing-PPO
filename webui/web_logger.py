"""Coloured timestamped console logger for the web UI server."""

from __future__ import annotations

import logging
import sys
import threading
from collections     import deque
from collections.abc import Sequence
from datetime        import datetime

from tools.logger import logging_settings


class WebLogger:
    """Emits levelled, timestamped console lines with optional ANSI colour.

    Every line is also kept in a bounded in-memory ring so the browser can show
    the server's own log without access to the terminal it runs in.

    Attributes:
        name    : Logger name kept for identification by the owning component.
        enabled : Whether ANSI colour codes are emitted, true only on a TTY.
        ring    : Recent log records, oldest first, capped at the shared ring limit.
        lock    : Guards the ring against concurrent writers and readers.
    """

    def __init__(self, name: str = "webui") -> None:
        """Stores the logger name, configures stdout logging and enables colour only on a TTY.

        Args:
            name : Identifier of the component owning this logger.
        """
        self.name    = name
        self.enabled = sys.stdout.isatty()
        self.ring    = deque(maxlen=logging_settings.web_ring_limit)
        self.lock    = threading.Lock()

        self._handler = logging.StreamHandler(sys.stdout)
        self._handler.setFormatter(logging.Formatter("%(message)s"))

        self._logger           = logging.getLogger(f"webui.{name}.{id(self)}")
        self._logger.propagate = False
        self._logger.setLevel(logging.INFO)
        self._logger.addHandler(self._handler)

    def _emit(self, level: str, message: str) -> None:
        """Writes one timestamped line at the given level and records it in the ring.

        Args:
            level   : Level key selecting the colour, printed in the line prefix.
            message : Text appended after the prefix.
        """
        stamp = datetime.now().strftime(logging_settings.web_time_format)
        color = logging_settings.web_colors.get(level, "") if self.enabled else ""
        reset = logging_settings.web_reset if self.enabled else ""
        line  = f"{color}[{stamp}] {level:<5}{reset} {message}"

        with self.lock:
            self.ring.append({"time": stamp, "level": level, "message": message})
            self._handler.setStream(sys.stdout)
            self._logger.info(line)
            self._handler.flush()

    def recent(self, limit: int = logging_settings.web_recent_default) -> list[dict[str, str]]:
        """Returns the newest ring records, oldest first.

        Args:
            limit : Maximum number of records to return.

        Returns:
            Records with "time" (HH:MM:SS), "level" and "message" keys.
        """
        with self.lock:
            records = list(self.ring)
        return records[-max(1, limit):]

    def info(self, message: str) -> None:
        """Logs an informational message."""
        self._emit("INFO", message)

    def ok(self, message: str) -> None:
        """Logs a success message."""
        self._emit("OK", message)

    def warning(self, message: str) -> None:
        """Logs a warning message."""
        self._emit("WARN", message)

    def error(self, message: str) -> None:
        """Logs an error message."""
        self._emit("ERROR", message)

    def muted(self, message: str) -> None:
        """Logs a de-emphasised message."""
        self._emit("MUTED", message)

    def banner(self, title: str, lines: Sequence[str]) -> None:
        """Logs a titled banner followed by one info line per entry.

        Args:
            title : Banner heading placed between the rules.
            lines : Detail lines logged below the banner.
        """
        width = max([len(title)] + [len(item) for item in lines]) + 4
        bar   = "=" * width
        self._emit("OK", bar)
        self._emit("OK", f"  {title}")
        self._emit("OK", bar)
        for item in lines:
            self._emit("INFO", f"  {item}")
