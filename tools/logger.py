"""Structured Rich console and file logger shared across training, evaluation and web UI components."""

import logging
import os
import pstats
from collections.abc import Callable, Mapping
from dataclasses     import dataclass, field
from datetime        import datetime
from pathlib         import Path

from rich.console import Console
from rich.logging import RichHandler
from rich.rule    import Rule
from rich.table   import Table
from rich.text    import Text
from rich.theme   import Theme


@dataclass(frozen=True)
class LoggingSettings:
    """Shared logging levels, formats, themes, ANSI colours and ring limits.

    Attributes:
        levels              : Mapping from level names to standard `logging` integers.
        default_level       : Fallback level name when an unrecognised level is requested.
        console_time_format : Timestamp format rendered by the Rich console handler.
        file_format         : Record format written to file logs.
        file_date_format    : Timestamp format used in file logs and profiler reports.
        web_time_format     : Short timestamp format used by the web UI logger.
        log_extension       : Filename suffix appended to file logs.
        encoding            : Character encoding used for log and profiler files.
        rich_theme          : Style table passed to the shared Rich console.
        web_colors          : ANSI colour codes keyed by web UI log level.
        web_reset           : ANSI escape code resetting terminal colour.
        web_ring_limit      : Maximum number of records kept in the web UI log ring.
        web_recent_default  : Default number of recent records returned by the web UI logger.
        profiler_columns    : Column headings for Markdown profiler reports.
        profiler_heading    : Top heading line written to Markdown profiler reports.
        seconds_per_hour    : Seconds in one hour for elapsed duration formatting.
        seconds_per_minute  : Seconds in one minute for elapsed duration formatting.
    """

    levels              : dict[str, int]  = field(default_factory=lambda: {"DEBUG": logging.DEBUG, "INFO": logging.INFO, "WARNING": logging.WARNING, "ERROR": logging.ERROR, "CRITICAL": logging.CRITICAL})
    default_level       : str             = "INFO"
    console_time_format : str             = "[%H:%M:%S]"
    file_format         : str             = "[%(asctime)s] [%(levelname)s] %(message)s"
    file_date_format    : str             = "%Y-%m-%d %H:%M:%S"
    web_time_format     : str             = "%H:%M:%S"
    log_extension       : str             = ".log"
    encoding            : str             = "utf-8"
    rich_theme          : dict[str, str]  = field(default_factory=lambda: {
        "section"                : "bold cyan",
        "subsection"             : "white",
        "key"                    : "bold magenta",
        "value"                  : "bright_white",
        "logging.level.debug"    : "white",
        "logging.level.info"     : "white",
        "logging.level.warning"  : "bold yellow",
        "logging.level.error"    : "bold red",
        "logging.level.critical" : "bold red",
    })
    web_colors          : dict[str, str]  = field(default_factory=lambda: {
        "INFO"  : "\033[36m",
        "OK"    : "\033[32m",
        "WARN"  : "\033[33m",
        "ERROR" : "\033[31m",
        "MUTED" : "\033[90m",
    })
    web_reset           : str             = "\033[0m"
    web_ring_limit      : int             = 400
    web_recent_default  : int             = 200
    profiler_columns    : tuple[str, ...] = ("Function", "Calls", "Total Time (s)", "Per Call (s)", "Cumulative Time (s)", "Cumulative Per Call (s)", "Location")
    profiler_heading    : str             = "# Profiler Results\n"
    seconds_per_hour    : int             = 3600
    seconds_per_minute  : int             = 60


logging_settings = LoggingSettings()
_console         : Console | None = None


def get_console() -> Console:
    """Returns the lazily created singleton Rich console configured with the shared theme."""
    global _console
    if _console is None:
        _console = Console(theme=Theme(logging_settings.rich_theme), highlight=False, soft_wrap=False)
    return _console


class Logger:
    """Writes levelled log records, section banners and key-value tables to Rich console and an optional log file.

    Attributes:
        log_dir    : Optional directory receiving `<name>.log`.
        name       : Logger identifier used for the stdlib logger and log filename.
        start_time : Timestamp recorded when the logger is instantiated.
        console    : Shared Rich console instance.
        logger     : Underlying stdlib `logging.Logger`.
    """

    def __init__(self, log_dir: str | None = None, name: str = "experiment", level: str = logging_settings.default_level, append: bool = False) -> None:
        """Initializes console and optional file handlers for the named logger.

        Args:
            log_dir : Optional directory for persisting `<name>.log`.
            name    : Logger name and base filename.
            level   : Minimum severity name (DEBUG, INFO, WARNING, ERROR, CRITICAL).
            append  : Whether to append to an existing log file instead of truncating it.
        """
        self.log_dir       : str | None                  = log_dir
        self.name          : str                         = name
        self.start_time    : datetime                    = datetime.now()
        self.console       : Console                     = get_console()
        self.logger        : logging.Logger              = logging.getLogger(name)
        self._file_handler : logging.FileHandler | None  = None

        self.logger.propagate = False
        self._clear_handlers()

        log_level = logging_settings.levels.get(str(level).upper(), logging.INFO)
        self.logger.setLevel(log_level)
        self._attach_console_handler(log_level)

        if log_dir:
            self._attach_file_handler(log_dir, log_level, append)

    def _clear_handlers(self) -> None:
        """Closes and detaches any existing handlers on the underlying stdlib logger."""
        for handler in list(self.logger.handlers):
            handler.close()
            self.logger.removeHandler(handler)

    def _attach_console_handler(self, log_level: int) -> None:
        """Attaches a configured Rich console handler at the given level."""
        rich_handler = RichHandler(
            console         = self.console,
            level           = log_level,
            show_time       = True,
            show_level      = False,
            show_path       = False,
            markup          = False,
            rich_tracebacks = True,
            log_time_format = logging_settings.console_time_format,
        )
        self.logger.addHandler(rich_handler)

    def _attach_file_handler(self, log_dir: str, log_level: int, append: bool) -> None:
        """Creates the log directory and attaches a UTF-8 file handler."""
        os.makedirs(log_dir, exist_ok=True)
        file_formatter = logging.Formatter(logging_settings.file_format, datefmt=logging_settings.file_date_format)
        log_path       = os.path.join(log_dir, f"{self.name}{logging_settings.log_extension}")
        file_handler   = logging.FileHandler(log_path, mode="a" if append else "w", encoding=logging_settings.encoding)
        file_handler.setFormatter(file_formatter)
        file_handler.setLevel(log_level)
        self.logger.addHandler(file_handler)
        self._file_handler = file_handler

    def section(self, title: str) -> None:
        """Prints an uppercase horizontal section rule and mirrors it to the file log."""
        text = str(title).upper()
        self.console.print()
        self.console.print(Rule(Text(text, style="section"), style="cyan"))
        self._to_file(f">>> {text}")

    def subsection(self, title: str) -> None:
        """Prints a subsection heading and mirrors it to the file log."""
        self.console.print(f"  [cyan]>[/cyan] {title}", style="bold white", markup=True)
        self._to_file(f"  > {title}")

    def kv_table(self, data: Mapping[str, object], title: str | None = None) -> None:
        """Renders a two-column key/value table to the console and mirrors it to the file log.

        Args:
            data  : Mapping of field labels to display values.
            title : Optional table heading.
        """
        table = Table(title=title, show_header=True, header_style="bold cyan", expand=False)
        table.add_column("Field", style="key", no_wrap=True)
        table.add_column("Value", style="value")
        for key, value in data.items():
            table.add_row(str(key), str(value))
        self.console.print(table)
        self._to_file(f"{title or 'table'}: " + ", ".join(f"{k}={v}" for k, v in data.items()))

    def _to_file(self, message: str) -> None:
        """Writes one plain-text line directly to the file handler when file logging is active."""
        if self._file_handler is not None:
            self._file_handler.handle(self.logger.makeRecord(self.name, logging.INFO, "", 0, message, None, None))

    def debug(self, message: str) -> None:
        """Emits a DEBUG log message."""
        self.logger.debug(message)

    def info(self, message: str) -> None:
        """Emits an INFO log message."""
        self.logger.info(message)

    def warning(self, message: str) -> None:
        """Emits a WARNING log message."""
        self.logger.warning(message)

    def error(self, message: str) -> None:
        """Emits an ERROR log message."""
        self.logger.error(message)

    def critical(self, message: str) -> None:
        """Emits a CRITICAL log message."""
        self.logger.critical(message)

    def save_profiler_results(self, stats: pstats.Stats, output: str) -> str:
        """Formats `pstats.Stats` sorted by cumulative time as a Markdown table and writes it to `output`.

        Args:
            stats  : Profiler statistics object collected from `cProfile`.
            output : Destination Markdown file path.

        Returns:
            The output file path that was written.
        """
        ordered   = sorted(stats.stats.items(), key=lambda item: item[1][3], reverse=True)
        col_names = list(logging_settings.profiler_columns)

        rows: list[list[str]] = []
        for func, (_, nc, tt, ct, _) in ordered:
            filename, lineno, func_name = func
            per_call_total              = tt / nc if nc else 0.0
            per_call_cum                = ct / nc if nc else 0.0
            rows.append([func_name, str(nc), f"{tt:.6f}", f"{per_call_total:.6f}", f"{ct:.6f}", f"{per_call_cum:.6f}", f"{filename}:{lineno}"])

        widths = [max([len(col_names[index])] + [len(row[index]) for row in rows]) for index in range(len(col_names))]

        def fmt_row(cells: list[str]) -> str:
            """Formats one padded Markdown table row."""
            return "| " + " | ".join(f"{cell:<{width}}" for cell, width in zip(cells, widths)) + " |"

        sep   = "| " + " | ".join("-" * width for width in widths) + " |"
        stamp = datetime.now().strftime(logging_settings.file_date_format)
        lines = [logging_settings.profiler_heading, f"Generated: {stamp}\n", fmt_row(col_names), sep]
        lines.extend(fmt_row(row) for row in rows)

        Path(output).write_text("\n".join(lines) + "\n", encoding=logging_settings.encoding)
        self.info(f"Full profiler results saved to: {output}")

        return output

    def close(self) -> None:
        """Logs the total elapsed duration and closes all attached handlers."""
        elapsed          = datetime.now() - self.start_time
        hours, remainder = divmod(int(elapsed.total_seconds()), logging_settings.seconds_per_hour)
        minutes, seconds = divmod(remainder, logging_settings.seconds_per_minute)

        self.logger.info(f"[End] Duration: {hours:02d}:{minutes:02d}:{seconds:02d}")
        self._clear_handlers()
        self._file_handler = None


class NullLogger:
    """No-op logger stand-in whose attributes resolve to silent callables."""

    def __getattr__(self, name: str) -> Callable[..., None]:
        """Returns a silent callable for any requested logging method."""
        return lambda *args, **kwargs: None
