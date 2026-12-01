"""Command-line entry point that starts the routing console."""

import argparse
import faulthandler
import signal
import sys
from dataclasses import dataclass
from pathlib     import Path


def ensure_webui_paths() -> tuple[Path, Path]:
    """Places the repository root and webui directory on sys.path when absent and returns both paths."""
    webui_root = Path(__file__).resolve().parent
    repo_root  = webui_root.parent

    for entry in (str(repo_root), str(webui_root)):
        if entry not in sys.path:
            sys.path.insert(0, entry)

    return webui_root, repo_root


webui_root, repo_root = ensure_webui_paths()

from web_ui_server import WebUIServer


@dataclass(frozen=True)
class ServeDefaults:
    """Default CLI options for starting the routing console.

    Attributes:
        description : ArgumentParser description text.
        host        : Default interface the HTTP server binds to.
        port        : Default TCP port the HTTP server binds to.
    """

    description : str = "RL Vehicle Routing PPO web console"
    host        : str = "127.0.0.1"
    port        : int = 8766


class ServeEntry:
    """Parses the console command line and starts the web UI server.

    Attributes:
        defaults : ServeDefaults holding CLI default host, port and description.
        parser   : Argument parser holding the host, port, root and Overpass options.
    """

    def __init__(self, defaults: ServeDefaults | None = None) -> None:
        """Builds the argument parser."""
        self.defaults = defaults or ServeDefaults()
        self.parser   = argparse.ArgumentParser(description=self.defaults.description)
        self.parser.add_argument("--host", default=self.defaults.host)
        self.parser.add_argument("--port", type=int, default=self.defaults.port)
        self.parser.add_argument("--root", type=Path, default=None, help="project root the console operates on (jobs, logs, runs); defaults to the repository holding this file")
        self.parser.add_argument("--overpass", default=None, help="comma-separated Overpass interpreter URLs for building data; the built-in list when omitted")

    def run(self) -> None:
        """Parses the command line and serves the console until it is stopped.

        SIGUSR1 dumps every thread's stack to stderr, so a request that hangs can
        be located with ``kill -USR1 <pid>`` while the console keeps running.
        """
        faulthandler.register(signal.SIGUSR1, all_threads=True)

        args      = self.parser.parse_args()
        endpoints = [url.strip() for url in args.overpass.split(",") if url.strip()] if args.overpass else None

        WebUIServer(host=args.host, port=args.port, root=args.root, overpass_endpoints=endpoints).serve()


if __name__ == "__main__":
    ServeEntry().run()
