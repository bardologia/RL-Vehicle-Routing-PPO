"""Routes serving the console page and its static assets."""

from __future__ import annotations

from dataclasses  import dataclass
from urllib.parse import unquote

from project_paths    import ProjectPaths
from routers.dispatch import HttpExchange, RouteTable, SubRouter


@dataclass(frozen=True)
class StaticRouteConfig:
    """Default document, cache policy and forbidden status for static asset serving.

    Attributes:
        index_filename   : Root HTML document served on `/`.
        cache_control    : Cache-Control header value sent on static assets.
        forbidden_status : HTTP status code raised when a requested path escapes the static root.
    """

    index_filename   : str = "index.html"
    cache_control    : str = "no-cache"
    forbidden_status : int = 403


class StaticRouter(SubRouter):
    """Serves the console page and its static assets under a path guard.

    Attributes:
        paths  : Project paths providing the static asset directory.
        config : StaticRouteConfig holding index filename, cache policy and status codes.
    """

    def __init__(self, paths: ProjectPaths, config: StaticRouteConfig | None = None) -> None:
        """Stores the project paths, then declares the routes."""
        self.paths  = paths
        self.config = config or StaticRouteConfig()

        super().__init__(("/", "/static"))

    def declare(self, table: RouteTable) -> None:
        """Registers the index and static asset routes."""
        table.add("GET", "/", self.index)
        table.wildcard("GET", "/static/", "", self.asset)

    def index(self, exchange: HttpExchange) -> None:
        """Serves the console index page."""
        self.serve(exchange, self.config.index_filename)

    def asset(self, exchange: HttpExchange, relative: str) -> None:
        """Serves the static asset addressed by the wildcard path segment."""
        self.serve(exchange, relative)

    def serve(self, exchange: HttpExchange, relative: str) -> None:
        """Serves a file from the static directory.

        Args:
            exchange : Request being answered.
            relative : Percent-encoded path of the asset relative to the static directory.

        Returns:
            None. Answers 403 when the resolved path escapes the static directory and
            404 when no such file exists.
        """
        target = (self.paths.static_dir / unquote(relative)).resolve()

        if not target.is_relative_to(self.paths.static_dir.resolve()):
            exchange.send_json({"error": "forbidden"}, self.config.forbidden_status)
            return

        if not target.is_file():
            exchange.not_found()
            return

        exchange.send_file(target, self.config.cache_control)
