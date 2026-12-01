"""Top-level HTTP request router for the web UI server.

Indexes the sub-routers by the URL section each one claims, refuses
cross-origin requests, gives raw-path proxies first refusal, answers a known
path asked with the wrong verb with 405, turns a service's ApiError into a
reply with its status, and converts any other unhandled exception into a 500.
"""

from __future__ import annotations

import traceback
from collections.abc import Sequence
from dataclasses     import dataclass
from http.server     import BaseHTTPRequestHandler
from urllib.parse    import urlparse

from routers.dispatch import HttpExchange, RouteConflict, SubRouter
from web_errors       import ApiError
from web_logger       import WebLogger


@dataclass(frozen=True)
class RouterConfig:
    """HTTP verbs, section parsing rules and status codes for top-level routing.

    Attributes:
        body_methods           : HTTP methods whose request bodies are read before dispatch.
        api_segment            : First path segment indicating a three-part `/api/<section>` prefix.
        api_section_depth      : Split slice depth for `/api/...` paths.
        default_section_depth  : Split slice depth for non-API paths.
        bad_request_status     : HTTP status for unreadable request bodies.
        forbidden_status       : HTTP status for cross-origin requests.
        method_not_allowed     : HTTP status when a route exists under another verb.
        internal_error_status  : HTTP status for unhandled exceptions.
        warning_status_floor   : Minimum HTTP status code logged as a warning.
    """

    body_methods          : tuple[str, ...] = ("POST", "PUT")
    api_segment           : str             = "api"
    api_section_depth     : int             = 3
    default_section_depth : int             = 2
    bad_request_status    : int             = 400
    forbidden_status      : int             = 403
    method_not_allowed    : int             = 405
    internal_error_status : int             = 500
    warning_status_floor  : int             = 400


class RequestRouter:
    """Dispatches HTTP exchanges to the sub-router that owns their URL section.

    Attributes:
        logger   : Console logger used for warnings and error reports.
        config   : RouterConfig holding verb, section and status constants.
        routers  : Sub-routers this router dispatches to.
        sections : Mapping from URL section prefix to its owning sub-router.
    """

    def __init__(self, logger: WebLogger, routers: Sequence[SubRouter], config: RouterConfig | None = None) -> None:
        """Stores the sub-routers and builds the section index.

        Args:
            logger  : Console logger for request warnings and router errors.
            routers : Sub-routers whose declared sections must not overlap.
            config  : Optional RouterConfig overriding HTTP routing constants.

        Raises:
            RouteConflict : If two sub-routers claim the same section.
        """
        self.logger   = logger
        self.config   = config or RouterConfig()
        self.routers  = list(routers)
        self.sections = self._index()

    def _index(self) -> dict[str, SubRouter]:
        """Returns the section-to-router index, rejecting duplicate section claims.

        Returns:
            Mapping from URL section prefix to its owning SubRouter.

        Raises:
            RouteConflict : If two sub-routers claim the same section.
        """
        index: dict[str, SubRouter] = {}

        for router in self.routers:
            for section in router.sections:
                owner = index.get(section)
                if owner is not None:
                    raise RouteConflict(f"section '{section}' is claimed by both {type(owner).__name__} and {type(router).__name__}")
                index[section] = router

        return index

    def _same_origin(self, exchange: HttpExchange) -> bool:
        """Returns whether the request has no Origin header or one matching the Host."""
        origin = exchange.header("Origin")
        if not origin:
            return True

        return urlparse(origin).netloc == exchange.header("Host")

    def _proxied(self, exchange: HttpExchange) -> bool:
        """Lets a raw-path claiming router handle the exchange, returning whether one did."""
        for router in self.routers:
            if router.claims_raw(exchange.raw_path):
                router.handle_raw(exchange)
                return True

        return False

    def _section_of(self, path: str) -> str:
        """Returns the routing section of a path: three components under /api, two otherwise."""
        parts = path.split("/")
        depth = self.config.api_section_depth if len(parts) > self.config.default_section_depth and parts[1] == self.config.api_segment else self.config.default_section_depth

        return "/".join(parts[:depth])

    def _dispatch(self, exchange: HttpExchange) -> None:
        """Reads any request body and hands the exchange to its section's router.

        Args:
            exchange : Parsed HTTP exchange to dispatch.

        Returns:
            None. Replies 400 when a body cannot be read as a JSON object, 405 when the owning router answers the path under another verb, and 404 when no router claims the section or the owning router has no such path.
        """
        if exchange.method in self.config.body_methods:
            try:
                exchange.read_body()
            except (ValueError, UnicodeDecodeError) as exc:
                exchange.send_json({"error": f"unreadable request body: {exc}"}, self.config.bad_request_status)
                return

        router = self.sections.get(self._section_of(exchange.path))
        if router is None:
            exchange.not_found()
            return

        if router.handle(exchange):
            return

        if router.allows(exchange.path):
            exchange.send_json({"error": "method not allowed"}, self.config.method_not_allowed)
            return

        exchange.not_found()

    def _report(self, exchange: HttpExchange) -> None:
        """Logs a warning for any exchange that finished with a status of 400 or above."""
        if exchange.status < self.config.warning_status_floor:
            return

        detail = f": {exchange.error}" if exchange.error else ""
        self.logger.warning(f"{exchange.method} {exchange.raw_path} -> {exchange.status}{detail}")

    def route(self, handler: BaseHTTPRequestHandler) -> None:
        """Routes one request end to end, from origin check to error reporting.

        Cross-origin requests get a 403, raw-path proxies take precedence over
        section dispatch, a service's ApiError is answered with its status, a
        dropped client connection is logged at muted level, and any other
        exception is logged and answered with a 500.

        Args:
            handler : The BaseHTTPRequestHandler serving this request.
        """
        exchange = HttpExchange.of(handler)

        try:
            if not self._same_origin(exchange):
                exchange.send_json({"error": "cross-origin request refused"}, self.config.forbidden_status)
            elif not self._proxied(exchange):
                self._dispatch(exchange)

            self._report(exchange)
        except (BrokenPipeError, ConnectionResetError) as exc:
            self.logger.muted(f"client disconnected on {exchange.method} {exchange.raw_path}: {type(exc).__name__}")
        except ApiError as exc:
            exchange.send_json({"error": exc.message}, exc.status)
            self._report(exchange)
        except Exception as exc:
            self.logger.error(f"router error on {exchange.method} {exchange.raw_path}:\n{traceback.format_exc()}")
            try:
                exchange.send_json({"error": str(exc)}, self.config.internal_error_status)
            except Exception as reply_exc:
                self.logger.error(f"could not deliver the 500 reply on {exchange.method} {exchange.raw_path}: {reply_exc}")
