"""HTTP request/response plumbing and route dispatch shared by every sub-router.

Holds the per-request exchange object (query parsing, JSON body reading, typed
response senders), the route table with exact and wildcard entries, and the
SubRouter base class each console API section derives from.
"""

from __future__ import annotations

import json
import math
import mimetypes
from collections.abc import Callable, Mapping, Sequence
from dataclasses     import dataclass
from http.server     import BaseHTTPRequestHandler
from pathlib         import Path
from urllib.parse    import parse_qs, urlparse


@dataclass(frozen=True)
class HttpConfig:
    """MIME types, header names, cache policies and default HTTP status codes.

    Attributes:
        binary_types        : Content-Type prefixes stored as raw bytes rather than decoded as JSON.
        json_content_type   : MIME type for JSON responses.
        png_content_type    : MIME type for PNG image responses.
        binary_content_type : Fallback MIME type for binary downloads and unknown files.
        no_cache            : Cache-Control value disabling client caching.
        encoding            : Character encoding for JSON request and response bodies.
        ok_status           : Default HTTP status for successful replies.
        bad_request_status  : Default HTTP status for failed result replies.
        not_found_status    : HTTP status for missing resources.
    """

    binary_types        : tuple[str, ...] = ("video/", "image/", "application/octet-stream")
    json_content_type   : str             = "application/json"
    png_content_type    : str             = "image/png"
    binary_content_type : str             = "application/octet-stream"
    no_cache            : str             = "no-cache"
    encoding            : str             = "utf-8"
    ok_status           : int             = 200
    bad_request_status  : int             = 400
    not_found_status    : int             = 404


class HttpExchange:
    """One HTTP request together with the helpers used to answer it.

    Attributes:
        handler  : The BaseHTTPRequestHandler serving this request.
        method   : HTTP verb of the request.
        raw_path : Request path exactly as received, query string included.
        path     : Normalised path with the trailing slash stripped, used for routing.
        query    : Parsed query string as name to list-of-values.
        config   : HttpConfig holding MIME types, headers and default statuses.
        body     : Decoded JSON request body, empty until read_body runs.
        blob     : Raw bytes of a binary request body, empty for JSON requests.
        status   : HTTP status of the response once sent, 0 before that.
        error    : Error message carried by a JSON response, empty when there is none.
    """

    def __init__(
        self,
        handler  : BaseHTTPRequestHandler,
        method   : str,
        raw_path : str,
        path     : str,
        query    : dict[str, list[str]],
        config   : HttpConfig | None = None,
    ) -> None:
        """Stores the handler and the parsed request line for the response helpers."""
        self.handler  = handler
        self.method   = method
        self.raw_path = raw_path
        self.path     = path
        self.query    = query
        self.config   = config or HttpConfig()
        self.body     : dict[str, object] = {}
        self.blob     = b""
        self.status   = 0
        self.error    = ""

    @classmethod
    def of(cls, handler: BaseHTTPRequestHandler) -> HttpExchange:
        """Builds an exchange from a request handler by parsing its path and query."""
        parsed = urlparse(handler.path)
        return cls(handler, handler.command, parsed.path, parsed.path.rstrip("/") or "/", parse_qs(parsed.query))

    @classmethod
    def jsonsafe(cls, value: object) -> object:
        """Returns `value` with non-finite floats replaced by None, recursing into containers."""
        if isinstance(value, dict):
            return {key: cls.jsonsafe(child) for key, child in value.items()}
        if isinstance(value, list):
            return [cls.jsonsafe(child) for child in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    def text(self, name: str, default: str = "") -> str:
        """Returns the first value of query parameter `name`, or `default`."""
        return (self.query.get(name) or [default])[0]

    def texts(self, name: str) -> list[str]:
        """Returns every value of the repeated query parameter `name`."""
        return self.query.get(name) or []

    def integer(self, name: str, default: str = "0") -> int:
        """Returns query parameter `name` parsed as an integer."""
        return int(self.text(name, default))

    def number(self, name: str, default: str = "0") -> float:
        """Returns query parameter `name` parsed as a float."""
        return float(self.text(name, default))

    def optional_number(self, name: str) -> float | None:
        """Returns query parameter `name` as a float, or None when it is absent."""
        raw = self.text(name)
        return float(raw) if raw else None

    def header(self, name: str, default: str = "") -> str:
        """Returns request header `name`, or `default` when it is absent."""
        return self.handler.headers.get(name) or default

    def read_body(self) -> None:
        """Reads Content-Length bytes, keeping a binary content type as raw bytes and decoding anything else as a JSON object.

        Raises:
            ValueError : The body is not valid JSON, or decodes to something other than an object.
        """
        length = int(self.handler.headers.get("Content-Length", 0) or 0)
        if length <= 0:
            return

        data = self.handler.rfile.read(length)

        if self.header("Content-Type").startswith(self.config.binary_types):
            self.blob = data
            return

        body = json.loads(data.decode(self.config.encoding))
        if not isinstance(body, dict):
            raise ValueError("request body must be a JSON object")

        self.body = body

    def send_json(self, payload: Mapping[str, object], status: int | None = None) -> None:
        """Sends `payload` as a JSON response under `status`, recording status and error."""
        code = self.config.ok_status if status is None else status
        data = json.dumps(self.jsonsafe(dict(payload))).encode(self.config.encoding)

        self.status = code
        self.error  = str(payload.get("error", ""))

        self.handler.send_response(code)
        self.handler.send_header("Content-Type", self.config.json_content_type)
        self.handler.send_header("Content-Length", str(len(data)))
        self.handler.end_headers()
        self.handler.wfile.write(data)

    def send_result(self, result: Mapping[str, object], error: int | None = None) -> None:
        """Sends a result payload as 200 when its `ok` flag is set, `error` otherwise."""
        failure_code = self.config.bad_request_status if error is None else error
        self.send_json(result, self.config.ok_status if result.get("ok") else failure_code)

    def not_found(self) -> None:
        """Sends a 404 JSON response."""
        self.send_json({"error": "not found"}, self.config.not_found_status)

    def send_png(self, png: bytes | None, headers: Mapping[str, str] | None = None) -> None:
        """Sends PNG bytes uncached with optional extra headers, or 404 when the renderer produced nothing."""
        if png is None:
            self.not_found()
            return

        self.send_payload(self.config.png_content_type, png, self.config.no_cache, headers)

    def send_bytes(self, blob: bytes | None) -> None:
        """Sends a binary blob uncached, or 404 when the producer returned nothing."""
        if blob is None:
            self.not_found()
            return

        self.send_payload(self.config.binary_content_type, blob, self.config.no_cache)

    def send_file(self, target: Path, cache: str) -> None:
        """Sends the file at `target` with a guessed content type and `cache` header."""
        data = target.read_bytes()
        self.send_payload(mimetypes.guess_type(str(target))[0] or self.config.binary_content_type, data, cache)

    def send_payload(self, content_type: str, data: bytes, cache: str, headers: Mapping[str, str] | None = None) -> None:
        """Writes a 200 response carrying `data` under the given content type, cache policy and any extra headers."""
        self.status = self.config.ok_status

        self.handler.send_response(self.config.ok_status)
        self.handler.send_header("Content-Type", content_type)
        self.handler.send_header("Content-Length", str(len(data)))
        self.handler.send_header("Cache-Control", cache)
        for name, value in (headers or {}).items():
            self.handler.send_header(name, value)
        self.handler.end_headers()
        self.handler.wfile.write(data)


class RouteConflict(RuntimeError):
    """Raised when the same method and path are declared by two routes."""


class RouteTable:
    """Maps method and path to the action that answers the request.

    Attributes:
        exact     : Actions keyed by the exact (method, path) pair.
        wildcards : Prefix/suffix entries whose middle segment is passed to the action.
    """

    def __init__(self) -> None:
        """Creates an empty exact-route map and wildcard list."""
        self.exact     : dict[tuple[str, str], Callable[[HttpExchange], None]] = {}
        self.wildcards : list[tuple[str, str, str, Callable[[HttpExchange, str], None]]] = []

    def add(self, method: str, path: str, action: Callable[[HttpExchange], None]) -> None:
        """Registers an exact route.

        Args:
            method : HTTP verb the route answers.
            path   : Normalised request path.
            action : Callable taking the exchange.

        Raises:
            RouteConflict : If the same method and path are already registered.
        """
        if (method, path) in self.exact:
            raise RouteConflict(f"{method} {path} is declared twice")

        self.exact[(method, path)] = action

    def wildcard(self, method: str, prefix: str, suffix: str, action: Callable[[HttpExchange, str], None]) -> None:
        """Registers a route matching `prefix`<key>`suffix`, passing the key to the action.

        Args:
            method : HTTP verb the route answers.
            prefix : Required leading part of the path.
            suffix : Required trailing part of the path, possibly empty.
            action : Callable taking the exchange and the extracted key.

        Raises:
            RouteConflict : If the same method, prefix and suffix are already registered.
        """
        if any(entry[:3] == (method, prefix, suffix) for entry in self.wildcards):
            raise RouteConflict(f"{method} {prefix}*{suffix} is declared twice")

        self.wildcards.append((method, prefix, suffix, action))

    def action_for(self, method: str, path: str) -> tuple[Callable[[HttpExchange], None] | Callable[[HttpExchange, str], None] | None, str | None]:
        """Returns the matching action and wildcard key, or (None, None) when nothing matches."""
        action = self.exact.get((method, path))
        if action is not None:
            return action, None

        for candidate, prefix, suffix, wildcard_action in self.wildcards:
            if candidate != method or not path.startswith(prefix) or not path.endswith(suffix):
                continue

            return wildcard_action, path[len(prefix):len(path) - len(suffix)]

        return None, None

    def methods_for(self, path: str) -> set[str]:
        """Returns every HTTP verb some route of this table answers on `path`."""
        methods = {method for method, candidate in self.exact if candidate == path}

        for method, prefix, suffix, _ in self.wildcards:
            if path.startswith(prefix) and path.endswith(suffix) and len(path) >= len(prefix) + len(suffix):
                methods.add(method)

        return methods

    def dispatch(self, exchange: HttpExchange) -> bool:
        """Runs the action matching the exchange, returning whether one was found."""
        action, key = self.action_for(exchange.method, exchange.path)
        if action is None:
            return False

        if key is None:
            action(exchange)
        else:
            action(exchange, key)

        return True


class SubRouter:
    """Base class of every console API section, owning its own route table.

    Attributes:
        sections     : Path prefixes this router answers under after normalisation.
        raw_sections : Path prefixes handled from the unparsed request path, used for proxy-style passthrough routes.
        table        : Route table filled in by `declare`.
    """

    def __init__(self, sections: Sequence[str], raw_sections: Sequence[str] = ()) -> None:
        """Records the claimed path prefixes and builds the route table via `declare`."""
        self.sections     = tuple(sections)
        self.raw_sections = tuple(raw_sections)
        self.table        = RouteTable()

        self.declare(self.table)

    def declare(self, table: RouteTable) -> None:
        """Registers this router's routes on `table`.

        Args:
            table : Route table to populate.

        Raises:
            NotImplementedError : Always, unless a subclass overrides it.
        """
        raise NotImplementedError

    def claims_raw(self, raw_path: str) -> bool:
        """Returns whether the unparsed request path falls under a raw section."""
        return bool(self.raw_sections) and raw_path.startswith(self.raw_sections)

    def handle_raw(self, exchange: HttpExchange) -> None:
        """Answers a raw-section request.

        Args:
            exchange : Incoming HTTP exchange matching a raw section.

        Raises:
            NotImplementedError : Always, unless a subclass declaring raw sections overrides it.
        """
        raise NotImplementedError

    def handle(self, exchange: HttpExchange) -> bool:
        """Dispatches the exchange through this router's table, returning whether it matched."""
        return self.table.dispatch(exchange)

    def allows(self, path: str) -> set[str]:
        """Returns the HTTP verbs this router answers on `path`, used to tell a wrong method from a missing route."""
        return self.table.methods_for(path)
