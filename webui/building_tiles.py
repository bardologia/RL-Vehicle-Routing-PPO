"""Building footprints for the map, read from Overpass once per block of tiles and cached on disk as GeoJSON."""

import json
import math
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses     import dataclass, field
from pathlib         import Path

import requests

from web_errors import ApiError


@dataclass(frozen=True)
class OverpassConfig:
    """Network settings for fetching building geometry from Overpass interpreters.

    Attributes:
        endpoints          : Overpass interpreter URLs tried in order.
        timeout_s          : HTTP request and Overpass query timeout in seconds.
        retry_after_s      : Cooldown window in seconds after a failed block fetch.
        user_agent         : User-Agent header sent with Overpass requests.
        ok_status          : HTTP status code indicating a successful Overpass reply.
        unavailable_status : HTTP status code raised when no endpoint succeeds.
    """

    endpoints          : tuple[str, ...] = ("https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter")
    timeout_s          : int             = 90
    retry_after_s      : int             = 60
    user_agent         : str             = "routing-console/1.0"
    ok_status          : int             = 200
    unavailable_status : int             = 503


@dataclass(frozen=True)
class TileGridConfig:
    """Slippy-tile zoom levels and cache file layout for building GeoJSON tiles.

    Attributes:
        zoom               : Served tile zoom level.
        parent_zoom        : Zoom level of the parent block fetched in one query.
        tile_extension     : File extension of cached GeoJSON tile files.
        temp_suffix        : Suffix appended to temporary files during atomic writes.
        tile_glob          : Glob pattern counting cached tiles under the zoom directory.
        bad_request_status : HTTP status code raised for unsupported zoom or out-of-range coordinates.
        lon_half_span      : Half-span of longitude in degrees.
        lon_full_span      : Full span of longitude in degrees.
    """

    zoom               : int   = 16
    parent_zoom        : int   = 14
    tile_extension     : str   = ".json"
    temp_suffix        : str   = ".tmp"
    tile_glob          : str   = "*/*.json"
    bad_request_status : int   = 400
    lon_half_span      : float = 180.0
    lon_full_span      : float = 360.0


@dataclass(frozen=True)
class BuildingGeometryConfig:
    """Height defaults and polygon ring thresholds for building features.

    Attributes:
        level_height_m     : Assumed height in metres per building storey.
        default_height_m   : Fallback height in metres when height and levels are absent.
        min_open_points    : Minimum coordinate count before closing a polygon ring.
        min_closed_points  : Minimum coordinate count required for a valid closed GeoJSON ring.
        number_pattern     : Compiled regex extracting a leading numeric value from OSM tags.
    """

    level_height_m    : float           = 3.2
    default_height_m  : float           = 8.0
    min_open_points   : int             = 3
    min_closed_points : int             = 4
    number_pattern    : re.Pattern[str] = field(default_factory=lambda: re.compile(r"^\s*(-?\d+(?:\.\d+)?)"))


class BuildingTiles:
    """Serves zoom-16 GeoJSON tiles of building polygons with heights.

    A cache miss fetches the whole parent zoom-14 tile in one Overpass query, splits the buildings by centroid into its sixteen zoom-16 tiles and writes all of them, so a block costs one request.

    Attributes:
        directory : Cache directory; tiles are stored as `16/<x>/<y>.json`.
        endpoints : Overpass interpreter URLs, tried in order.
        session   : Object with a `post(url, data=..., headers=..., timeout=...)` method; `requests` by default.
        clock     : Callable returning the time in epoch seconds; `time.time` by default.
        overpass  : OverpassConfig holding network timeouts, retry window and headers.
        grid      : TileGridConfig holding zoom levels and cache file layout.
        geometry  : BuildingGeometryConfig holding height defaults and ring thresholds.

    A block whose fetch failed answers 503 from memory for `overpass.retry_after_s` seconds before Overpass is asked again, so the tiles of one view do not queue up behind repeated timeouts.
    """

    def __init__(
        self,
        directory : Path,
        endpoints : Sequence[str] | None = None,
        session   : object | None = None,
        clock     : Callable[[], float] | None = None,
        overpass  : OverpassConfig | None = None,
        grid      : TileGridConfig | None = None,
        geometry  : BuildingGeometryConfig | None = None,
    ) -> None:
        """Initialises the tile cache directory, Overpass client and concurrency state."""
        self.overpass  = overpass or OverpassConfig()
        self.grid      = grid or TileGridConfig()
        self.geometry  = geometry or BuildingGeometryConfig()
        self.directory = directory
        self.endpoints = tuple(endpoints) if endpoints else self.overpass.endpoints
        self.session   = session if session is not None else requests
        self.clock     = clock if clock is not None else time.time

        self.state_lock    = threading.Lock()
        self.block_locks   : dict[tuple[int, int], threading.Lock] = {}
        self.failed_blocks : dict[tuple[int, int], tuple[float, str]] = {}
        self.pending       = 0
        self.last_error    : str | None = None
        self.last_error_at : float | None = None

    def _bounds(self, x: int, y: int, zoom: int) -> tuple[float, float, float, float]:
        """Return (south, west, north, east) WGS84 bounds of one slippy tile."""
        scale = 2 ** zoom
        west  = x / scale * self.grid.lon_full_span - self.grid.lon_half_span
        east  = (x + 1) / scale * self.grid.lon_full_span - self.grid.lon_half_span
        north = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / scale))))
        south = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + 1) / scale))))
        return south, west, north, east

    def _query(self, south: float, west: float, north: float, east: float) -> str:
        """Build an Overpass QL query for building ways and multipolygon relations inside a bounding box."""
        box = f"{south:.6f},{west:.6f},{north:.6f},{east:.6f}"
        return f'[out:json][timeout:{self.overpass.timeout_s}];(way["building"]({box});relation["building"]["type"="multipolygon"]({box}););out geom;'

    def _fetch(self, query: str) -> dict[str, object]:
        """POST an Overpass query across configured endpoints until one answers 200."""
        failures: list[str] = []

        for endpoint in self.endpoints:
            try:
                response = self.session.post(endpoint, data={"data": query}, headers={"User-Agent": self.overpass.user_agent}, timeout=self.overpass.timeout_s)
            except requests.RequestException as error:
                failures.append(f"{endpoint}: {type(error).__name__}")
                continue

            if response.status_code == self.overpass.ok_status:
                return response.json()

            failures.append(f"{endpoint}: HTTP {response.status_code}")

        raise ApiError(self.overpass.unavailable_status, "building data unavailable (" + "; ".join(failures) + ")")

    def _number(self, tags: Mapping[str, object], key: str) -> float | None:
        """Parse a leading floating-point number from an OSM tag value, or None when absent or non-numeric."""
        match = self.geometry.number_pattern.match(str(tags[key])) if key in tags else None
        return float(match.group(1)) if match else None

    def _heights(self, tags: Mapping[str, object]) -> dict[str, float]:
        """Resolve building height and minimum height in metres from OSM tags."""
        height = self._number(tags, "height")
        levels = self._number(tags, "building:levels")
        base   = self._number(tags, "min_height")
        floor  = self._number(tags, "building:min_level")

        if height is None:
            height = levels * self.geometry.level_height_m if levels is not None else self.geometry.default_height_m
        if base is None:
            base = floor * self.geometry.level_height_m if floor is not None else 0.0

        return {"height": height, "minHeight": base}

    def _ring(self, geometry: Sequence[Mapping[str, object]]) -> list[list[float]] | None:
        """Convert an Overpass geometry list into a closed GeoJSON coordinate ring, or None when degenerate."""
        ring = [[float(point["lon"]), float(point["lat"])] for point in geometry]
        if len(ring) < self.geometry.min_open_points:
            return None
        if ring[0] != ring[-1]:
            ring.append(list(ring[0]))

        return ring if len(ring) >= self.geometry.min_closed_points else None

    def _rings(self, element: Mapping[str, object]) -> list[list[list[float]]]:
        """Extract all valid outer polygon rings from an Overpass way or multipolygon relation."""
        if element["type"] == "way":
            geometries = [element.get("geometry") or []]
        else:
            geometries = [member.get("geometry") or [] for member in element.get("members") or [] if member.get("type") == "way" and member.get("role") == "outer"]

        return [ring for ring in (self._ring(geometry) for geometry in geometries) if ring is not None]

    def features(self, payload: Mapping[str, object]) -> list[dict[str, object]]:
        """Convert an Overpass `out geom` response into GeoJSON building features.

        Args:
            payload : Parsed Overpass JSON with way and multipolygon relation elements.

        Returns:
            List of GeoJSON Feature dicts, one Polygon per outer ring, with `properties` {"height", "minHeight"} in metres.
        """
        features: list[dict[str, object]] = []

        for element in payload["elements"]:
            properties = self._heights(element.get("tags") or {})

            for ring in self._rings(element):
                features.append({"type": "Feature", "properties": properties, "geometry": {"type": "Polygon", "coordinates": [ring]}})

        return features

    def _tile_of(self, lon: float, lat: float, zoom: int) -> tuple[int, int]:
        """Return the (x, y) slippy-tile coordinates containing a WGS84 point at `zoom`."""
        scale = 2 ** zoom
        x     = int((lon + self.grid.lon_half_span) / self.grid.lon_full_span * scale)
        y     = int((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * scale)
        return x, y

    def split(self, features: Sequence[Mapping[str, object]], parent_x: int, parent_y: int) -> dict[tuple[int, int], list[Mapping[str, object]]]:
        """Assign features to the sixteen zoom-16 tiles of a zoom-14 tile by ring centroid.

        Args:
            features : GeoJSON building features to partition.
            parent_x : Parent zoom-14 tile column.
            parent_y : Parent zoom-14 tile row.

        Returns:
            {(x, y): [feature]} with an entry for every one of the sixteen tiles; features whose centroid lies outside the block are left out.
        """
        factor = 2 ** (self.grid.zoom - self.grid.parent_zoom)
        tiles  : dict[tuple[int, int], list[Mapping[str, object]]] = {(parent_x * factor + dx, parent_y * factor + dy): [] for dx in range(factor) for dy in range(factor)}

        for feature in features:
            ring = feature["geometry"]["coordinates"][0][:-1]
            lon  = sum(point[0] for point in ring) / len(ring)
            lat  = sum(point[1] for point in ring) / len(ring)
            tile = self._tile_of(lon, lat, self.grid.zoom)

            if tile in tiles:
                tiles[tile].append(feature)

        return tiles

    def _write_block(self, tiles: Mapping[tuple[int, int], Sequence[Mapping[str, object]]]) -> None:
        """Write every tile of a fetched parent block atomically to disk."""
        for (x, y), features in tiles.items():
            path = self._tile_path(x, y)
            path.parent.mkdir(parents=True, exist_ok=True)

            temporary = path.with_name(path.name + self.grid.temp_suffix)
            temporary.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
            temporary.replace(path)

    def _fill_block(self, x: int, y: int) -> None:
        """Fetch, split and cache the parent zoom-14 block containing tile (x, y)."""
        factor   = 2 ** (self.grid.zoom - self.grid.parent_zoom)
        parent_x = x // factor
        parent_y = y // factor

        with self.state_lock:
            block_lock    = self.block_locks.setdefault((parent_x, parent_y), threading.Lock())
            self.pending += 1

        try:
            with block_lock:
                if self._tile_path(x, y).exists():
                    return

                failed = self.failed_blocks.get((parent_x, parent_y))
                if failed is not None and self.clock() - failed[0] < self.overpass.retry_after_s:
                    raise ApiError(self.overpass.unavailable_status, failed[1])

                try:
                    payload = self._fetch(self._query(*self._bounds(parent_x, parent_y, self.grid.parent_zoom)))
                except ApiError as error:
                    with self.state_lock:
                        self.last_error    = error.message
                        self.last_error_at = self.clock()

                    self.failed_blocks[(parent_x, parent_y)] = (self.clock(), error.message)
                    raise

                self.failed_blocks.pop((parent_x, parent_y), None)

                self._write_block(self.split(self.features(payload), parent_x, parent_y))
        finally:
            with self.state_lock:
                self.pending -= 1

    def _tile_path(self, x: int, y: int) -> Path:
        """Return the on-disk path for cached zoom-16 tile (x, y)."""
        return self.directory / str(self.grid.zoom) / str(x) / f"{y}{self.grid.tile_extension}"

    def status(self) -> dict[str, object]:
        """Return {"cached_tiles", "pending", "last_error", "last_error_at"}."""
        root = self.directory / str(self.grid.zoom)

        with self.state_lock:
            return {
                "cached_tiles"  : sum(1 for _ in root.glob(self.grid.tile_glob)) if root.is_dir() else 0,
                "pending"       : self.pending,
                "last_error"    : self.last_error,
                "last_error_at" : self.last_error_at,
            }

    def tile(self, zoom: int, x: int, y: int) -> bytes:
        """Return the raw GeoJSON bytes of one building tile.

        Args:
            zoom : Tile zoom; only 16 is served.
            x    : Tile column.
            y    : Tile row.

        Returns:
            UTF-8 encoded GeoJSON FeatureCollection.

        Raises:
            ApiError : Another zoom or an out-of-range tile (400), or no Overpass endpoint answered (503); nothing is cached on failure.
        """
        if zoom != self.grid.zoom or not 0 <= x < 2 ** self.grid.zoom or not 0 <= y < 2 ** self.grid.zoom:
            raise ApiError(self.grid.bad_request_status, f"building tiles are served at zoom {self.grid.zoom} only")

        path = self._tile_path(x, y)
        if not path.exists():
            self._fill_block(x, y)

        return path.read_bytes()
