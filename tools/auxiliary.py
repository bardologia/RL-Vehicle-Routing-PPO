"""Geodesic helpers: haversine distances and a local kilometre projection around an origin."""

import math
from collections.abc import Sequence
from dataclasses     import dataclass

import numpy as np


@dataclass(frozen=True)
class GeodesicConstants:
    """Earth geometry and projection scale constants used by geodesic helpers.

    Attributes:
        earth_radius_m  : Mean spherical Earth radius in metres.
        default_speed_m : Nominal travel speed in metres per second (40 km/h).
        km_per_deg_lat  : Kilometres per degree of latitude.
        km_per_deg_lon  : Kilometres per degree of longitude at the equator.
        min_cos_lat     : Lower bound on cos(latitude) to prevent division by zero near poles.
        degree_decimals : Decimal places used when rounding projected coordinates back to degrees.
    """

    earth_radius_m  : float = 6_371_000.0
    default_speed_m : float = 40_000.0 / 3_600.0
    km_per_deg_lat  : float = 110.574
    km_per_deg_lon  : float = 111.320
    min_cos_lat     : float = 1e-6
    degree_decimals : int   = 6


geodesic_constants = GeodesicConstants()


def haversine_distance(lon1: float, lat1: float, lon2: float, lat2: float) -> tuple[float, float]:
    """Returns great-circle distance in metres and nominal duration in seconds at 40 km/h.

    Args:
        lon1 : Longitude of the first point in degrees.
        lat1 : Latitude of the first point in degrees.
        lon2 : Longitude of the second point in degrees.
        lat2 : Latitude of the second point in degrees.

    Returns:
        Tuple of (distance_metres, duration_seconds).
    """
    lat1_r, lon1_r, lat2_r, lon2_r = map(math.radians, (lat1, lon1, lat2, lon2))

    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r

    a = math.sin(dlat / 2) ** 2 + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2) ** 2
    c = 2 * math.asin(math.sqrt(a))

    distance = geodesic_constants.earth_radius_m * c
    duration = distance / geodesic_constants.default_speed_m
    return distance, duration


class LocalProjection:
    """Equirectangular projection between degrees and east/north kilometre offsets around one origin.

    Attributes:
        origin         : Projection origin as (longitude, latitude) in degrees.
        km_per_deg_lon : Kilometres per degree of longitude at the origin latitude.
        km_per_deg_lat : Kilometres per degree of latitude.
    """

    def __init__(self, origin: Sequence[float]) -> None:
        """Fixes the origin and per-degree scales at its latitude.

        Args:
            origin : Projection origin as (longitude, latitude) in degrees.
        """
        self.origin         = (float(origin[0]), float(origin[1]))
        self.km_per_deg_lon = geodesic_constants.km_per_deg_lon * max(abs(math.cos(math.radians(self.origin[1]))), geodesic_constants.min_cos_lat)
        self.km_per_deg_lat = geodesic_constants.km_per_deg_lat

    def to_km(self, points: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        """Projects (longitude, latitude) points to east/north offsets from the origin.

        Args:
            points : Sequence or array of N (longitude, latitude) pairs in degrees.

        Returns:
            Array of shape (N, 2) holding the east and north offsets in km.
        """
        degrees = np.asarray(points, dtype=float).reshape(-1, 2)
        east    = (degrees[:, 0] - self.origin[0]) * self.km_per_deg_lon
        north   = (degrees[:, 1] - self.origin[1]) * self.km_per_deg_lat
        return np.column_stack([east, north])

    def to_degrees(self, offsets: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        """Maps east/north offsets from the origin back to (longitude, latitude), rounded to 1e-6 degrees.

        Args:
            offsets : Sequence or array of shape (N, 2) holding east and north offsets in km.

        Returns:
            Array of shape (N, 2) holding longitude and latitude in degrees.
        """
        coords = np.asarray(offsets, dtype=float).reshape(-1, 2)
        lons   = np.round(self.origin[0] + coords[:, 0] / self.km_per_deg_lon, geodesic_constants.degree_decimals)
        lats   = np.round(self.origin[1] + coords[:, 1] / self.km_per_deg_lat, geodesic_constants.degree_decimals)
        return np.column_stack([lons, lats])
