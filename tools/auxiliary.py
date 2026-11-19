"""Geodesic helpers: haversine distances and a local kilometre projection around an origin."""

import math

import numpy as np


def haversine_distance(lon1, lat1, lon2, lat2):
    """Return the great-circle distance in metres between two points in degrees and its duration in seconds at 40 km/h."""
    R = 6371000
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
    c = 2 * math.asin(math.sqrt(a))

    distance = R * c
    duration = distance / (40000 / 3600)
    return distance, duration


class LocalProjection:
    """Equirectangular projection between degrees and east/north kilometre offsets around one origin.

    Attributes:
        origin         : Projection origin as (longitude, latitude) in degrees.
        km_per_deg_lon : Kilometres per degree of longitude at the origin latitude.
        km_per_deg_lat : Kilometres per degree of latitude.
    """

    KM_PER_DEG_LAT = 110.574
    KM_PER_DEG_LON = 111.320

    def __init__(self, origin):
        """Fix the origin and the per-degree scales at its latitude.

        Args:
            origin : Projection origin as (longitude, latitude) in degrees.
        """
        self.origin         = (float(origin[0]), float(origin[1]))
        self.km_per_deg_lon = self.KM_PER_DEG_LON * max(abs(math.cos(math.radians(self.origin[1]))), 1e-6)
        self.km_per_deg_lat = self.KM_PER_DEG_LAT

    def to_km(self, points):
        """Project (longitude, latitude) points to east/north offsets from the origin.

        Args:
            points : Sequence of N (longitude, latitude) pairs in degrees.

        Returns:
            Array of shape (N, 2) holding the east and north offsets in km.
        """
        degrees = np.asarray(points, dtype=float).reshape(-1, 2)
        east    = (degrees[:, 0] - self.origin[0]) * self.km_per_deg_lon
        north   = (degrees[:, 1] - self.origin[1]) * self.km_per_deg_lat
        return np.column_stack([east, north])

    def to_degrees(self, offsets):
        """Map east/north offsets from the origin back to (longitude, latitude), rounded to 1e-6 degrees.

        Args:
            offsets : Array of shape (N, 2) holding east and north offsets in km.

        Returns:
            Array of shape (N, 2) holding longitude and latitude in degrees.
        """
        offsets = np.asarray(offsets, dtype=float).reshape(-1, 2)
        lons    = np.round(self.origin[0] + offsets[:, 0] / self.km_per_deg_lon, 6)
        lats    = np.round(self.origin[1] + offsets[:, 1] / self.km_per_deg_lat, 6)
        return np.column_stack([lons, lats])
