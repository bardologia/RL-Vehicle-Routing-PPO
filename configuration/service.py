"""Routing service endpoints and pooled HTTP session configuration."""

from dataclasses import dataclass, field

import requests
from requests.adapters import HTTPAdapter


@dataclass
class ServiceConfig:
    """Endpoints of the routing services and the size of the VROOM solve cache.

    Attributes:
        vroom_url         : Base URL of the VROOM HTTP service.
        osrm_url          : Base URL of the OSRM HTTP service.
        solve_cache_limit : Number of cached VROOM solutions kept before the cache is cleared.
    """

    vroom_url         : str                     = "http://localhost:3000"
    osrm_url          : str                     = "http://localhost:5000"
    solve_cache_limit : int                     = 20_000
    _http_session     : requests.Session | None = field(init=False, default=None)

    @property
    def http_session(self) -> requests.Session:
        """Returns the pooled JSON session shared by every request to the services, built on first use."""
        if self._http_session is None:
            sess = requests.Session()
            sess.headers.update({"Content-Type": "application/json"})
            adapter = HTTPAdapter(pool_connections=32, pool_maxsize=64)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            self._http_session = sess
        return self._http_session
