"""HTTP boundary to the VROOM service: assignment-v1 scenarios go out as shipments to the depot, routing states come back."""

import json
import time
from typing import List, Optional

from requests.exceptions import RequestException

from tools.logger import NullLogger
from .state       import RoutingState, Scenario


class VroomClient:
    """Solves a subset of a scenario's vehicles over a subset of its jobs in one VROOM call and caches the answers.

    Every job is a shipment that picks one bike up at the job location and delivers it to the depot; every vehicle starts at its own location, ends at the depot and works inside the scenario's shift window. A single-vehicle solve and the joint solve of the whole scenario are the same request with different subsets.

    Attributes:
        service : ServiceConfig holding the VROOM URL, the pooled HTTP session and the cache size.
        logger  : Logger receiving a warning for every request VROOM cannot route.
    """

    MAX_ATTEMPTS    = 3
    BACKOFF_FACTOR  = 0.5
    TIMEOUT_SECONDS = 20
    PERMANENT_CODES = (1, 2)
    ROUTING_CODE    = 3

    def __init__(self, service_config, logger=None):
        """Keep the service endpoints and start with an empty solve cache."""
        self.service = service_config
        self.logger  = logger or NullLogger()
        self._cache  = {}

    def payload(self, scenario: Scenario, vehicle_ids: List[int], job_ids: List[int], geometry: bool) -> dict:
        """Return the VROOM request for the given vehicles and jobs of the scenario.

        Args:
            scenario    : Scenario holding the depot, the shift window and the depot service time.
            vehicle_ids : Ids of the vehicles VROOM may use.
            job_ids     : Ids of the jobs VROOM should serve.
            geometry    : Whether VROOM returns the route polylines and distances.

        Returns:
            The request body with "vehicles", "shipments" and "options".
        """
        return {
            "vehicles"  : [scenario.vehicles[vehicle_id].vroom_payload(scenario.depot, scenario.shift_seconds) for vehicle_id in sorted(vehicle_ids)],
            "shipments" : [scenario.jobs[job_id].shipment_payload(scenario.depot, scenario.depot_service) for job_id in sorted(job_ids)],
            "options"   : {"g": bool(geometry)},
        }

    def _error_code(self, response) -> Optional[int]:
        """Return the VROOM error code of a failed response, or None when its body is not a VROOM error."""
        try:
            body = response.json()
        except ValueError:
            return None
        return body.get("code") if isinstance(body, dict) else None

    def _post(self, payload: dict) -> Optional[dict]:
        """Send one request, retrying transient failures with exponential backoff.

        Args:
            payload : VROOM request body.

        Returns:
            The VROOM solution, or None when a routing error persists.

        Raises:
            RuntimeError : When VROOM rejects the request as malformed (input or internal error, or a client error without a VROOM code), or when the service stays unreachable or keeps answering with server errors.
        """
        transient = None
        routing   = None

        for attempt in range(self.MAX_ATTEMPTS):
            if attempt > 0:
                time.sleep(self.BACKOFF_FACTOR * (2 ** (attempt - 1)))

            try:
                response = self.service.http_session.post(self.service.vroom_url, json=payload, timeout=self.TIMEOUT_SECONDS)
            except RequestException as error:
                transient = str(error)
                continue

            if response.status_code == 200:
                return response.json()

            code = self._error_code(response)
            if code in self.PERMANENT_CODES or (code is None and response.status_code < 500):
                raise RuntimeError(f"VROOM rejected the request (HTTP {response.status_code}, code {code}): {response.text[:160]}")
            if code == self.ROUTING_CODE:
                routing = response.text[:160]
            else:
                transient = f"HTTP {response.status_code}: {response.text[:160]}"

        if routing is not None:
            self.logger.warning(f"VROOM could not route the request after {self.MAX_ATTEMPTS} attempts: {routing}")
            return None

        raise RuntimeError(f"VROOM unavailable after {self.MAX_ATTEMPTS} attempts ({transient})")

    def solve(self, scenario: Scenario, vehicle_ids: List[int], job_ids: List[int], geometry: bool = False) -> Optional[RoutingState]:
        """Solve the given vehicles over the given jobs in one VROOM call.

        Identical requests are answered from the cache; the cache is cleared once it holds `service.solve_cache_limit` solutions. Without jobs no request is sent and the plan is empty.

        Args:
            scenario    : Scenario the vehicles and jobs belong to.
            vehicle_ids : Ids of the vehicles VROOM may use.
            job_ids     : Ids of the jobs VROOM should serve.
            geometry    : Whether the routes carry their polylines and distances.

        Returns:
            The plan as a RoutingState the caller owns, or None when VROOM could not route the request.
        """
        if not job_ids:
            return RoutingState()

        payload = self.payload(scenario, vehicle_ids, job_ids, geometry)
        key     = json.dumps(payload, sort_keys=True)

        if key not in self._cache:
            solution = self._post(payload)
            if solution is None:
                return None

            if len(self._cache) >= self.service.solve_cache_limit:
                self._cache.clear()
            self._cache[key] = RoutingState.from_vroom(solution, geometry)

        return self._cache[key].copy()

    def solve_joint(self, scenario: Scenario, geometry: bool = False) -> Optional[RoutingState]:
        """Solve the whole scenario, every vehicle over every job, in one VROOM call."""
        return self.solve(scenario, [vehicle.id for vehicle in scenario.vehicles], [job.id for job in scenario.jobs], geometry)
