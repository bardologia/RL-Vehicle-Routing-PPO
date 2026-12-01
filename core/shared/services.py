"""HTTP boundary to the VROOM service: assignment-v1 scenarios go out as shipments to the depot, routing states come back."""

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses     import dataclass

from requests            import Response
from requests.exceptions import RequestException

from configuration.service import ServiceConfig
from tools.logger          import Logger, NullLogger
from .state                import RoutingState, Scenario


@dataclass(frozen=True)
class VroomClientSpec:
    """Retry, timeout and protocol status constants for VROOM HTTP requests.

    Attributes:
        max_attempts        : Maximum number of HTTP attempts per solve request.
        backoff_factor      : Base delay in seconds before exponential retry backoff.
        timeout_seconds     : Per-request HTTP timeout in seconds.
        permanent_codes     : VROOM error codes that indicate a non-retryable client or internal error.
        routing_code        : VROOM error code indicating an unroutable request.
        ok_status           : HTTP status code for a successful response.
        server_error_status : Lowest HTTP status code treated as a transient server error.
        error_preview_chars : Maximum number of response characters included in error messages.
    """

    max_attempts        : int             = 3
    backoff_factor      : float           = 0.5
    timeout_seconds     : int             = 20
    permanent_codes     : tuple[int, ...] = (1, 2)
    routing_code        : int             = 3
    ok_status           : int             = 200
    server_error_status : int             = 500
    error_preview_chars : int             = 160


class VroomClient:
    """Solves a subset of a scenario's vehicles over a subset of its jobs in one VROOM call and caches the answers.

    Every job is a shipment that picks one bike up at the job location and delivers it to the depot; every vehicle starts at its own location, ends at the depot and works inside the scenario's shift window. A single-vehicle solve and the joint solve of the whole scenario are the same request with different subsets.

    Attributes:
        service : ServiceConfig holding the VROOM URL, the pooled HTTP session and the cache size.
        logger  : Logger receiving a warning for every request VROOM cannot route.
        spec    : VroomClientSpec holding retry, timeout and protocol status constants.
    """

    def __init__(self, service_config: ServiceConfig, logger: Logger | NullLogger | None = None, spec: VroomClientSpec = VroomClientSpec()) -> None:
        """Keep the service endpoints and start with an empty solve cache."""
        self.service                      = service_config
        self.logger                       = logger or NullLogger()
        self.spec                         = spec
        self._cache : dict[str, RoutingState] = {}

    def payload(self, scenario: Scenario, vehicle_ids: Sequence[int], job_ids: Sequence[int], geometry: bool) -> dict[str, object]:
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

    def _error_code(self, response: Response) -> int | None:
        """Return the VROOM error code of a failed response, or None when its body is not a VROOM error."""
        try:
            body = response.json()
        except ValueError:
            return None
        return body.get("code") if isinstance(body, dict) else None

    def _post(self, payload: Mapping[str, object]) -> dict[str, object] | None:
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
        preview   = self.spec.error_preview_chars

        for attempt in range(self.spec.max_attempts):
            if attempt > 0:
                time.sleep(self.spec.backoff_factor * (2 ** (attempt - 1)))

            try:
                response = self.service.http_session.post(self.service.vroom_url, json=payload, timeout=self.spec.timeout_seconds)
            except RequestException as error:
                transient = str(error)
                continue

            if response.status_code == self.spec.ok_status:
                return response.json()

            code = self._error_code(response)
            if code in self.spec.permanent_codes or (code is None and response.status_code < self.spec.server_error_status):
                raise RuntimeError(f"VROOM rejected the request (HTTP {response.status_code}, code {code}): {response.text[:preview]}")
            if code == self.spec.routing_code:
                routing = response.text[:preview]
            else:
                transient = f"HTTP {response.status_code}: {response.text[:preview]}"

        if routing is not None:
            self.logger.warning(f"VROOM could not route the request after {self.spec.max_attempts} attempts: {routing}")
            return None

        raise RuntimeError(f"VROOM unavailable after {self.spec.max_attempts} attempts ({transient})")

    def solve(self, scenario: Scenario, vehicle_ids: Sequence[int], job_ids: Sequence[int], geometry: bool = False) -> RoutingState | None:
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

    def solve_joint(self, scenario: Scenario, geometry: bool = False) -> RoutingState | None:
        """Solve the whole scenario, every vehicle over every job, in one VROOM call."""
        return self.solve(scenario, [vehicle.id for vehicle in scenario.vehicles], [job.id for job in scenario.jobs], geometry)
