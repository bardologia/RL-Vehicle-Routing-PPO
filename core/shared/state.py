"""Schema of the assignment-v1 task: retrieval jobs, vehicles, scenarios and the VROOM routes serving them."""

from dataclasses import dataclass, field
from typing      import Dict, List, Optional, Set, Tuple


@dataclass
class Job:
    """One retrieval job: pick up a bike at `location` and deliver it to the depot.

    Attributes:
        id       : Job identifier, equal to the job's position in the scenario's presentation order.
        location : Pickup point as (longitude, latitude) in degrees.
        service  : Pickup service time in seconds.
    """

    id       : int
    location : Tuple[float, float]
    service  : int

    def shipment_payload(self, depot: Tuple[float, float], depot_service: int) -> Dict:
        """Return the VROOM shipment that picks the bike up here and delivers it to `depot`; pickup and delivery share the job id."""
        return {
            "amount"   : [1],
            "pickup"   : {"id": int(self.id), "location": [float(self.location[0]), float(self.location[1])], "service": int(self.service)},
            "delivery" : {"id": int(self.id), "location": [float(depot[0]), float(depot[1])], "service": int(depot_service)},
        }

    def to_dict(self) -> Dict:
        """Return the job as a JSON-ready dict."""
        return {"id": int(self.id), "location": [float(self.location[0]), float(self.location[1])], "service": int(self.service)}

    @classmethod
    def from_dict(cls, data: Dict) -> "Job":
        """Rebuild a job written by `to_dict`."""
        return cls(id=int(data["id"]), location=(float(data["location"][0]), float(data["location"][1])), service=int(data["service"]))


@dataclass
class Vehicle:
    """One vehicle: it leaves `start` at time 0 and ends its shift at the depot.

    Attributes:
        id       : Vehicle identifier, equal to the vehicle's position in the scenario.
        start    : Start location as (longitude, latitude) in degrees.
        capacity : Number of bikes the vehicle carries before it must return to the depot.
    """

    id       : int
    start    : Tuple[float, float]
    capacity : int

    def vroom_payload(self, depot: Tuple[float, float], shift_seconds: int) -> Dict:
        """Return the VROOM vehicle that starts here, ends at `depot` and works inside [0, shift_seconds]."""
        return {
            "id"          : int(self.id),
            "start"       : [float(self.start[0]), float(self.start[1])],
            "end"         : [float(depot[0]), float(depot[1])],
            "capacity"    : [int(self.capacity)],
            "time_window" : [0, int(shift_seconds)],
        }

    def to_dict(self) -> Dict:
        """Return the vehicle as a JSON-ready dict."""
        return {"id": int(self.id), "start": [float(self.start[0]), float(self.start[1])], "capacity": int(self.capacity)}

    @classmethod
    def from_dict(cls, data: Dict) -> "Vehicle":
        """Rebuild a vehicle written by `to_dict`."""
        return cls(id=int(data["id"]), start=(float(data["start"][0]), float(data["start"][1])), capacity=int(data["capacity"]))


@dataclass
class Scenario:
    """One assignment-v1 problem: a depot, the fleet and the retrieval jobs in presentation order.

    Attributes:
        depot         : Depot location as (longitude, latitude) in degrees.
        vehicles      : Fleet, vehicle i carrying id i.
        jobs          : Retrieval jobs in presentation order, job i carrying id i.
        shift_seconds : Shift window [0, shift_seconds] shared by every vehicle, in seconds.
        depot_service : Service time of one bike delivery at the depot, in seconds.
    """

    SCHEMA = "assignment-scenario-v1"

    depot         : Tuple[float, float]
    vehicles      : List[Vehicle]
    jobs          : List[Job]
    shift_seconds : int
    depot_service : int

    def __post_init__(self):
        """Refuse a scenario whose vehicle or job ids differ from their positions."""
        if [vehicle.id for vehicle in self.vehicles] != list(range(len(self.vehicles))):
            raise ValueError(f"Vehicle ids must be 0..{len(self.vehicles) - 1} in order, got {[vehicle.id for vehicle in self.vehicles]}")
        if [job.id for job in self.jobs] != list(range(len(self.jobs))):
            raise ValueError(f"Job ids must be 0..{len(self.jobs) - 1} in order, got {[job.id for job in self.jobs]}")

    def to_dict(self) -> Dict:
        """Return the scenario as a JSON-ready dict tagged with its schema."""
        return {
            "schema"        : self.SCHEMA,
            "depot"         : [float(self.depot[0]), float(self.depot[1])],
            "vehicles"      : [vehicle.to_dict() for vehicle in self.vehicles],
            "jobs"          : [job.to_dict() for job in self.jobs],
            "shift_seconds" : int(self.shift_seconds),
            "depot_service" : int(self.depot_service),
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "Scenario":
        """Rebuild a scenario written by `to_dict`.

        Raises:
            ValueError : When the payload carries another schema.
        """
        if data["schema"] != cls.SCHEMA:
            raise ValueError(f"Unsupported scenario schema: {data['schema']!r}")

        return cls(
            depot         = (float(data["depot"][0]), float(data["depot"][1])),
            vehicles      = [Vehicle.from_dict(vehicle) for vehicle in data["vehicles"]],
            jobs          = [Job.from_dict(job) for job in data["jobs"]],
            shift_seconds = int(data["shift_seconds"]),
            depot_service = int(data["depot_service"]),
        )


@dataclass
class Stop:
    """One VROOM step between the route's start and end.

    Attributes:
        job_id   : Job whose bike is picked up or delivered.
        kind     : "pickup" at the job location or "delivery" at the depot.
        location : Step location as (longitude, latitude) in degrees.
        arrival  : Arrival time in seconds after the shift start.
        service  : Service time spent at the step, in seconds.
        load     : Bikes on board after the step.
    """

    job_id   : int
    kind     : str
    location : Tuple[float, float]
    arrival  : int
    service  : int
    load     : int

    def to_dict(self) -> Dict:
        """Return the stop as a JSON-ready dict."""
        return {
            "job_id"   : int(self.job_id),
            "kind"     : self.kind,
            "location" : [float(self.location[0]), float(self.location[1])],
            "arrival"  : int(self.arrival),
            "service"  : int(self.service),
            "load"     : int(self.load),
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "Stop":
        """Rebuild a stop written by `to_dict`."""
        return cls(
            job_id   = int(data["job_id"]),
            kind     = data["kind"],
            location = (float(data["location"][0]), float(data["location"][1])),
            arrival  = int(data["arrival"]),
            service  = int(data["service"]),
            load     = int(data["load"]),
        )


@dataclass
class Route:
    """The VROOM route of one vehicle.

    Attributes:
        vehicle_id : Vehicle that drives the route.
        stops      : Pickups and depot deliveries in driving order.
        start      : Start location as (longitude, latitude) in degrees.
        end        : End location (the depot) as (longitude, latitude) in degrees.
        cost       : VROOM cost, equal to the travel duration in seconds.
        duration   : Travel duration in seconds.
        service    : Summed service time of all stops in seconds.
        finish     : Arrival time at the depot that ends the route, in seconds after the shift start.
        geometry   : Encoded polyline of the driven path, present only when geometry was requested.
        distance   : Driven distance in metres, present only when geometry was requested.
    """

    vehicle_id : int
    stops      : List[Stop]
    start      : Tuple[float, float]
    end        : Tuple[float, float]
    cost       : int
    duration   : int
    service    : int
    finish     : int
    geometry   : Optional[str] = None
    distance   : Optional[int] = None

    @property
    def job_ids(self) -> List[int]:
        """Return the ids of the jobs picked up, in pickup order."""
        return [stop.job_id for stop in self.stops if stop.kind == "pickup"]

    def to_dict(self) -> Dict:
        """Return the route as a JSON-ready dict."""
        return {
            "vehicle_id" : int(self.vehicle_id),
            "stops"      : [stop.to_dict() for stop in self.stops],
            "start"      : [float(self.start[0]), float(self.start[1])],
            "end"        : [float(self.end[0]), float(self.end[1])],
            "cost"       : int(self.cost),
            "duration"   : int(self.duration),
            "service"    : int(self.service),
            "finish"     : int(self.finish),
            "geometry"   : self.geometry,
            "distance"   : self.distance,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "Route":
        """Rebuild a route written by `to_dict`."""
        return cls(
            vehicle_id = int(data["vehicle_id"]),
            stops      = [Stop.from_dict(stop) for stop in data["stops"]],
            start      = (float(data["start"][0]), float(data["start"][1])),
            end        = (float(data["end"][0]), float(data["end"][1])),
            cost       = int(data["cost"]),
            duration   = int(data["duration"]),
            service    = int(data["service"]),
            finish     = int(data["finish"]),
            geometry   = data["geometry"],
            distance   = data["distance"],
        )

    @classmethod
    def from_vroom(cls, route: Dict, geometry: bool) -> "Route":
        """Parse one route of a VROOM solution.

        Args:
            route    : One entry of the solution's "routes" list.
            geometry : Whether the request asked for geometry, so the route carries "geometry" and "distance".

        Returns:
            The parsed route.
        """
        steps = route["steps"]
        stops = [
            Stop(
                job_id   = int(step["id"]),
                kind     = step["type"],
                location = (float(step["location"][0]), float(step["location"][1])),
                arrival  = int(step["arrival"]),
                service  = int(step["service"]),
                load     = int(step["load"][0]),
            )
            for step in steps
            if step["type"] in ("pickup", "delivery")
        ]

        return cls(
            vehicle_id = int(route["vehicle"]),
            stops      = stops,
            start      = (float(steps[0]["location"][0]), float(steps[0]["location"][1])),
            end        = (float(steps[-1]["location"][0]), float(steps[-1]["location"][1])),
            cost       = int(route["cost"]),
            duration   = int(route["duration"]),
            service    = int(route["service"]),
            finish     = int(steps[-1]["arrival"]),
            geometry   = route["geometry"] if geometry else None,
            distance   = int(route["distance"]) if geometry else None,
        )


class RoutingState:
    """The routes of a plan, one per used vehicle, and the jobs left unassigned.

    Attributes:
        routes         : Route of every vehicle that serves at least one job, keyed by vehicle id.
        unassigned_ids : Ids of the jobs no route serves.
    """

    SCHEMA = "assignment-state-v1"

    def __init__(self, routes: Optional[List[Route]] = None, unassigned_ids: Optional[Set[int]] = None):
        """Hold the given routes, keyed by their vehicle id, and the unassigned job ids."""
        self.routes         = {route.vehicle_id: route for route in routes or []}
        self.unassigned_ids = set(unassigned_ids or ())

    @property
    def cost(self) -> int:
        """Return the summed route cost, equal to the total travel duration in seconds."""
        return sum(route.cost for route in self.routes.values())

    @property
    def assignment(self) -> Dict[int, int]:
        """Return the vehicle id serving each assigned job, keyed by job id."""
        return {job_id: route.vehicle_id for route in self.routes.values() for job_id in route.job_ids}

    def route_of_vehicle(self, vehicle_id: int) -> Optional[Route]:
        """Return the route of the vehicle, or None when it serves no job."""
        return self.routes.get(vehicle_id)

    def replace_route(self, route: Route) -> None:
        """Make `route` the route of its vehicle."""
        self.routes[route.vehicle_id] = route

    def mark_unassigned(self, job_id: int) -> None:
        """Record that no route serves the job."""
        self.unassigned_ids.add(int(job_id))

    def copy(self) -> "RoutingState":
        """Return a state with its own route table and unassigned set; the Route objects are shared."""
        return RoutingState(routes=list(self.routes.values()), unassigned_ids=set(self.unassigned_ids))

    def to_payload(self) -> Dict:
        """Return the state as a JSON-ready dict tagged with its schema, routes ordered by vehicle id."""
        return {
            "schema"     : self.SCHEMA,
            "routes"     : [self.routes[vehicle_id].to_dict() for vehicle_id in sorted(self.routes)],
            "unassigned" : sorted(self.unassigned_ids),
        }

    @classmethod
    def from_payload(cls, payload: Dict) -> "RoutingState":
        """Rebuild a state written by `to_payload`.

        Raises:
            ValueError : When the payload carries another schema.
        """
        if payload["schema"] != cls.SCHEMA:
            raise ValueError(f"Unsupported state payload schema: {payload['schema']!r}")

        return cls(routes=[Route.from_dict(route) for route in payload["routes"]], unassigned_ids=set(payload["unassigned"]))

    @classmethod
    def from_vroom(cls, solution: Dict, geometry: bool) -> "RoutingState":
        """Parse a VROOM solution; an unassigned shipment is listed once although VROOM reports its pickup and its delivery.

        Args:
            solution : VROOM response body with "routes" and "unassigned".
            geometry : Whether the request asked for geometry.

        Returns:
            The parsed state.
        """
        return cls(
            routes         = [Route.from_vroom(route, geometry) for route in solution["routes"]],
            unassigned_ids = {int(entry["id"]) for entry in solution["unassigned"]},
        )

    def __repr__(self) -> str:
        """Return a one-line summary with the route count, the unassigned count and the cost."""
        return f"RoutingState(routes={len(self.routes)}, unassigned={len(self.unassigned_ids)}, cost={self.cost})"
