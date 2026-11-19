import json
import random
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import polyline
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from configuration         import Config, ServiceConfig
from core.shared           import Job, Route, Scenario, Stop, Vehicle
from core.shared.services  import VroomClient
from model.policy_model    import Decision
from tools.auxiliary       import haversine_distance

FIXTURES = Path(__file__).resolve().parent / "fixtures"


FAKE_DEPOT = (-46.63, -23.55)


class FakeVroom(VroomClient):
    """VroomClient whose HTTP call is replaced by a deterministic VROOM stand-in that answers the same JSON contract.

    Travel time is the haversine distance at 40 km/h. A vehicle visits its pickups in request order, returns to the depot to deliver whenever it is full and at the end, then drives to its end. Shipments are placed one at a time, in request order, on the vehicle whose route grows least while still ending inside its time window (lowest vehicle id on ties); a shipment no vehicle can take comes back unassigned with its pickup and its delivery, as VROOM reports it.

    Attributes:
        posts : Every request body that reached the stand-in, in order.
    """

    def __init__(self):
        super().__init__(ServiceConfig())
        self.posts = []

    def _drive(self, trip, location):
        metres, seconds   = haversine_distance(trip["position"][0], trip["position"][1], location[0], location[1])
        trip["time"]     += int(round(seconds))
        trip["travel"]   += int(round(seconds))
        trip["distance"] += int(round(metres))
        trip["position"]  = location
        trip["points"].append(location)

    def _visit(self, trip, kind, task, load_change):
        self._drive(trip, task["location"])
        trip["load"] += load_change
        trip["steps"].append({"type": kind, "id": task["id"], "location": task["location"], "arrival": trip["time"], "service": task["service"], "load": [trip["load"]]})
        trip["time"]    += task["service"]
        trip["service"] += task["service"]

    def _unload(self, trip):
        for shipment in trip["onboard"]:
            self._visit(trip, "delivery", shipment["delivery"], -1)
        trip["onboard"] = []

    def _route(self, vehicle, shipments, geometry):
        trip = {"time": 0, "travel": 0, "distance": 0, "service": 0, "load": 0, "onboard": [], "position": vehicle["start"], "points": [vehicle["start"]]}
        trip["steps"] = [{"type": "start", "location": vehicle["start"], "arrival": 0, "service": 0, "load": [0]}]

        for shipment in shipments:
            self._visit(trip, "pickup", shipment["pickup"], 1)
            trip["onboard"].append(shipment)
            if trip["load"] == vehicle["capacity"][0]:
                self._unload(trip)

        self._unload(trip)
        self._drive(trip, vehicle["end"])
        trip["steps"].append({"type": "end", "location": vehicle["end"], "arrival": trip["time"], "service": 0, "load": [0]})

        route = {"vehicle": vehicle["id"], "cost": trip["travel"], "duration": trip["travel"], "service": trip["service"], "steps": trip["steps"]}
        if geometry:
            route["geometry"] = polyline.encode([(point[1], point[0]) for point in trip["points"]])
            route["distance"] = trip["distance"]
        return route

    def _post(self, payload):
        self.posts.append(payload)
        geometry = payload["options"]["g"]
        assigned = {vehicle["id"]: [] for vehicle in payload["vehicles"]}
        routes   = {}
        missing  = []

        for shipment in payload["shipments"]:
            best = None
            for vehicle in payload["vehicles"]:
                trial    = self._route(vehicle, assigned[vehicle["id"]] + [shipment], geometry)
                previous = routes[vehicle["id"]]["cost"] if vehicle["id"] in routes else 0
                if trial["steps"][-1]["arrival"] <= vehicle["time_window"][1] and (best is None or trial["cost"] - previous < best[0]):
                    best = (trial["cost"] - previous, vehicle["id"], trial)

            if best is None:
                missing.append(shipment)
                continue

            assigned[best[1]].append(shipment)
            routes[best[1]] = best[2]

        unassigned = [entry for shipment in missing for entry in ({"id": shipment["delivery"]["id"], "location": shipment["delivery"]["location"], "type": "delivery"}, {"id": shipment["pickup"]["id"], "location": shipment["pickup"]["location"], "type": "pickup"})]
        return {"code": 0, "routes": [routes[vehicle_id] for vehicle_id in sorted(routes)], "unassigned": unassigned}


class FakeWriter:
    def __init__(self):
        self.scalars    = []
        self.histograms = []

    def add_scalar(self, tag, value, step):
        self.scalars.append((tag, value, step))

    def add_histogram(self, tag, values, step, bins="auto"):
        self.histograms.append((tag, step))

    def flush(self):
        pass

    def close(self):
        pass


class CapturingLogger:
    def __init__(self):
        self.warnings = []

    def warning(self, message):
        self.warnings.append(message)

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


class RecordingTracker:
    active = True

    def __init__(self):
        self.scalars    = []
        self.metrics    = []
        self.histograms = []
        self._step      = 0

    @property
    def current_step(self):
        return self._step

    def set_step(self, step):
        self._step = int(step)

    def log_scalar(self, tag, value, step=None):
        self.scalars.append((tag, value, step))

    def log_metrics(self, prefix, values, step=None):
        self.metrics.append((prefix, dict(values), step))

    def log_histogram(self, tag, values, step=None, bins="auto"):
        self.histograms.append((tag, step))

    @contextmanager
    def scope(self, name):
        yield self

    def scalar_tags(self):
        return [tag for tag, _, _ in self.scalars]

    def metric_prefixes(self):
        return [prefix for prefix, _, _ in self.metrics]


class ScriptedPolicy:
    """Stand-in for Policy that picks the scripted vehicles in order, repeating the last one, with uniform probabilities."""

    def __init__(self, vehicles):
        self.vehicles = list(vehicles)
        self.calls    = 0

    def eval(self):
        return self

    def to(self, device):
        return self

    def act(self, graph, greedy=False, generator=None):
        fleet       = graph["vehicle"].x.size(0)
        vehicle     = self.vehicles[min(self.calls, len(self.vehicles) - 1)]
        self.calls += 1
        return Decision(vehicle=vehicle, log_prob=-float(np.log(fleet)), value=0.0, probabilities=[1.0 / fleet] * fleet)


def load_fixture(name):
    return json.load(open(FIXTURES / f"{name}.json"))


def make_jobs(count, service=300):
    return [Job(id=i, location=(-46.63 + 0.01 * (i + 1), -23.55 - 0.004 * (i + 1)), service=service) for i in range(count)]


def make_vehicles(count, capacity=3):
    return [Vehicle(id=i, start=(-46.66 + 0.02 * i, -23.57), capacity=capacity) for i in range(count)]


def make_scenario(num_jobs=6, num_vehicles=2, capacity=3, shift_seconds=28_800, depot_service=120):
    return Scenario(depot=FAKE_DEPOT, vehicles=make_vehicles(num_vehicles, capacity), jobs=make_jobs(num_jobs), shift_seconds=shift_seconds, depot_service=depot_service)


def make_route(vehicle, jobs, depot=FAKE_DEPOT, cost=1000):
    pickups    = [Stop(job_id=job.id, kind="pickup", location=job.location, arrival=600 * (index + 1), service=job.service, load=index + 1) for index, job in enumerate(jobs)]
    deliveries = [Stop(job_id=job.id, kind="delivery", location=depot, arrival=600 * (len(jobs) + 1), service=120, load=len(jobs) - index - 1) for index, job in enumerate(jobs)]
    service    = sum(stop.service for stop in pickups + deliveries)
    return Route(vehicle_id=vehicle.id, stops=pickups + deliveries, start=vehicle.start, end=depot, cost=cost, duration=cost, service=service, finish=cost + service)


@pytest.fixture
def cpu_config():
    config = Config()
    config.training.device  = "cpu"
    config.training.workers = 1
    return config


@pytest.fixture
def seeded():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)


@pytest.fixture
def fake_vroom(monkeypatch):
    fake = FakeVroom()
    monkeypatch.setattr("core.shared.environment.VroomClient", lambda service_config, logger=None: fake)
    return fake


@pytest.fixture
def environment(cpu_config, fake_vroom):
    from core.shared import AssignmentEnvironment
    return AssignmentEnvironment(cpu_config, vroom=fake_vroom)
