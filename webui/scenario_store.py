"""Saved Lab scenarios, one JSON file per name."""

import json
import re

from core.shared import Scenario
from web_errors  import ApiError


class ScenarioStore:
    """Lists, reads, writes and deletes named assignment-v1 scenarios.

    A stored file holds {"name", "scenario"}, the scenario as `Scenario.to_dict` writes it.

    Attributes:
        directory : Directory holding `<name>.json` files.
    """

    NAME = re.compile(r"^[A-Za-z0-9_-]{1,48}$")

    def __init__(self, directory):
        """Keep the store directory; it is created on the first save."""
        self.directory = directory

    def _path(self, name):
        """Return the file of a scenario name.

        Raises:
            ApiError : The name does not match NAME (400).
        """
        if not self.NAME.match(name):
            raise ApiError(400, f"scenario name '{name}' must match [A-Za-z0-9_-]{{1,48}}")

        return self.directory / f"{name}.json"

    def _existing(self, name):
        """Return the file of a stored scenario.

        Raises:
            ApiError : The name is malformed (400) or no scenario is stored under it (404).
        """
        path = self._path(name)
        if not path.exists():
            raise ApiError(404, f"unknown scenario '{name}'")

        return path

    def _validated(self, body):
        """Return the scenario of a request body, normalised through Scenario.

        Raises:
            ApiError : The body holds no valid assignment-scenario-v1 scenario (400).
        """
        try:
            return Scenario.from_dict(body["scenario"]).to_dict()
        except (KeyError, TypeError, ValueError, IndexError) as error:
            raise ApiError(400, f"malformed scenario: {error!r}")

    def list(self):
        """Return the saved scenarios, newest first, as {"name", "mtime", "jobs", "vehicles"}."""
        if not self.directory.is_dir():
            return []

        entries = []
        for path in self.directory.glob("*.json"):
            scenario = json.loads(path.read_text())["scenario"]
            entries.append({"name": path.stem, "mtime": path.stat().st_mtime, "jobs": len(scenario["jobs"]), "vehicles": len(scenario["vehicles"])})

        entries.sort(key=lambda entry: entry["mtime"], reverse=True)
        return entries

    def get(self, name):
        """Return one stored scenario as {"name", "scenario"}; 404 when unknown."""
        return json.loads(self._existing(name).read_text())

    def put(self, name, body):
        """Create or replace a scenario from a body {"scenario": assignment-scenario-v1 dict}; 400 when the name or the scenario is malformed."""
        path     = self._path(name)
        scenario = self._validated(body)

        self.directory.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"name": name, "scenario": scenario}))
        return {"ok": True}

    def delete(self, name):
        """Delete a scenario; 404 when unknown."""
        self._existing(name).unlink()
        return {"ok": True}
