"""Saved Lab scenarios, one JSON file per name."""

import json
import re
from collections.abc import Mapping
from dataclasses     import dataclass, field
from pathlib         import Path

from core.shared import Scenario
from web_errors  import ApiError


@dataclass(frozen=True)
class ScenarioStoreConfig:
    """Validation pattern, file layout and HTTP statuses for saved scenarios.

    Attributes:
        name_pattern       : Compiled regex validating scenario file names.
        file_extension     : Extension of stored scenario files.
        file_glob          : Glob listing stored scenario files.
        bad_request_status : HTTP status raised for invalid names or scenarios.
        not_found_status   : HTTP status raised for unknown scenario names.
    """

    name_pattern       : re.Pattern[str] = field(default_factory=lambda: re.compile(r"^[A-Za-z0-9_-]{1,48}$"))
    file_extension     : str             = ".json"
    file_glob          : str             = "*.json"
    bad_request_status : int             = 400
    not_found_status   : int             = 404


class ScenarioStore:
    """Lists, reads, writes and deletes named assignment-v1 scenarios.

    A stored file holds {"name", "scenario"}, the scenario as `Scenario.to_dict` writes it.

    Attributes:
        directory : Directory holding `<name>.json` files.
        config    : ScenarioStoreConfig holding validation pattern, file layout and HTTP statuses.
    """

    def __init__(self, directory: Path, config: ScenarioStoreConfig | None = None) -> None:
        """Keep the store directory; it is created on the first save."""
        self.directory = directory
        self.config    = config or ScenarioStoreConfig()

    def list(self) -> list[dict[str, object]]:
        """Return the saved scenarios, newest first, as {"name", "mtime", "jobs", "vehicles"}."""
        if not self.directory.is_dir():
            return []

        entries = []
        for path in self.directory.glob(self.config.file_glob):
            scenario = json.loads(path.read_text())["scenario"]
            entries.append({"name": path.stem, "mtime": path.stat().st_mtime, "jobs": len(scenario["jobs"]), "vehicles": len(scenario["vehicles"])})

        entries.sort(key=lambda entry: entry["mtime"], reverse=True)
        return entries

    def get(self, name: str) -> dict[str, object]:
        """Return one stored scenario as {"name", "scenario"}; 404 when unknown."""
        return json.loads(self._existing(name).read_text())

    def put(self, name: str, body: Mapping[str, object]) -> dict[str, bool]:
        """Create or replace a scenario from a body {"scenario": assignment-scenario-v1 dict}; 400 when the name or the scenario is malformed."""
        path     = self._path(name)
        scenario = self._validated(body)

        self.directory.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"name": name, "scenario": scenario}))
        return {"ok": True}

    def delete(self, name: str) -> dict[str, bool]:
        """Delete a scenario; 404 when unknown."""
        self._existing(name).unlink()
        return {"ok": True}

    def _path(self, name: str) -> Path:
        """Return the file of a scenario name.

        Args:
            name : Candidate scenario identifier.

        Returns:
            Path to the scenario JSON file.

        Raises:
            ApiError : The name does not match name_pattern (400).
        """
        if not self.config.name_pattern.match(name):
            raise ApiError(self.config.bad_request_status, f"scenario name '{name}' must match [A-Za-z0-9_-]{{1,48}}")

        return self.directory / f"{name}{self.config.file_extension}"

    def _existing(self, name: str) -> Path:
        """Return the file of a stored scenario.

        Args:
            name : Scenario identifier to look up.

        Returns:
            Path to the existing scenario JSON file.

        Raises:
            ApiError : The name is malformed (400) or no scenario is stored under it (404).
        """
        path = self._path(name)
        if not path.exists():
            raise ApiError(self.config.not_found_status, f"unknown scenario '{name}'")

        return path

    def _validated(self, body: Mapping[str, object]) -> dict[str, object]:
        """Return the scenario of a request body, normalised through Scenario.

        Args:
            body : Request payload expected to contain a "scenario" mapping.

        Returns:
            Normalised assignment-scenario-v1 dictionary.

        Raises:
            ApiError : The body holds no valid assignment-scenario-v1 scenario (400).
        """
        try:
            return Scenario.from_dict(body["scenario"]).to_dict()
        except (KeyError, TypeError, ValueError, IndexError) as error:
            raise ApiError(self.config.bad_request_status, f"malformed scenario: {error!r}")
