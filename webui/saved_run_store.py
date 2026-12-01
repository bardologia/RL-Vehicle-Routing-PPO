"""On-disk store of reusable run definitions saved from the console launcher.

Each saved run is one JSON file named after its identifier, holding the entry
point, interpreter, config overrides, follow-up entry and detach flag.
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from collections.abc import Mapping
from dataclasses     import dataclass
from datetime        import datetime
from pathlib         import Path

from project_paths import ProjectPaths
from web_logger    import WebLogger


@dataclass(frozen=True)
class SavedRunStoreSpec:
    """IO and identifier settings for saved run definitions.

    Attributes:
        id_pattern    : Compiled regex validating 12-hex saved-run identifiers.
        id_hex_length : Number of hex characters generated for new identifiers.
        file_suffix   : Filename suffix of stored JSON files.
        json_indent   : Indentation spaces used when writing JSON files.
        encoding      : Character encoding used for saved-run files.
    """

    id_pattern    : re.Pattern = re.compile(r"^[0-9a-f]{12}$")
    id_hex_length : int        = 12
    file_suffix   : str        = ".json"
    json_indent   : int        = 2
    encoding      : str        = "utf-8"


saved_run_store_spec = SavedRunStoreSpec()


class SavedRunStore:
    """Persists, lists, reads and deletes saved run definitions.

    Attributes:
        paths     : Project paths providing the store directory and entry-point checks.
        logger    : Console logger.
        spec      : Identifier and JSON storage specification.
        lock      : Guards the directory against concurrent readers and writers.
        directory : Directory holding one JSON file per saved run.
    """

    def __init__(self, paths: ProjectPaths, logger: WebLogger, spec: SavedRunStoreSpec = saved_run_store_spec) -> None:
        """Stores the paths and logger and creates the saved-runs directory."""
        self.paths     = paths
        self.logger    = logger
        self.spec      = spec
        self.lock      = threading.Lock()
        self.directory = paths.saved_runs_dir
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, saved_id: str) -> Path:
        """Returns the JSON file path holding the saved run with this identifier."""
        return self.directory / f"{saved_id}{self.spec.file_suffix}"

    def _validate_payload(self, payload: Mapping[str, object]) -> tuple[str, str, str] | str:
        """Validates script key, interpreter and optional follow-up, returning them or an error message."""
        key = str(payload.get("script_key", ""))
        if not self.paths.has_script(key):
            return f"unknown script '{key}'"

        interpreter = str(payload.get("interpreter", "")).strip()
        if not interpreter:
            return "no interpreter given"

        follow_up = str(payload.get("follow_up") or "").strip()
        if follow_up and not self.paths.has_script(follow_up):
            return f"unknown follow-up script '{follow_up}'"

        return key, interpreter, follow_up

    def save(self, payload: Mapping[str, object]) -> dict[str, object]:
        """Writes one saved run built from a launcher payload.

        Args:
            payload : Launcher form contents with `script_key`, `interpreter`, optional `title`, `name`, `overrides`, `follow_up` and `detach`.

        Returns:
            Result carrying the stored entry, or `ok` False with an error when the entry
            point, follow-up entry or interpreter is missing or unknown.
        """
        validated = self._validate_payload(payload)
        if isinstance(validated, str):
            return {"ok": False, "error": validated}

        key, interpreter, follow_up = validated
        overrides                   = {str(path): str(value) for path, value in dict(payload.get("overrides") or {}).items()}

        entry: dict[str, object] = {
            "saved_id"    : uuid.uuid4().hex[: self.spec.id_hex_length],
            "script"      : key,
            "title"       : str(payload.get("title", "")).strip() or key,
            "name"        : str(payload.get("name", "")).strip(),
            "interpreter" : interpreter,
            "overrides"   : overrides,
            "follow_up"   : follow_up or None,
            "detach"      : bool(payload.get("detach")),
            "saved_at"    : datetime.now().isoformat(timespec="seconds"),
        }

        with self.lock:
            self._path(str(entry["saved_id"])).write_text(json.dumps(entry, indent=self.spec.json_indent) + "\n", encoding=self.spec.encoding)

        self.logger.ok(f"saved run '{entry['name'] or entry['title']}' ({entry['saved_id']}) for {key}")
        return {"ok": True, "entry": entry}

    def list(self) -> dict[str, list[dict[str, object]]]:
        """Returns every saved entry, newest first by save time and identifier."""
        with self.lock:
            entries = [json.loads(path.read_text(encoding=self.spec.encoding)) for path in self.directory.glob(f"*{self.spec.file_suffix}")]

        entries.sort(key=lambda entry: (str(entry["saved_at"]), str(entry["saved_id"])), reverse=True)
        return {"saved": entries}

    def get(self, saved_id: str) -> dict[str, object] | None:
        """Returns one saved entry, or None when the identifier is malformed or absent."""
        if not self.spec.id_pattern.match(saved_id):
            return None

        with self.lock:
            path = self._path(saved_id)
            if not path.is_file():
                return None
            return json.loads(path.read_text(encoding=self.spec.encoding))

    def delete(self, saved_id: str) -> dict[str, object]:
        """Deletes one saved entry, or reports that it was not found."""
        if not self.spec.id_pattern.match(saved_id):
            return {"ok": False, "error": "saved run not found"}

        with self.lock:
            path = self._path(saved_id)
            if not path.is_file():
                return {"ok": False, "error": "saved run not found"}
            entry = json.loads(path.read_text(encoding=self.spec.encoding))
            path.unlink()

        self.logger.muted(f"deleted saved run '{entry['name'] or entry['title']}' ({saved_id})")
        return {"ok": True}
