"""Curated metadata of every console entry point.

Holds the title, category and purpose text shown for each routing entry
script, lists the entries that exist on disk, and returns one entry's detail
with its source for the launch page.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from project_paths          import ProjectPaths
from script_config_resolver import ScriptConfigResolver


@dataclass(frozen=True)
class ScriptCatalogSpec:
    """Curated display metadata for the console's entry-point scripts.

    Attributes:
        meta     : Mapping from script key to title, category and purpose text.
        language : Source language identifier reported to the launch page.
        encoding : Character encoding used when reading script source files.
    """

    meta     : dict[str, dict[str, str]] = field(default_factory=lambda: {
        "train"    : {
            "title"    : "Train",
            "category" : "Training",
            "purpose"  : "PPO on the assignment task: each episode presents the jobs one at a time and the policy picks the vehicle whose route VROOM re-solves; the reward is minus the added route hours, minus a penalty per job that does not fit.",
        },
        "evaluate" : {
            "title"    : "Evaluate",
            "category" : "Evaluation",
            "purpose"  : "Play the model, random, nearest, greedy insertion and the joint VROOM plan on the same held-out scenarios, and write the evaluation report with the paired intervals against greedy insertion and the findings.",
        },
        "infer"    : {
            "title"    : "Infer",
            "category" : "Evaluation",
            "purpose"  : "Record the model on one sampled scenario, with the probe of every vehicle at every step, and write the episode trace into the run.",
        },
    })
    language : str = "python"
    encoding : str = "utf-8"


script_catalog_spec = ScriptCatalogSpec()


class ScriptCatalog:
    """Lists the entry points that exist on disk, with their metadata.

    Attributes:
        paths    : Project paths resolving each entry key to a file.
        resolver : Config resolver providing each entry's configuration class name.
        spec     : Curated script metadata specification.
    """

    def __init__(self, paths: ProjectPaths, resolver: ScriptConfigResolver, spec: ScriptCatalogSpec = script_catalog_spec) -> None:
        """Stores the project paths, the config resolver and the metadata spec."""
        self.paths    = paths
        self.resolver = resolver
        self.spec     = spec

    def titles(self) -> dict[str, str]:
        """Returns the catalog title of every entry point, keyed by script key."""
        return {key: meta["title"] for key, meta in self.spec.meta.items()}

    def list_scripts(self) -> list[dict[str, object]]:
        """Returns one catalog record per entry point present on disk.

        Each record carries the entry key and relative file, its title, category and purpose, and its configuration class.
        """
        entries: list[dict[str, object]] = []
        for key, meta in self.spec.meta.items():
            spec = self.paths.script_entry(key)
            if not spec["path"].exists():
                continue

            entries.append({
                "key"          : key,
                "file"         : spec["rel"],
                "title"        : meta["title"],
                "category"     : meta["category"],
                "purpose"      : meta["purpose"],
                "config_class" : self.resolver.entry_config(key)["class"],
            })
        return entries

    def get_script(self, key: str) -> dict[str, object] | None:
        """Returns one entry point's full detail, source text included.

        Args:
            key : Entry-point key.

        Returns:
            Record with the catalog metadata, the entry source, the shell command and the preferred interpreter, or None when the entry file does not exist.
        """
        spec = self.paths.script_entry(key)
        if not spec["path"].exists():
            return None

        meta = self.spec.meta[key]

        return {
            "key"          : key,
            "file"         : spec["rel"],
            "title"        : meta["title"],
            "category"     : meta["category"],
            "purpose"      : meta["purpose"],
            "source"       : spec["path"].read_text(encoding=self.spec.encoding),
            "language"     : self.spec.language,
            "config_class" : self.resolver.entry_config(key)["class"],
            "command"      : f"python -u {spec['rel']}",
            "preferred"    : self.paths.preferred_interpreter(self.paths.discover_interpreters(), key),
        }
