"""Static inventory of the configuration dataclasses for the web UI config tab.

Parses the configuration package with `ast` instead of importing it, so every
dataclass field is listed with its annotation, default and blank-line grouping,
then joins the result against the curated descriptions file and caches it against
the configuration directory signature.
"""

from __future__ import annotations

import ast
import json
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses     import dataclass, field
from pathlib         import Path

from project_paths import ProjectPaths


@dataclass(frozen=True)
class ConfigRegistrySpec:
    """IO and section-display settings for configuration metadata collection.

    Attributes:
        descriptions_file : JSON filename shipped beside this module with curated descriptions.
        section_titles    : Display titles keyed by configuration section name.
        section_order     : Canonical display ordering of configuration sections.
        encoding          : Character encoding for source and JSON files.
        required_label    : Display label for a dataclass field with no default.
        factory_label     : Display label for an opaque `field(...)` default.
    """

    descriptions_file : str            = "config_descriptions.json"
    section_titles    : dict[str, str] = field(default_factory=lambda: {
        "service"     : "Services",
        "io"          : "Run Files",
        "environment" : "Environment",
        "learning"    : "Learning Rates and Entropy",
        "model"       : "Model",
        "training"    : "Training",
        "reward"      : "Reward",
        "ppo"         : "PPO",
        "evaluation"  : "Evaluation",
        "inference"   : "Inference",
        "monitor"     : "Resource Monitor",
    })
    section_order     : tuple[str, ...] = ("service", "io", "environment", "learning", "model", "training", "reward", "ppo", "evaluation", "inference", "monitor")
    encoding          : str             = "utf-8"
    required_label    : str             = "required"
    factory_label     : str             = "factory"


config_registry_spec = ConfigRegistrySpec()


class ConfigRegistry:
    """Collects the configuration dataclasses, their fields and their descriptions.

    Attributes:
        paths        : Project paths providing the configuration directory and its signature.
        spec         : Registry filename and section-display settings.
        descriptions : Curated section, class and field descriptions loaded from disk.
        collected    : Cache of (signature, groups), None until the first collection.
    """

    def __init__(self, paths: ProjectPaths, spec: ConfigRegistrySpec = config_registry_spec) -> None:
        """Loads the description file and prepares an empty parse cache.

        Args:
            paths : Project paths locating the configuration package.
            spec  : Registry filename and section-display settings.
        """
        self.paths        = paths
        self.spec         = spec
        self.descriptions = self._load_descriptions()
        self.collected    :   tuple[tuple[tuple[str, int], ...], list[dict[str, object]]] | None = None

    def _load_descriptions(self) -> dict[str, dict[str, object]]:
        """Returns the parsed config_descriptions.json shipped next to this module."""
        path = Path(__file__).resolve().parent / self.spec.descriptions_file
        return json.loads(path.read_text(encoding=self.spec.encoding))

    def _is_dataclass(self, node: ast.ClassDef) -> bool:
        """Returns whether the class carries a bare or called `dataclass` decorator."""
        for deco in node.decorator_list:
            target = deco.func if isinstance(deco, ast.Call) else deco
            if isinstance(target, ast.Name) and target.id == "dataclass":
                return True
            if isinstance(target, ast.Attribute) and target.attr == "dataclass":
                return True
        return False

    def _safe_unparse(self, node: ast.expr | None) -> str:
        """Returns the source text of an expression node, empty string for None."""
        if node is None:
            return ""
        return ast.unparse(node)

    def _format_default(self, value: ast.expr | None) -> str:
        """Renders a field default as source text for display.

        Args:
            value : Default expression node, or None for a field without a default.

        Returns:
            "required" when there is no default, the unparsed source of a plain
            default, "<factory>()" for a `field(default_factory=...)`, the unparsed
            source of a `field(default=...)`, or "factory" for any other `field(...)`.
        """
        if value is None:
            return self.spec.required_label
        if isinstance(value, ast.Call):
            func     = value.func
            is_field = (isinstance(func, ast.Name) and func.id == "field") or (isinstance(func, ast.Attribute) and func.attr == "field")
            if is_field:
                for kw in value.keywords:
                    if kw.arg == "default_factory":
                        inner = self._safe_unparse(kw.value)
                        return f"{inner}()"
                    if kw.arg == "default":
                        return self._safe_unparse(kw.value)
                return self.spec.factory_label
        return self._safe_unparse(value)

    def _parse_fields(self, node: ast.ClassDef) -> list[dict[str, object]]:
        """Returns the annotated fields of a dataclass, split into source blocks.

        A blank line between two annotated assignments starts a new group, which the
        UI uses to keep the author's visual grouping of related settings.

        Args:
            node : Class definition to inspect.

        Returns:
            One entry per annotated field with its name, unparsed annotation,
            rendered default and zero-based group index.
        """
        fields:   list[dict[str, object]] = []
        group                             = 0
        prev_end: int | None              = None
        for item in node.body:
            if not isinstance(item, ast.AnnAssign):
                continue
            if not isinstance(item.target, ast.Name):
                continue

            if prev_end is not None and item.lineno - prev_end > 1:
                group += 1
            prev_end = item.end_lineno

            name       = item.target.id
            annotation = self._safe_unparse(item.annotation)
            default    = self._format_default(item.value)

            fields.append({
                "name"    : name,
                "type"    : annotation,
                "default" : default,
                "group"   : group,
            })
        return fields

    def _parse_module(self, path: Path) -> list[dict[str, object]]:
        """Extracts the annotated dataclasses declared at the top level of a module.

        Args:
            path : Python source file inside the configuration package.

        Returns:
            One entry per dataclass carrying at least one annotated field, with the
            class name and its parsed fields.
        """
        tree = ast.parse(path.read_text(encoding=self.spec.encoding))

        classes: list[dict[str, object]] = []
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            if not self._is_dataclass(node):
                continue
            fields = self._parse_fields(node)
            if not fields:
                continue
            classes.append({"name": node.name, "fields": fields})
        return classes

    def _section_units(self) -> list[tuple[str, list[Path]]]:
        """Groups the configuration package into sections of source files.

        Each subpackage becomes one section holding its modules recursively, and
        each top-level module becomes a section of its own. Sections named in
        section_order come first, in that order, and any others follow.

        Returns:
            List of (section name, module paths) pairs in display order.
        """
        members = sorted(self.paths.config_dir.iterdir())
        dirs    = [p for p in members if p.is_dir()  and not p.name.startswith(("_", "."))]
        files   = [p for p in members if p.is_file() and p.suffix == ".py" and p.name != "__init__.py"]

        units: dict[str, list[Path]] = {}
        for d in dirs:
            units[d.name] = [p for p in sorted(d.rglob("*.py")) if p.name != "__init__.py"]
        for f in files:
            units[f.stem] = [f]

        known = [s for s in self.spec.section_order if s in units]
        extra = [s for s in units if s not in self.spec.section_order]
        return [(s, units[s]) for s in known + extra]

    def _rel_module(self, path: Path) -> str:
        """Returns the module path relative to the configuration directory, suffix stripped."""
        return path.relative_to(self.paths.config_dir).with_suffix("").as_posix()

    def _attach_descriptions(self, cls: MutableMapping[str, object]) -> None:
        """Writes the curated class summary and per-field descriptions into a class entry.

        Args:
            cls : Parsed class entry, already carrying its module path.

        Raises:
            KeyError : If the class or any of its fields is unclaimed in the descriptions file.
        """
        configs     = self.descriptions["configs"]
        entry       = configs[f"{cls['module']}::{cls['name']}"]
        cls["desc"] = entry["summary"]
        field_descs = entry["fields"]
        for field_entry in cls["fields"]:
            field_entry["desc"] = field_descs[field_entry["name"]]

    def _parse_sections(self) -> list[dict[str, object]]:
        """Parses every section and returns the described class groups.

        Returns:
            One entry per non-empty section with its module name, display title,
            section description and the described dataclasses it contains.
        """
        groups: list[dict[str, object]] = []
        for section, files in self._section_units():
            classes: list[dict[str, object]] = []
            for path in files:
                for cls in self._parse_module(path):
                    cls["module"] = self._rel_module(path)
                    self._attach_descriptions(cls)
                    classes.append(cls)
            if not classes:
                continue
            groups.append({
                "module"  : section,
                "title"   : self.spec.section_titles.get(section, section.replace("_", " ").title()),
                "desc"    : self.descriptions["sections"][section],
                "classes" : classes,
            })
        return groups

    def collect(self) -> list[dict[str, object]]:
        """Returns the described config sections, reparsing only when the sources change.

        Returns:
            The section groups from `_parse_sections`, served from cache while the
            configuration directory signature is unchanged.
        """
        signature = self.paths.config_signature()

        if self.collected is not None and self.collected[0] == signature:
            return self.collected[1]

        groups         = self._parse_sections()
        self.collected = (signature, groups)
        return groups

    def leaf_descriptions(self, leaves: Sequence[Mapping[str, str]]) -> dict[str, str]:
        """Returns the description of every resolved config leaf, keyed by its dotted path.

        Args:
            leaves : Resolved leaves, each carrying its `path` and the `section_class` of the dataclass it belongs to.

        Returns:
            Mapping of dotted path to field description, for the launch form's field hints.
        """
        fields = {cls["name"]: {field_item["name"]: field_item["desc"] for field_item in cls["fields"]} for group in self.collect() for cls in group["classes"]}

        return {leaf["path"]: fields[leaf["section_class"]][leaf["path"].split(".", 1)[1]] for leaf in leaves}
