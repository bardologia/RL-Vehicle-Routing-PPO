"""One-line human summaries of queued and running web UI jobs.

Combines a script's resolved configuration with the launch overrides to produce
a compact description ("from scratch · simp_ppo · updates 80") shown
in the console's job list and the server's job card.
"""

from __future__ import annotations

from collections.abc import Mapping, MutableSet, Set as AbstractSet
from dataclasses     import dataclass, field

from project_paths          import ProjectPaths
from script_config_resolver import ScriptConfigResolver


@dataclass(frozen=True)
class JobDescriberSpec:
    """Formatting limits, unset markers and per-script field specs for job summaries.

    Attributes:
        max_length    : Maximum character length of a rendered summary line.
        max_extras    : Maximum number of extra overrides appended individually.
        max_extra_len : Maximum character length of one extra override value.
        unset_values  : String tokens treated as an unset/empty field value.
        truthy_values : Lowercase string tokens treated as boolean True.
        leads         : Mapping from script key to its lead-phrase builder method name.
        specs         : Per-script list of (label, config path, render kind) tuples.
        separator     : Delimiter inserted between rendered summary phrases.
        ellipsis      : Suffix appended when a summary or extra value is clipped.
    """

    max_length    : int                                       = 240
    max_extras    : int                                       = 3
    max_extra_len : int                                       = 40
    unset_values  : tuple[str, ...]                           = ("", "None", "none", "null", "()")
    truthy_values : tuple[str, ...]                           = ("true", "1", "yes", "on")
    leads         : dict[str, str]                            = field(default_factory=lambda: {"train": "_lead_train"})
    specs         : dict[str, list[tuple[str, str, str]]]     = field(default_factory=lambda: {
        "train"    : [
            ("",                "io.run_name",                  "opt"),
            ("updates",         "training.num_updates",         "text"),
            ("episodes/update", "training.episodes_per_update", "text"),
        ],
        "evaluate" : [
            ("run",      "io.run_name",         "opt"),
            ("episodes", "evaluation.episodes", "text"),
            ("seed",     "evaluation.seed",     "text"),
            ("sampled",  "evaluation.greedy",   "unflag"),
        ],
        "infer"    : [
            ("run",     "io.run_name",      "opt"),
            ("seed",    "inference.seed",   "text"),
            ("sampled", "inference.greedy", "unflag"),
        ],
    })
    separator     : str                                       = " · "
    ellipsis      : str                                       = "..."


job_describer_spec = JobDescriberSpec()


class JobDescriber:
    """Renders a script launch into a short middot-separated summary line.

    `spec.leads` maps a script key to the method that builds its opening phrase,
    `spec.specs` lists the config paths worth surfacing per script, and any
    override not consumed by either is appended as a trailing `path=value`
    extra.

    Attributes:
        paths    : Project path registry used to check that a script exists.
        resolver : Resolver returning the script's flattened config leaves.
        spec     : Summary formatting limits and per-script field specs.
    """

    def __init__(self, paths: ProjectPaths, resolver: ScriptConfigResolver, spec: JobDescriberSpec = job_describer_spec) -> None:
        """Binds the describer to a project path registry and a config resolver.

        Args:
            paths    : Project path registry used to look up script availability.
            resolver : Resolver that flattens the configuration into leaves.
            spec     : Summary formatting limits and per-script field specs.
        """
        self.paths    = paths
        self.resolver = resolver
        self.spec     = spec

    def _values(self, key: str, interpreter: str, overrides: Mapping[str, object]) -> dict[str, str]:
        """Returns the effective config values, resolved defaults under the overrides.

        Args:
            key         : Script key to resolve.
            interpreter : Python interpreter used to resolve the configuration.
            overrides   : Dotted config path to value pairs set at launch time.

        Returns:
            Mapping from dotted config path to stringified value; only the overrides when the script is unknown or its config fails to resolve.
        """
        values: dict[str, str] = {}

        if self.paths.has_script(key):
            resolved = self.resolver.resolve(key, interpreter)
            if resolved.get("ok"):
                values = {leaf["path"]: str(leaf["value"]) for leaf in resolved["leaves"]}

        values.update({path: str(value) for path, value in overrides.items()})

        return values

    def _lead_train(self, values: Mapping[str, str], used: MutableSet[str]) -> list[str]:
        """Returns where a PPO run starts: resumed from a run or from scratch.

        Args:
            values : Effective config values keyed by dotted path.
            used   : Set of config paths already consumed, extended in place.

        Returns:
            One lead phrase.
        """
        used.add("io.resume_from_run")

        resume = values.get("io.resume_from_run", "")

        if self._is_set(resume):
            return [f"resume {self._compact(resume)}"]
        return ["from scratch"]

    def _lead(self, key: str, values: Mapping[str, str], used: MutableSet[str]) -> list[str]:
        """Returns the lead phrases for a script, empty when it has no lead builder."""
        builder = self.spec.leads.get(key)
        if builder is None:
            return []
        return getattr(self, builder)(values, used)

    def _render(self, label: str, value: str | None, kind: str) -> str | None:
        """Returns one labelled phrase for a spec entry, or `None` when it is silent.

        Args:
            label : Prefix shown before the value; empty renders the value alone.
            value : Stringified config value, or `None` when the path is absent.
            kind  : Spec kind, one of `flag`, `unflag`, `list`, `opt` or `text`.

        Returns:
            The phrase to append to the summary, or `None` to omit the field.
        """
        if kind == "flag":
            return label if value is not None and self._truthy(value) else None

        if kind == "unflag":
            return label if value is not None and not self._truthy(value) else None

        if value is None or not self._is_set(value):
            return None

        return self._labelled(label, self._compact(value))

    def _details(self, key: str, values: Mapping[str, str], used: MutableSet[str]) -> list[str]:
        """Returns the rendered detail phrases declared in `spec.specs` for a script.

        Args:
            key    : Script key whose spec list is rendered.
            values : Effective config values keyed by dotted path.
            used   : Set of config paths already consumed, extended in place with every path named by the spec.

        Returns:
            Rendered phrases for the fields that carry a displayable value.
        """
        parts: list[str] = []
        for label, path, kind in self.spec.specs.get(key, []):
            used.add(path)

            part = self._render(label, values.get(path), kind)
            if part:
                parts.append(part)
        return parts

    def _extras(self, overrides: Mapping[str, object], used: AbstractSet[str]) -> list[str]:
        """Returns `path=value` phrases for overrides no lead or spec covered, at most `max_extras` and a count of the rest."""
        pending = [(path, str(value)) for path, value in overrides.items() if path not in used]
        parts   = [f"{path}={self._clip(self._compact(value), self.spec.max_extra_len)}" for path, value in pending[: self.spec.max_extras]]

        if len(pending) > self.spec.max_extras:
            parts.append(f"+{len(pending) - self.spec.max_extras} more overrides")
        return parts

    def _truthy(self, value: str) -> bool:
        """Returns whether the string spells an affirmative boolean."""
        return value.strip().lower() in self.spec.truthy_values

    def _is_set(self, value: str) -> bool:
        """Returns whether the value differs from every empty marker in `unset_values`."""
        return value.strip() not in self.spec.unset_values

    def _compact(self, value: str) -> str:
        """Returns the value stripped of quote characters and surrounding whitespace."""
        return value.replace("'", "").replace('"', "").strip()

    def _labelled(self, label: str, value: str) -> str:
        """Returns the value prefixed by its label, or bare when the label is empty."""
        return f"{label} {value}" if label else value

    def _clip(self, text: str, limit: int) -> str:
        """Returns the text truncated to `limit` characters with an ellipsis."""
        return text if len(text) <= limit else text[: limit - len(self.spec.ellipsis)] + self.spec.ellipsis

    def describe(self, key: str, interpreter: str, overrides: Mapping[str, object] | None) -> str:
        """Returns the one-line summary of a script launch.

        Sequences the lead phrase, the per-script detail fields and any leftover
        overrides, joined by middots and clipped to `max_length`.

        Args:
            key         : Script key being launched.
            interpreter : Python interpreter used to resolve the configuration.
            overrides   : Dotted config path to value pairs set at launch time, or `None` when the script runs on its defaults.

        Returns:
            The summary line shown in the console.
        """
        cleaned = dict(overrides or {})
        values  = self._values(key, interpreter, cleaned)
        used    :   set[str] = set()

        parts  = self._lead(key, values, used)
        parts += self._details(key, values, used)
        parts += self._extras(cleaned, used)

        return self._clip(self.spec.separator.join(parts), self.spec.max_length)
