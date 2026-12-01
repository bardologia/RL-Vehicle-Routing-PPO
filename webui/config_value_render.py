"""Rendering of one configuration leaf into the string the launch form compares and the command line passes.

A single rule with three consumers: the resolver bootstrap that instantiates the
configuration under the target interpreter and prints its defaults, the
run-config reader that turns a finished run's recorded settings back into
overrides, and the tests that pin the two against each other. The strings are
the ones ConfigCli parses: tuples as comma-separated items, booleans as True or
False, and an unset optional field as the empty string. The module imports
nothing from the project, so the bootstrap subprocess can import it with only
the repository root on ``sys.path``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types       import UnionType
from typing      import get_args, get_origin


@dataclass(frozen=True)
class RenderSpec:
    """Type-kind names and formatting tokens used by `ConfigValueRenderer`.

    Attributes:
        scalars        : Mapping from primitive Python types to form kind names.
        tuple_kind     : Form kind name for tuple annotations.
        editable_kinds : Form kind names that `ConfigCli` can parse from the command line.
        item_separator : Delimiter inserted between rendered items of a tuple or list.
    """

    scalars        : dict[type, str] = field(default_factory=lambda: {bool: "bool", int: "int", float: "float", str: "str"})
    tuple_kind     : str             = "tuple"
    editable_kinds : tuple[str, ...] = ("bool", "int", "float", "str", "tuple")
    item_separator : str             = ", "


render_spec = RenderSpec()


class ConfigValueRenderer:
    """Renders configuration values and classifies their annotations for the launch form."""

    @classmethod
    def _members(cls, annotation: object) -> list[object]:
        """Returns the non-None members of a union annotation, or the annotation alone."""
        if get_origin(annotation) is UnionType:
            return [member for member in get_args(annotation) if member is not type(None)]
        return [annotation]

    @classmethod
    def kind(cls, annotation: object) -> str:
        """Returns the form type of a field annotation: bool, int, float, str, tuple or the name of an unsupported type."""
        members = cls._members(annotation)
        target  = members[0] if len(members) == 1 else None

        if get_origin(target) is tuple:
            return render_spec.tuple_kind
        if target in render_spec.scalars:
            return render_spec.scalars[target]
        return getattr(get_origin(annotation) or annotation, "__name__", str(annotation)).lower()

    @classmethod
    def editable(cls, annotation: object) -> bool:
        """Returns whether ConfigCli can set a field of this annotation from the command line."""
        return cls.kind(annotation) in render_spec.editable_kinds

    @classmethod
    def nullable(cls, annotation: object) -> bool:
        """Returns whether a field of this annotation accepts None."""
        return get_origin(annotation) is UnionType and type(None) in get_args(annotation)

    @classmethod
    def render(cls, value: object) -> str:
        """Returns one configuration leaf rendered as its launch-form string.

        Args:
            value : Configuration value, live from a dataclass or decoded from a run's recorded settings.

        Returns:
            The empty string for None, comma-separated items for a tuple or list, and ``str`` of the value otherwise.
        """
        if value is None:
            return ""
        if isinstance(value, (tuple, list)):
            return render_spec.item_separator.join(cls.render(item) for item in value)
        return str(value)
