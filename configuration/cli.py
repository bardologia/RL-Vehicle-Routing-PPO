"""Command-line override parser applying dotted section.field arguments to a configuration object."""

import sys
from collections.abc import Sequence
from dataclasses     import Field, fields, is_dataclass
from types           import UnionType
from typing          import get_args, get_origin

from tools.cli_tokens       import CliTokens
from tools.runtime.detacher import Detacher, DetacherSettings


class ConfigCli:
    """Parses '--section.field value' pairs, coerces them to field annotations and applies them.

    Attributes:
        config   : Root configuration object whose dataclass sections are mutated in place.
        detacher : Process detacher invoked after overrides succeed when a detach flag is present.
        tokens   : Lexical tokens used to parse flags, paths and literal values.
        detach   : Whether a detach flag was supplied in the raw arguments.
        argv     : Remaining command-line tokens after detach flags are removed.
    """

    def __init__(self, config: object, argv: Sequence[str] | None = None, detacher: Detacher | None = None, tokens: CliTokens | None = None) -> None:
        """Separates detach flags from override tokens and stores the target configuration.

        Args:
            config   : Root configuration object exposing dataclass sections as attributes.
            argv     : Optional token sequence overriding sys.argv[1:].
            detacher : Optional detacher stand-in used when a detach flag is present.
            tokens   : Optional lexical token specification for parsing overrides.
        """
        raw          = list(sys.argv[1:] if argv is None else argv)
        detach_flags = DetacherSettings().flags

        self.config   = config
        self.detacher = Detacher() if detacher is None else detacher
        self.tokens   = CliTokens() if tokens is None else tokens
        self.detach   = any(flag in raw for flag in detach_flags)
        self.argv     = [token for token in raw if token not in detach_flags]

    def _pairs(self) -> list[tuple[str, str]]:
        """Validates and extracts (dotted_path, raw_value) pairs from the argument list.

        Returns:
            Ordered list of (section.field, raw_value) tuples.

        Raises:
            ValueError : When an argument lacks a value or a flag omits the required prefix.
        """
        if len(self.argv) % 2 != 0:
            raise ValueError(f"Overrides must come as '--section.field value' pairs, got: {self.argv}")

        prefix = self.tokens.flag_prefix
        pairs  : list[tuple[str, str]] = []
        for flag, raw in zip(self.argv[0::2], self.argv[1::2]):
            if not flag.startswith(prefix):
                raise ValueError(f"Expected an override flag starting with '{prefix}', got: {flag!r}")
            pairs.append((flag[len(prefix):], raw))

        return pairs

    def _resolve(self, path: str) -> tuple[object, Field[object]]:
        """Resolves a dotted 'section.field' path to its target section dataclass and field spec.

        Args:
            path : Dotted override path of the form 'section.field'.

        Returns:
            Tuple of (section_instance, dataclass_field).

        Raises:
            ValueError : When the path is malformed or names an unknown section or field.
        """
        section_name, _, field_name = path.partition(self.tokens.path_sep)
        if not field_name:
            raise ValueError(f"Override path must be 'section.field', got: {path!r}")

        section = getattr(self.config, section_name, None)
        if section is None or not is_dataclass(section):
            raise ValueError(f"Unknown config section: {section_name!r}")

        specs = {spec.name: spec for spec in fields(section) if spec.init}
        if field_name not in specs:
            raise ValueError(f"Unknown config field: {path!r}")

        return section, specs[field_name]

    def _coerce_tuple(self, annotation: object, raw: str) -> tuple[object, ...]:
        """Splits a comma-separated token and coerces each element to its tuple member type."""
        members = get_args(annotation)
        parts   = [part.strip() for part in raw.split(self.tokens.tuple_sep)]

        if len(members) == 2 and members[1] is Ellipsis:
            return tuple(self._coerce(members[0], part) for part in parts)
        if len(parts) != len(members):
            raise ValueError(f"Expected {len(members)} comma-separated values, got: {raw!r}")

        return tuple(self._coerce(member, part) for member, part in zip(members, parts))

    def _coerce_bool(self, raw: str) -> bool:
        """Parses a boolean literal token using the configured true and false value sets."""
        lowered = raw.lower()
        if lowered in self.tokens.true_values:
            return True
        if lowered in self.tokens.false_values:
            return False
        raise ValueError(f"Cannot parse boolean override from {raw!r}")

    def _coerce(self, annotation: object, raw: str) -> object:
        """Converts a raw command-line token to the Python value matching the field annotation.

        Args:
            annotation : Runtime type annotation of the target dataclass field.
            raw        : Raw string value from the command line.

        Returns:
            Coerced Python value matching the annotation.

        Raises:
            ValueError : When the token cannot be parsed or the annotation is unsupported.
        """
        origin = get_origin(annotation)

        if origin is UnionType:
            members = [arg for arg in get_args(annotation) if arg is not type(None)]
            if raw.lower() in self.tokens.none_values:
                return None
            return self._coerce(members[0], raw)

        if origin is tuple:
            return self._coerce_tuple(annotation, raw)

        if annotation is bool:
            return self._coerce_bool(raw)
        if annotation is int:
            return int(raw)
        if annotation is float:
            return float(raw)
        if annotation is str:
            return raw

        raise ValueError(f"Field type {annotation!r} cannot be overridden from the command line")

    def apply(self) -> object:
        """Applies every parsed override to the configuration and detaches if requested.

        Returns:
            The mutated configuration object.
        """
        for path, raw in self._pairs():
            section, spec = self._resolve(path)
            setattr(section, spec.name, self._coerce(spec.type, raw))

        if self.detach:
            self.detacher.ensure()

        return self.config
