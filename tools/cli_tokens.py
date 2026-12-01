"""Frozen token definitions used by command-line configuration override parsing."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CliTokens:
    """Lexical tokens and literal mappings recognised by `ConfigCli`.

    Attributes:
        flag_prefix  : Leading prefix required on every override flag.
        path_sep     : Separator between section name and field name.
        tuple_sep    : Separator between items of a tuple override.
        none_values  : Lowercase tokens parsed as None for nullable fields.
        true_values  : Lowercase tokens parsed as True for boolean fields.
        false_values : Lowercase tokens parsed as False for boolean fields.
    """

    flag_prefix  : str             = "--"
    path_sep     : str             = "."
    tuple_sep    : str             = ","
    none_values  : tuple[str, ...] = ("none", "null")
    true_values  : tuple[str, ...] = ("true", "1")
    false_values : tuple[str, ...] = ("false", "0")
