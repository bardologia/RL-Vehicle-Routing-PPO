"""Propagation of experiment verdicts across the blocks of a sequence.

A sequence block may declare the configuration axes it puts under test: for
each axis, the value the sequence runs with while the question is still open,
the candidate values the experiment compares, and the verdict once it lands.
Declaring the axis is what freezes it downstream: every block after the
deciding one is stamped with the verdict, and every block that is not yet
downstream of it keeps the pre-verdict value, so a verdict is recorded once
instead of being copied by hand into each later block.

The stamping only touches blocks whose entry point actually exposes the axis,
read from the resolved configuration of each entry, and only writes an override
when the value differs from that entry's own default. Each stamped field also
carries a note, `frozen` after the deciding block and `waiting` before it,
which the block editor renders as provenance colouring.
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping, Sequence, Set as AbstractSet

from run_launcher           import RunLauncher
from script_config_resolver import ScriptConfigResolver
from web_logger             import WebLogger


class SequenceDecisions:
    """Stamps declared decision axes onto the blocks of a sequence.

    Attributes:
        resolver : Config resolver supplying the leaves each entry point exposes.
        launcher : Run launcher supplying the interpreter an entry resolves under.
        logger   : Console logger.
    """

    def __init__(self, resolver: ScriptConfigResolver, launcher: RunLauncher, logger: WebLogger) -> None:
        """Stores the resolver, launcher and logger."""
        self.resolver = resolver
        self.launcher = launcher
        self.logger   = logger

    def clean(self, block: Mapping[str, object]) -> list[dict[str, object]]:
        """Returns one block's decision list normalised to the stored schema.

        Args:
            block : Raw block payload whose `decisions` entry is being cleaned.

        Returns:
            List of decisions, each with `path`, `options`, `waiting` and
            `choice`; entries without a path are dropped, a path declared
            twice on the same block keeps its first declaration, and repeated
            candidate values collapse to one.
        """
        cleaned: list[dict[str, object]] = []
        seen:    set[str]                = set()

        for decision in list(block.get("decisions") or []):
            path = str(dict(decision).get("path", "")).strip()
            if not path or path in seen:
                continue

            seen.add(path)
            cleaned.append({
                "path"    : path,
                "options" : list(dict.fromkeys(str(option) for option in list(decision.get("options") or []))),
                "waiting" : str(decision.get("waiting", "")),
                "choice"  : str(decision.get("choice", "")),
            })

        return cleaned

    def _descendants(self, blocks: Sequence[Mapping[str, object]]) -> dict[str, set[str]]:
        """Returns the set of blocks reachable from each block, keyed by block id.

        Args:
            blocks : Cleaned block list whose predecessor ids all exist.
        """
        successors: dict[str, list[str]] = {str(block["block_id"]): [] for block in blocks}
        for block in blocks:
            for pred in block["predecessors"]:
                successors[str(pred)].append(str(block["block_id"]))

        reach: dict[str, set[str]] = {}
        for block in blocks:
            seen: set[str] = set()
            stack          = list(successors[str(block["block_id"])])
            while stack:
                block_id = stack.pop()
                if block_id in seen:
                    continue
                seen.add(block_id)
                stack += successors[block_id]
            reach[str(block["block_id"])] = seen

        return reach

    def _defaults(self, scripts: AbstractSet[str]) -> dict[str, dict[str, str]]:
        """Returns the resolved default value of every leaf of each script, keyed by script.

        Args:
            scripts : Entry-point keys used by the sequence's blocks.

        Raises:
            ValueError : If an entry point's configuration cannot be resolved.
        """
        defaults: dict[str, dict[str, str]] = {}

        for script in sorted(scripts):
            resolved = self.resolver.resolve(script, self.launcher.preferred_interpreter(script))
            if not resolved.get("ok"):
                raise ValueError(f"cannot resolve the configuration of '{script}' to apply the sequence decisions: {resolved.get('error', 'unknown error')}")
            defaults[script] = {leaf["path"]: str(leaf["value"]) for leaf in resolved["leaves"]}

        return defaults

    def _stamp(self, block: MutableMapping[str, object], path: str, value: str, note: str, defaults: Mapping[str, str]) -> None:
        """Writes one decided axis into one block's overrides and field notes.

        Args:
            block    : Block being stamped, mutated in place.
            path     : Configuration path of the decided axis.
            value    : Value this block runs the axis with.
            note     : Provenance label, `frozen` after the deciding block and `waiting` before it.
            defaults : Resolved default values of this block's entry point, keyed by config path.
        """
        block["field_notes"][path] = note

        if value == defaults[path]:
            block["overrides"].pop(path, None)
        else:
            block["overrides"][path] = value

    def apply(self, blocks: Sequence[MutableMapping[str, object]], order: Sequence[str]) -> str:
        """Stamps every declared decision onto the blocks it governs, and returns an error message or an empty string.

        Args:
            blocks : Cleaned block list, mutated in place; stale field notes are discarded first.
            order  : Block ids in topological order, as returned by the store.

        Returns:
            An error message when an entry point's configuration cannot be
            resolved, and an empty string once every decision has been stamped.
        """
        for block in blocks:
            block["field_notes"] = {}

        by_id   = {str(block["block_id"]): block for block in blocks}
        decided = [(block_id, by_id[block_id]) for block_id in order if by_id[block_id]["decisions"]]
        if not decided:
            return ""

        try:
            defaults = self._defaults({str(block["script"]) for block in blocks})
        except ValueError as error:
            return str(error)

        reach = self._descendants(blocks)

        for block_id, decider in decided:
            for decision in decider["decisions"]:
                path = str(decision["path"])
                for target in blocks:
                    entry_defaults = defaults[str(target["script"])]
                    if path not in entry_defaults:
                        continue

                    frozen = str(target["block_id"]) in reach[block_id] and bool(decision["choice"])
                    value  = str(decision["choice"]) if frozen else str(decision["waiting"])
                    if not value:
                        continue

                    self._stamp(target, path, value, "frozen" if frozen else "waiting", entry_defaults)

        return ""
