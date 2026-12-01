"""Scoped TensorBoard scalar and histogram writer wrapper."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib      import contextmanager
from dataclasses     import dataclass

import numpy as np


@dataclass(frozen=True)
class TrackerConstants:
    """Method names and tag delimiters used by `Tracker`.

    Attributes:
        tag_sep              : Delimiter joining nested scope names and metric tags.
        default_bins         : Default histogram binning strategy passed to TensorBoard.
        add_scalar_method    : Writer method name for scalar events.
        add_histogram_method : Writer method name for histogram events.
    """

    tag_sep              : str = "/"
    default_bins         : str = "auto"
    add_scalar_method    : str = "add_scalar"
    add_histogram_method : str = "add_histogram"


tracker_constants = TrackerConstants()


class Tracker:
    """Thin scoped wrapper around a TensorBoard SummaryWriter.

    Attributes:
        writer : Underlying SummaryWriter instance, or None when tracking is disabled.
    """

    def __init__(self, writer: object | None = None) -> None:
        """Stores the optional writer and initializes step and scope stacks."""
        self.writer  : object | None = writer
        self._step   : int           = 0
        self._scopes : list[str]     = []

    @property
    def active(self) -> bool:
        """Returns whether an underlying writer is attached."""
        return self.writer is not None

    @property
    def current_step(self) -> int:
        """Returns the current default global step."""
        return self._step

    def set_step(self, step: int) -> None:
        """Sets the default global step used when callers omit an explicit step."""
        self._step = int(step)

    def advance(self, n: int = 1) -> int:
        """Increments the default global step by `n` and returns the new value."""
        self._step += n
        return self._step

    @contextmanager
    def scope(self, name: str) -> Iterator[Tracker]:
        """Pushes a tag prefix onto the scope stack for the duration of the context."""
        self._scopes.append(str(name))
        try:
            yield self
        finally:
            self._scopes.pop()

    def log_scalar(self, tag: str, value: float, step: int | None = None) -> None:
        """Emits a single scalar value under the active scope."""
        self._emit(tracker_constants.add_scalar_method, tag, float(value), step)

    def log_metrics(self, prefix: str, values: Mapping[str, object], step: int | None = None) -> None:
        """Emits every numeric entry in `values` under `<prefix>/<key>`.

        Args:
            prefix : Group prefix prepended to each metric key.
            values : Mapping of metric names to values; non-numeric entries are skipped.
            step   : Optional explicit global step overriding `current_step`.
        """
        for key, value in values.items():
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            self._emit(tracker_constants.add_scalar_method, f"{prefix}{tracker_constants.tag_sep}{key}", numeric, step)

    def log_histogram(self, tag: str, values: Sequence[float] | np.ndarray, step: int | None = None, bins: str = tracker_constants.default_bins) -> None:
        """Emits a flattened float32 histogram when the input contains finite values.

        Args:
            tag    : Histogram tag name relative to the active scope.
            values : Numeric sequence or array of samples.
            step   : Optional explicit global step overriding `current_step`.
            bins   : Binning strategy forwarded to the writer.
        """
        flat = np.asarray(values, dtype=np.float32).ravel()
        if not flat.size or not np.isfinite(flat).all():
            return
        self._emit(tracker_constants.add_histogram_method, tag, flat, step, bins=bins)

    def _tag(self, tag: str) -> str:
        """Joins active scopes and `tag` into one slash-delimited TensorBoard tag."""
        return tracker_constants.tag_sep.join([*self._scopes, str(tag)])

    def _resolve(self, step: int | None) -> int:
        """Returns the explicit `step` or falls back to `current_step`."""
        return self._step if step is None else int(step)

    def _emit(self, method: str, tag: str, payload: object, step: int | None, **kwargs: object) -> None:
        """Dispatches one event call to the underlying writer when active."""
        if self.writer is None:
            return
        getattr(self.writer, method)(self._tag(tag), payload, self._resolve(step), **kwargs)

    def flush(self) -> None:
        """Flushes buffered events on the underlying writer when active."""
        if self.writer is not None:
            self.writer.flush()

    def close(self) -> None:
        """Closes the underlying writer when active."""
        if self.writer is not None:
            self.writer.close()


class NullTracker(Tracker):
    """Disabled tracker that ignores every emitted event."""

    def __init__(self) -> None:
        """Initializes a tracker with no underlying writer."""
        super().__init__(writer=None)
