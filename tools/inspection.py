"""Parameter table of a torch module, written as Markdown."""

from dataclasses import dataclass
from pathlib     import Path

from torch import nn


@dataclass(frozen=True)
class SummaryFormat:
    """Markdown table labels and file encoding used by `ModelSummary`.

    Attributes:
        default_title : Heading used when no explicit title is supplied.
        layer_header  : Header label of the submodule name column.
        type_header   : Header label of the submodule class column.
        params_header : Header label of the parameter count column.
        empty_message : Body text emitted when a module has no named submodules.
        encoding      : Text encoding used when writing the Markdown report.
    """

    default_title : str = "Model Summary"
    layer_header  : str = "Layer"
    type_header   : str = "Type"
    params_header : str = "Parameters"
    empty_message : str = "No layers found."
    encoding      : str = "utf-8"


summary_format = SummaryFormat()


class ModelSummary:
    """Counts the parameters of every named submodule and writes them as a Markdown table.

    Attributes:
        model        : Module being summarised.
        rows         : (name, type, parameter count) of every named submodule, filled by `run`; nested rows overlap their parents.
        total_params : Parameter count of the whole model, filled by `run`.
    """

    def __init__(self, model: nn.Module) -> None:
        """Stores the target module and prepares an empty parameter table."""
        self.model        : nn.Module                  = model
        self.rows         : list[tuple[str, str, int]] = []
        self.total_params : int                        = 0

    def _count_params(self, module: nn.Module) -> int:
        """Returns the total number of scalar parameters owned by a module."""
        return sum(p.numel() for p in module.parameters())

    def run(self) -> None:
        """Populates `total_params` and `rows` for every named submodule."""
        self.total_params = self._count_params(self.model)

        for name, module in self.model.named_modules():
            if not name:
                continue

            self.rows.append((name, module.__class__.__name__, self._count_params(module)))

    def _to_markdown(self, title: str = summary_format.default_title) -> str:
        """Formats the collected submodule rows as an aligned Markdown table."""
        if not self.rows:
            return f"# {title}\n\n{summary_format.empty_message}"

        rows_fmt = [(name, typ, f"{params:,}") for name, typ, params in self.rows]

        col1 = max(len(summary_format.layer_header), *(len(name) for name, _, _ in rows_fmt))
        col2 = max(len(summary_format.type_header), *(len(typ) for _, typ, _ in rows_fmt))
        col3 = max(len(summary_format.params_header), *(len(p) for _, _, p in rows_fmt))

        def line(a: str, b: str, c: str) -> str:
            """Formats one Markdown table row with column padding."""
            return f"| {a:<{col1}} | {b:<{col2}} | {c:>{col3}} |"

        table = [line(summary_format.layer_header, summary_format.type_header, summary_format.params_header), f"| {'-' * col1} | {'-' * col2} | {'-' * col3} |"]
        for name, typ, params in rows_fmt:
            table.append(line(name, typ, params))

        md = [f"# {title}\n", *table, f"\n**Total Parameters:** `{self.total_params:,}`"]
        return "\n".join(md)

    def save_markdown(self, path: str, title: str = summary_format.default_title) -> None:
        """Writes the rendered Markdown parameter summary to `path`.

        Args:
            path  : Destination file path.
            title : Heading placed at the top of the Markdown document.
        """
        Path(path).write_text(self._to_markdown(title=title), encoding=summary_format.encoding)
