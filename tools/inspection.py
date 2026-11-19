"""Parameter table of a torch module, written as Markdown."""

from pathlib import Path

from torch import nn


class ModelSummary:
    """Counts the parameters of every named submodule and writes them as a Markdown table.

    Attributes:
        model        : Module being summarised.
        rows         : (name, type, parameter count) of every named submodule, filled by `run`; nested rows overlap their parents.
        total_params : Parameter count of the whole model, filled by `run`.
    """

    def __init__(self, model: nn.Module):
        self.model        = model
        self.rows         = []
        self.total_params = 0

    def _count_params(self, module: nn.Module):
        return sum(p.numel() for p in module.parameters())

    def run(self):
        self.total_params = self._count_params(self.model)

        for name, module in self.model.named_modules():
            if name == "":
                continue

            self.rows.append((name, module.__class__.__name__, self._count_params(module)))

    def _to_markdown(self, title="Model Summary") -> str:
        if not self.rows:
            return f"# {title}\n\nNo layers found."

        rows_fmt = [(name, typ, f"{params:,}") for name, typ, params in self.rows]

        col1 = max(len("Layer"), *(len(name) for name, _, _ in rows_fmt))
        col2 = max(len("Type"), *(len(typ) for _, typ, _ in rows_fmt))
        col3 = max(len("Parameters"), *(len(p) for _, _, p in rows_fmt))

        def line(a, b, c):
            return f"| {a:<{col1}} | {b:<{col2}} | {c:>{col3}} |"

        table = [line("Layer", "Type", "Parameters"), f"| {'-'*col1} | {'-'*col2} | {'-'*col3} |"]
        for name, typ, params in rows_fmt:
            table.append(line(name, typ, params))

        md = [f"# {title}\n", *table, f"\n**Total Parameters:** `{self.total_params:,}`"]
        return "\n".join(md)

    def save_markdown(self, path: str, title: str = "Model Summary"):
        Path(path).write_text(self._to_markdown(title=title), encoding="utf-8")
