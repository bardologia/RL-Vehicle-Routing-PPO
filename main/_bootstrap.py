"""Bootstrap helper that places the repository root on the Python import path."""

from __future__ import annotations

import sys
from pathlib import Path


def ensure_repo_root() -> Path:
    """Adds the repository root to sys.path when absent and returns its path."""
    root      = Path(__file__).resolve().parent.parent
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    return root


repo_root = ensure_repo_root()
