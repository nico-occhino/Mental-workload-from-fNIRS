"""Make ``src`` importable when scripts are run directly."""

from __future__ import annotations

import sys
from pathlib import Path


def add_project_root() -> Path:
    """Insert the project root at the front of ``sys.path``."""

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root

