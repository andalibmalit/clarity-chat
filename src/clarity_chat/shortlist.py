"""shortlist.toml: the models the picker leads with. For display only."""

from __future__ import annotations

from pathlib import Path
from typing import Any

SHORTLIST_FILE = "shortlist.toml"


def read_shortlist(root: Path, models: dict[str, Any]) -> list[Any]:
    return []
