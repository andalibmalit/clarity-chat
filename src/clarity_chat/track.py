"""Tracking: reading how far a model's state points along a steering vector, while you chat."""

from __future__ import annotations

from pathlib import Path

from clarity_chat.profiles import ModelEntry


def made_for(root: Path, pairs: str, model: ModelEntry) -> list[str]:
    """The vectors made from pairs file `pairs` on `model`."""
    return []
