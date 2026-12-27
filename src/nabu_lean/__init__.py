"""Suggest the next Lean 4 tactic with Nabu. This package never runs the code it generates."""
from importlib import import_module
from typing import TYPE_CHECKING

from .checkpoints import CHECKPOINTS, locate, verify
from .client import NabuClient
from .protocol import Suggestion

if TYPE_CHECKING:
    from .local import Nabu

__version__ = "0.2.0"
__all__ = ["CHECKPOINTS", "Nabu", "NabuClient", "Suggestion", "__version__", "locate", "verify"]


def __getattr__(name: str):
    if name == "Nabu":  # Needs PyTorch, which a client of a server does not.
        return import_module(".local", __name__).Nabu
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
