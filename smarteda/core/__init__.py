"""Core types and the lazily loaded SmartEDA analyzer."""

from typing import TYPE_CHECKING

from smarteda.core.config import Config
from smarteda.core.type_inference import TypeInference

if TYPE_CHECKING:
    from smarteda.core.analyzer import SmartEDA

__all__ = ["SmartEDA", "TypeInference", "Config"]


def __getattr__(name: str):
    # Analysis modules import core adapters while the package is initializing.
    if name == "SmartEDA":
        from smarteda.core.analyzer import SmartEDA

        return SmartEDA
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
