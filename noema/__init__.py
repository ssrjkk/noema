"""Noema — a framework for generating technical solutions."""

from noema._version import __version__
from noema.core.engine import NoemaEngine
from noema.core.types import (
    ArchitecturePattern,
    Solution,
    Task,
    TechStack,
    ThoughtProcess,
)

__all__ = [
    "NoemaEngine",
    "Task",
    "Solution",
    "TechStack",
    "ArchitecturePattern",
    "ThoughtProcess",
    "__version__",
]
