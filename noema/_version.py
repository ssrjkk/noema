"""Single source of the Noema version.

Kept in a leaf module: ``noema/__init__.py`` imports the engine, so anything the
engine pulls in cannot read ``noema.__version__`` back without a cycle.
``tests/test_version_consistency.py`` pins this value against ``pyproject.toml``,
the Helm chart and the changelog.
"""

__version__ = "1.4.1"
