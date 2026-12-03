"""Smoke test: the scaffold imports cleanly and pytest is wired up."""

import importlib

SUBPACKAGES = [
    "src",
    "src.ingestion",
    "src.features",
    "src.forecasting",
    "src.anomaly",
    "src.twin",
    "src.streaming",
]


def test_scaffold_imports() -> None:
    """Every subpackage declared in CLAUDE.md imports without error."""
    for name in SUBPACKAGES:
        assert importlib.import_module(name) is not None
