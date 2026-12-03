"""Typed configuration for the ingestion layer.

No module in this project hardcodes a data path. Locations come from
``config.toml`` at the repository root, are validated by pydantic, and can be
overridden per-environment through ``.env`` or real environment variables.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

CONFIG_FILENAME = "config.toml"

#: Environment variable -> (section, key) in config.toml.
_ENV_OVERRIDES: dict[str, tuple[str, str]] = {
    "VOLVE_RAW_DIR": ("paths", "raw_dir"),
    "VOLVE_PROCESSED_DIR": ("paths", "processed_dir"),
    "VOLVE_WAREHOUSE": ("paths", "warehouse"),
    "VOLVE_MODELS_DIR": ("paths", "models_dir"),
    "VOLVE_PRODUCTION_FILE": ("production", "filename"),
    "VOLVE_DRILLING_FILE": ("drilling", "filename"),
    "VOLVE_DRILLING_INDEX_COLUMN": ("drilling", "index_column"),
    "VOLVE_DRILLING_INDEX_KIND": ("drilling", "index_kind"),
    "VOLVE_DRILLING_CHUNKSIZE": ("drilling", "chunksize"),
}


def repo_root() -> Path:
    """Return the directory containing ``config.toml``."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / CONFIG_FILENAME).is_file():
            return parent
    raise FileNotFoundError(f"No {CONFIG_FILENAME} found above {here}")


class Paths(BaseModel):
    """Filesystem locations, resolved to absolute paths at load time."""

    raw_dir: Path
    processed_dir: Path
    warehouse: Path
    models_dir: Path


class ProductionConfig(BaseModel):
    """Where the production workbook lives and how to read it."""

    filename: str
    daily_sheet: str
    monthly_sheet: str
    date_column: str


class DrillingConfig(BaseModel):
    """Where the drilling export lives and how to index it."""

    filename: str
    well_name: str
    index_column: str
    index_kind: Literal["datetime", "numeric"]
    chunksize: int = Field(gt=0)


class Settings(BaseModel):
    """Fully resolved project configuration."""

    root: Path
    paths: Paths
    production: ProductionConfig
    drilling: DrillingConfig

    @property
    def production_path(self) -> Path:
        return self.paths.raw_dir / self.production.filename

    @property
    def drilling_path(self) -> Path:
        return self.paths.raw_dir / self.drilling.filename


def _apply_env_overrides(raw: dict[str, Any]) -> dict[str, Any]:
    for env_name, (section, key) in _ENV_OVERRIDES.items():
        value = os.environ.get(env_name)
        if value:
            raw.setdefault(section, {})[key] = value
    return raw


def load_settings(config_path: str | Path | None = None) -> Settings:
    """Read, override and validate the project configuration.

    Args:
        config_path: Explicit config file. Defaults to ``config.toml`` beside
            the repository root, which is what production code should use.
    """
    root = repo_root()
    load_dotenv(root / ".env", override=False)

    path = Path(config_path) if config_path is not None else root / CONFIG_FILENAME
    with path.open("rb") as fh:
        raw: dict[str, Any] = tomllib.load(fh)

    raw = _apply_env_overrides(raw)

    for key, value in raw.get("paths", {}).items():
        candidate = Path(value)
        raw["paths"][key] = candidate if candidate.is_absolute() else root / candidate

    return Settings(root=root, **raw)
