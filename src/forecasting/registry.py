"""Where fitted models live on disk.

One directory per wellbore under the configured models path, each carrying the
serialised models plus a ``manifest.json`` recording what was fitted, on what,
and how well it scored. The manifest is the part that matters six months later:
a ``.ubj`` file with no record of its split date or feature list is not a model,
it is a liability.

``models/`` is gitignored, so nothing here is ever committed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from src.config import Settings, load_settings

MANIFEST_NAME = "manifest.json"

_SLUG_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def well_slug(well_id: str) -> str:
    """Filesystem-safe directory name for a wellbore.

    ``"15/9-F-12"`` -> ``"15_9-F-12"``. Slashes and spaces are illegal or
    awkward in paths on at least one platform this has to run on.
    """
    return _SLUG_UNSAFE.sub("_", str(well_id).strip()).strip("_")


def model_dir(
    well_id: str,
    settings: Settings | None = None,
    *,
    root: str | Path | None = None,
) -> Path:
    """Directory holding one well's models. Created if absent."""
    settings = settings or load_settings()
    base = Path(root) if root is not None else settings.paths.models_dir
    directory = base / well_slug(well_id)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


@dataclass
class Manifest:
    """What was fitted for one well, and how it scored."""

    well_id: str
    target: str
    split_date: str
    n_train: int
    n_test: int
    features: list[str]
    best_one_step: str | None = None
    best_multi_step: str | None = None
    metrics: dict[str, object] = field(default_factory=dict)
    versions: dict[str, str] = field(default_factory=dict)
    written_at: str = ""

    def to_dict(self) -> dict[str, object]:
        payload = {
            "well_id": self.well_id,
            "target": self.target,
            "split_date": self.split_date,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "features": self.features,
            "best_one_step": self.best_one_step,
            "best_multi_step": self.best_multi_step,
            "metrics": self.metrics,
            "versions": self.versions,
            "written_at": self.written_at or datetime.now(UTC).isoformat(timespec="seconds"),
        }
        return payload


def library_versions() -> dict[str, str]:
    """Record what produced the artefacts, so a stale model is recognisable."""
    versions: dict[str, str] = {}
    for name in ("numpy", "pandas", "scikit-learn", "statsmodels", "xgboost", "prophet",
                 "torch", "keras"):
        try:
            module = __import__(name.replace("-", "_"))
            versions[name] = str(getattr(module, "__version__", "unknown"))
        except Exception:  # noqa: BLE001 - an absent library is simply not recorded
            continue
    return versions


def write_manifest(directory: str | Path, manifest: Manifest) -> Path:
    """Write ``manifest.json`` into a model directory."""
    path = Path(directory) / MANIFEST_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest.to_dict(), indent=2, default=str), encoding="utf-8"
    )
    return path


def read_manifest(directory: str | Path) -> dict[str, object]:
    """Read back a model directory's manifest."""
    path = Path(directory) / MANIFEST_NAME
    if not path.is_file():
        raise FileNotFoundError(f"No {MANIFEST_NAME} in {directory}")
    return json.loads(path.read_text(encoding="utf-8"))


def table_to_metrics(table: pd.DataFrame) -> dict[str, object]:
    """Convert a comparison table into a JSON-serialisable dict."""
    if table.empty:
        return {}
    return {
        str(row["model"]): {
            key: (None if pd.isna(value) else float(value))
            for key, value in row.items()
            if key != "model" and isinstance(value, int | float)
        }
        for _, row in table.iterrows()
    }
