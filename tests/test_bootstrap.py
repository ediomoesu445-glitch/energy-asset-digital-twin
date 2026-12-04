"""The serve-bundle bootstrap.

These cover the decisions the module makes before any network call: whether a
clone already has what it needs, and whether an archive is safe to unpack.
The download itself is not exercised here; it is verified against the real
Release when a bundle is published.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from app import bootstrap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class _Paths:
    def __init__(self, root: Path) -> None:
        self.warehouse = root / "data" / "processed" / "volve.duckdb"
        self.processed_dir = root / "data" / "processed"
        self.models_dir = root / "models"


class _Settings:
    def __init__(self, root: Path) -> None:
        self.paths = _Paths(root)


@pytest.fixture
def clone(tmp_path, monkeypatch):
    """A fake clone whose shape ``artefacts_present`` can be pointed at."""
    settings = _Settings(tmp_path)
    settings.paths.processed_dir.mkdir(parents=True)
    settings.paths.models_dir.mkdir(parents=True)
    monkeypatch.setattr(
        "src.config.load_settings", lambda *a, **k: settings, raising=False
    )
    return settings


def _warehouse(settings, *, raw_drilling: bool) -> None:
    settings.paths.warehouse.write_bytes(b"not a real duckdb file")
    # artefacts_present only asks whether the raw table is there, so the
    # answer is stubbed rather than building a warehouse for each case.
    import app.bootstrap as mod

    mod._has_raw_drilling = lambda _settings: raw_drilling


def _forecasts(settings) -> None:
    well = settings.paths.models_dir / "15_9-F-12"
    well.mkdir(parents=True, exist_ok=True)
    (well / "predictions_one_step.parquet").write_bytes(b"x")


def _grid(settings) -> None:
    (settings.paths.processed_dir / "drilling_grid_10s.parquet").write_bytes(b"x")


# --------------------------------------------------------------------------
# artefacts_present
# --------------------------------------------------------------------------


def test_a_local_checkout_with_no_grid_is_not_called_empty(clone, monkeypatch):
    """The regression: local dev resamples from the raw table and ships no
    grid, and was told it had no artefacts and would render empty panels."""
    original = bootstrap._has_raw_drilling
    _warehouse(clone, raw_drilling=True)
    _forecasts(clone)
    try:
        assert bootstrap.artefacts_present() is True
    finally:
        bootstrap._has_raw_drilling = original


def test_a_deployed_clone_with_the_grid_and_no_raw_table_is_present(clone):
    """The slim serve warehouse drops drilling_timeseries on purpose."""
    original = bootstrap._has_raw_drilling
    _warehouse(clone, raw_drilling=False)
    _forecasts(clone)
    _grid(clone)
    try:
        assert bootstrap.artefacts_present() is True
    finally:
        bootstrap._has_raw_drilling = original


def test_no_grid_and_no_raw_table_means_the_bundle_is_needed(clone):
    original = bootstrap._has_raw_drilling
    _warehouse(clone, raw_drilling=False)
    _forecasts(clone)
    try:
        assert bootstrap.artefacts_present() is False
    finally:
        bootstrap._has_raw_drilling = original


def test_a_warehouse_without_forecasts_is_not_enough(clone):
    original = bootstrap._has_raw_drilling
    _warehouse(clone, raw_drilling=True)
    _grid(clone)
    try:
        assert bootstrap.artefacts_present() is False
    finally:
        bootstrap._has_raw_drilling = original


def test_no_warehouse_at_all(clone):
    assert bootstrap.artefacts_present() is False


# --------------------------------------------------------------------------
# zip safety
# --------------------------------------------------------------------------


def _zip_with(tmp_path: Path, names: list[str]) -> Path:
    archive = tmp_path / "b.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for name in names:
            zf.writestr(name, "x")
    return archive


def test_safe_members_rejects_paths_escaping_the_destination(tmp_path):
    """Zip slip: a member path that resolves outside the clone."""
    archive = _zip_with(tmp_path, ["data/ok.parquet", "../../evil.txt"])
    dest = tmp_path / "dest"
    dest.mkdir()

    with zipfile.ZipFile(archive) as zf, pytest.raises(ValueError, match="escapes"):
        bootstrap._safe_members(zf, dest)


def test_safe_members_accepts_the_bundles_own_layout(tmp_path):
    archive = _zip_with(
        tmp_path,
        [
            "bundle-manifest.json",
            "data/processed/volve.duckdb",
            "models/15_9-F-12/manifest.json",
        ],
    )
    dest = tmp_path / "dest"
    dest.mkdir()

    with zipfile.ZipFile(archive) as zf:
        members = bootstrap._safe_members(zf, dest)

    assert len(list(members)) == 3


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------


def test_the_secret_keys_are_the_ones_the_readme_documents():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert bootstrap.URL_KEY == "VOLVE_BUNDLE_URL"
    assert bootstrap.SHA_KEY == "VOLVE_BUNDLE_SHA256"
    for key in (bootstrap.URL_KEY, bootstrap.SHA_KEY):
        assert key in text, f"{key} is documented nowhere"


def test_an_environment_variable_beats_an_absent_secrets_file(monkeypatch):
    monkeypatch.setenv(bootstrap.URL_KEY, "https://example.invalid/b.zip")
    assert bootstrap._secret(bootstrap.URL_KEY) == "https://example.invalid/b.zip"


def test_an_unset_key_is_none(monkeypatch):
    monkeypatch.delenv(bootstrap.URL_KEY, raising=False)
    assert bootstrap._secret(bootstrap.URL_KEY) in (None, "")


def test_the_download_cap_is_well_clear_of_the_real_bundle():
    """7 MB today. The cap is a guard against a substituted file, not a
    budget, so it should not need raising for ordinary growth."""
    assert bootstrap.MAX_BYTES >= 64 * 1024 * 1024
