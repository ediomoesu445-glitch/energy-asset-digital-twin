"""Fetch the serve bundle on a host that has no data of its own.

A deployed clone carries no ``data/`` and no fitted ``models/``: both are
gitignored, the warehouse is larger than GitHub's per-file limit, and the
dataset is non-commercial licensed so it is not committed. The bundle built by
``scripts/build_serve_bundle.py`` is attached to a GitHub Release instead, and
this module unpacks it into the clone on first run.

Locally this does nothing at all. If the warehouse and the drilling grid are
already on disk, :func:`ensure_artefacts` returns immediately, so development
is unaffected and no network call happens.

Configuration, by environment variable or Streamlit secret:

``VOLVE_BUNDLE_URL``
    Direct download URL of ``serve-bundle.zip``. Without it nothing is
    fetched, and the app falls back to whatever is on disk.
``VOLVE_BUNDLE_SHA256``
    Optional. The archive's expected SHA-256. When set, a mismatch aborts the
    unpack rather than extracting a partial or substituted file. Worth setting:
    it is the only thing that makes the download tamper-evident.

On Streamlit Community Cloud, put both in the app's Secrets as plain keys::

    VOLVE_BUNDLE_URL = "https://github.com/<owner>/<repo>/releases/download/<tag>/serve-bundle.zip"
    VOLVE_BUNDLE_SHA256 = "<64 hex chars>"
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

URL_KEY = "VOLVE_BUNDLE_URL"
SHA_KEY = "VOLVE_BUNDLE_SHA256"

#: Refuse anything larger than this. The real bundle is ~20 MB; a wrong URL
#: that happens to serve something enormous should fail fast rather than fill
#: the host's disk.
MAX_BYTES = 256 * 1024 * 1024

#: Returned when the clone already has its artefacts. Callers compare against
#: this constant rather than matching on the text, so the wording stays free
#: to change.
SKIPPED = "artefacts already present; nothing fetched"


def _secret(name: str) -> str | None:
    """Environment first, then Streamlit secrets."""
    value = os.environ.get(name)
    if value:
        return value.strip()
    try:
        raw = st.secrets[name]
    except Exception:
        return None
    return str(raw).strip() or None


def _safe_members(archive: zipfile.ZipFile, target: Path) -> list[zipfile.ZipInfo]:
    """Members that land inside ``target``.

    An archive can name ``../`` or an absolute path and write outside the
    directory it is extracted into. The bundle is ours, but it arrives over
    the network, so the paths are checked rather than trusted.
    """
    resolved_target = target.resolve()
    safe: list[zipfile.ZipInfo] = []
    for info in archive.infolist():
        if info.is_dir():
            continue
        destination = (resolved_target / info.filename).resolve()
        if not destination.is_relative_to(resolved_target):
            raise ValueError(f"archive member escapes the target: {info.filename!r}")
        safe.append(info)
    return safe


def _download(url: str, destination: Path) -> int:
    total = 0
    digest = hashlib.sha256()
    request = urllib.request.Request(url, headers={"User-Agent": "volve-twin"})
    with urllib.request.urlopen(request, timeout=60) as response, \
            destination.open("wb") as handle:
        while True:
            block = response.read(1 << 20)
            if not block:
                break
            total += len(block)
            if total > MAX_BYTES:
                raise ValueError(
                    f"download exceeded {MAX_BYTES // (1024 * 1024)} MB; "
                    "is VOLVE_BUNDLE_URL pointing at the right file?"
                )
            digest.update(block)
            handle.write(block)
    destination.with_suffix(".sha256").write_text(digest.hexdigest(), encoding="utf-8")
    return total


def artefacts_present() -> bool:
    """Whether the dashboard already has what it needs on disk."""
    from src.config import load_settings

    settings = load_settings()
    if not settings.paths.warehouse.is_file():
        return False
    grids = list(settings.paths.processed_dir.glob("drilling_grid_*.parquet"))
    return bool(grids)


@st.cache_resource(show_spinner="Fetching the data bundle (first run only)...")
def ensure_artefacts() -> str:
    """Unpack the serve bundle if this clone has no artefacts yet.

    Cached as a resource so it runs once per process, not once per rerun.
    Returns a short status string, which the caller may surface or ignore.
    """
    if artefacts_present():
        return SKIPPED

    url = _secret(URL_KEY)
    if not url:
        return (
            f"no artefacts on disk and {URL_KEY} is not set; "
            "the dashboard will show empty panels"
        )

    expected = (_secret(SHA_KEY) or "").lower()

    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "serve-bundle.zip"
        size = _download(url, archive)
        actual = archive.with_suffix(".sha256").read_text(encoding="utf-8").strip()

        if expected and actual != expected:
            raise RuntimeError(
                "bundle checksum mismatch - refusing to unpack.\n"
                f"  expected {expected}\n  got      {actual}"
            )

        with zipfile.ZipFile(archive) as zf:
            members = _safe_members(zf, ROOT)
            for info in members:
                zf.extract(info, ROOT)

    verified = "sha256 verified" if expected else f"sha256 {actual[:12]}... (unverified)"
    return f"fetched {size / 1048576:.1f} MB, {len(members)} files, {verified}"
