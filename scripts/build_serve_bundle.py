"""Build the slim artefact bundle that a deployed dashboard needs.

Why this exists
---------------
The dashboard is a read path: it never fits or runs a model. What it reads is
the warehouse's small tables, the saved forecast parquets and their manifests,
and the anomaly run's scores and events. It never touches ``data/raw`` at all,
and the one expensive thing it does - resampling 419,747 drilling rows into
163,928 bins, about a minute - is deterministic, so it can be done here once
instead of on every cold start.

That matters because Streamlit Community Cloud's documented limits are 690 MB
of memory at the low end and 2.7 GB at the high end. Loading the raw drilling
table in order to resample it does not fit the floor, and a host that sleeps
pays the cost again on every wake. Shipping the grid turns a minute of CPU
into a parquet read.

Measured: a 134.3 MB warehouse becomes a 7.0 MB archive (10.0 MB unpacked,
15 files), and the 416 MB of raw exports is not in it at all.

What it produces
----------------
``dist/serve-bundle.zip``, holding these paths relative to the repository root
so that it unzips in place over a clone::

    data/processed/volve.duckdb                  small tables only
    data/processed/drilling_grid_10s.parquet     the precomputed grid
    models/<well>/predictions_one_step.parquet
    models/<well>/manifest.json
    models/15_9-F-9_A/anomaly/scores.parquet
    models/15_9-F-9_A/anomaly/events.csv
    models/15_9-F-9_A/anomaly/detector_agreement.csv
    bundle-manifest.json                         size and sha256 per member

The slim warehouse deliberately omits ``drilling_timeseries``, which is the
bulk of the 135 MB and exists only to be resampled.

Licence
-------
This bundle contains Volve-derived data, and Equinor's non-commercial terms
govern it exactly as they govern the source exports. Publishing it is
redistribution: attribute Equinor and the Volve licence partners, and keep it
non-commercial. The bundle excludes ``data/raw``, so the source exports
themselves are never republished.

Usage
-----
Run from the repository root with the full warehouse already built::

    python scripts/build_serve_bundle.py

Nothing under ``data/`` or ``models/`` is modified; everything is read and
copied.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: Tables the dashboard actually queries. ``drilling_timeseries`` is excluded
#: on purpose: the precomputed grid replaces it, and it is ~130 MB.
SMALL_TABLES = ("wells", "daily_production", "monthly_production")

#: Per-well artefacts the forecast panel reads. ``xgboost.ubj`` is NOT here:
#: panels.py checks only the predictions and the manifest, and leaving the
#: model out keeps xgboost off the serve dependency list entirely, because
#: SavedForecaster.load returns None when the file is absent.
FORECAST_MEMBERS = ("predictions_one_step.parquet", "manifest.json")

#: Anomaly artefacts the drilling panel reads.
ANOMALY_MEMBERS = ("scores.parquet", "events.csv", "detector_agreement.csv")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def human(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:,.1f} {unit}"
        value /= 1024
    return f"{value:,.1f} GB"


def write_slim_warehouse(source: Path, target: Path) -> dict[str, int]:
    """Copy only the small tables into a fresh warehouse."""
    from src.ingestion.warehouse import connect, table_names, write_frame

    if target.exists():
        target.unlink()
    target.parent.mkdir(parents=True, exist_ok=True)

    src_con = connect(path=source, read_only=True)
    try:
        present = set(table_names(src_con))
        frames = {
            table: src_con.execute(f'SELECT * FROM "{table}"').df()
            for table in SMALL_TABLES
            if table in present
        }
    finally:
        src_con.close()

    missing = [t for t in SMALL_TABLES if t not in frames]
    out_con = connect(path=target, read_only=False)
    try:
        counts = {t: write_frame(out_con, t, f) for t, f in frames.items()}
    finally:
        out_con.close()

    if missing:
        print(f"  note: absent from the source warehouse, skipped: {missing}")
    return counts


def build_grid(stage: Path, bin_rule: str, well_id: str) -> tuple[Path, int]:
    """Resample via the app's own function, so the shapes cannot diverge."""
    from app.state import resample_drilling_grid
    from src.config import load_settings

    settings = load_settings()
    frame = resample_drilling_grid(settings, bin_rule, well_id)
    out = stage / "data" / "processed" / f"drilling_grid_{bin_rule}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)
    return out, len(frame)


def copy_model_artefacts(stage: Path) -> list[Path]:
    from app.state import DRILLING_WELL, PRODUCERS
    from src.config import load_settings
    from src.forecasting.registry import well_slug

    settings = load_settings()
    models = settings.paths.models_dir
    copied: list[Path] = []

    for well in PRODUCERS:
        slug = well_slug(well)
        for member in FORECAST_MEMBERS:
            source = models / slug / member
            if not source.is_file():
                print(f"  WARNING: missing {source.relative_to(ROOT)} - "
                      f"the {well} forecast panel will show its 'not fitted' notice")
                continue
            target = stage / "models" / slug / member
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            copied.append(target)

    anomaly = models / well_slug(DRILLING_WELL) / "anomaly"
    for member in ANOMALY_MEMBERS:
        source = anomaly / member
        if not source.is_file():
            print(f"  WARNING: missing {source.relative_to(ROOT)} - "
                  "the drilling panel will be empty")
            continue
        target = stage / "models" / well_slug(DRILLING_WELL) / "anomaly" / member
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied.append(target)

    return copied


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the slim serve bundle for deployment.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "dist",
        help="output directory (default: dist/)",
    )
    parser.add_argument(
        "--keep-stage",
        action="store_true",
        help="leave the unzipped staging tree in place for inspection",
    )
    args = parser.parse_args(argv)

    from app.state import DRILLING_BIN_RULE, DRILLING_WELL
    from src.config import load_settings

    settings = load_settings()
    warehouse = settings.paths.warehouse
    if not warehouse.is_file():
        print(f"ERROR: no warehouse at {warehouse}.")
        print("Build it first: python -c \"from src.ingestion.pipeline import "
              "load_all; print(load_all(include_drilling=True))\"")
        return 1

    out_dir: Path = args.out
    stage = out_dir / "bundle"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)

    print(f"source warehouse: {warehouse}  ({human(warehouse.stat().st_size)})")

    print("1/4 slim warehouse (small tables only)")
    slim = stage / "data" / "processed" / warehouse.name
    counts = write_slim_warehouse(warehouse, slim)
    for table, rows in counts.items():
        print(f"      {table:20} {rows:>9,} rows")
    print(f"      -> {human(slim.stat().st_size)}")

    print(f"2/4 resampling the drilling log at {DRILLING_BIN_RULE} "
          "(about a minute)")
    grid, bins = build_grid(stage, DRILLING_BIN_RULE, DRILLING_WELL)
    print(f"      {bins:,} bins -> {human(grid.stat().st_size)}")

    print("3/4 model artefacts")
    copied = copy_model_artefacts(stage)
    print(f"      {len(copied)} files")

    print("4/4 manifest and archive")
    members = sorted(p for p in stage.rglob("*") if p.is_file())
    manifest = {
        "bin_rule": DRILLING_BIN_RULE,
        "drilling_well": DRILLING_WELL,
        "grid_bins": bins,
        "warehouse_tables": counts,
        "files": [
            {
                "path": str(p.relative_to(stage)).replace("\\", "/"),
                "bytes": p.stat().st_size,
                "sha256": sha256(p),
            }
            for p in members
        ],
    }
    manifest_path = stage / "bundle-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    archive = out_dir / "serve-bundle.zip"
    if archive.exists():
        archive.unlink()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in sorted(p for p in stage.rglob("*") if p.is_file()):
            zf.write(path, str(path.relative_to(stage)).replace("\\", "/"))

    raw_total = sum(f["bytes"] for f in manifest["files"])
    print()
    print(f"bundle:     {archive}")
    print(f"  members:  {len(manifest['files'])} files, {human(raw_total)} unpacked")
    print(f"  archive:  {human(archive.stat().st_size)}")
    print(f"  vs. serving the warehouse directly: "
          f"{human(warehouse.stat().st_size)} -> {human(archive.stat().st_size)}")

    if not args.keep_stage:
        shutil.rmtree(stage)
    else:
        print(f"  staging:  {stage}")

    print()
    print("Attach this archive to a GitHub Release, then set VOLVE_BUNDLE_URL")
    print("to its download URL in the deployed app's secrets.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
