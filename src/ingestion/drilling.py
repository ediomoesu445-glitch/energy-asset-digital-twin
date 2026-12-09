"""Load the F-9 A WITSML-to-CSV drilling export.

The export is wide (200+ curves), sparse (most curves are recorded by only a
subset of tools, so column-level missingness of 80-99% is normal, not a bug)
and carries units inside the header text. Nothing here assumes a particular
set of curves: headers are parsed generically and every column is preserved.

Header forms handled::

    "Weight on Bit [kkgf]"                  -> ("Weight on Bit", "kkgf")
    "Weight on Bit (kkgf)"                  -> ("Weight on Bit", "kkgf")
    "Weight on Bit kkgf"                    -> ("Weight on Bit", "kkgf")
    "MWD Gamma Ray (API BH corrected) gAPI" -> ("MWD Gamma Ray (API BH corrected)", "gAPI")
    "Bit run number unitless"               -> ("Bit run number", "unitless")
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.config import Settings, load_settings
from src.ingestion.production import snake_case

#: Index artefacts left behind by a pandas round-trip through CSV.
_UNNAMED_RE = re.compile(r"^(unnamed:\s*[\d.]+)?$", re.IGNORECASE)

#: A trailing token is treated as a unit if it looks like one: "kkgf", "m/h",
#: "g/cm3", "1/min", "degC". Bare integers are rejected so that a header like
#: "Unnamed: 0" is never mistaken for a name plus a unit.
_UNIT_RE = re.compile(r"^([A-Za-z%\xb0\xb5][\w/\xb7%\xb0.^-]*|\d+/\w+)$")

_BRACKET_RE = re.compile(r"^(?P<name>.+?)\s*[\[(](?P<unit>[^\[\]()]+)[\])]$")


def looks_like_unit(token: str) -> bool:
    """Whether a trailing header token should be read as a unit."""
    if not token or token.isdigit():
        return False
    return bool(_UNIT_RE.match(token))


def split_header(header: object) -> tuple[str, str | None]:
    """Split a raw header into ``(name, unit)``; unit is ``None`` if absent."""
    text = " ".join(str(header).split())
    if not text:
        return "", None

    bracketed = _BRACKET_RE.match(text)
    if bracketed and looks_like_unit(bracketed["unit"].strip()):
        return bracketed["name"].strip(), bracketed["unit"].strip()

    head, _, tail = text.rpartition(" ")
    if head and looks_like_unit(tail):
        return head.strip(), tail.strip()
    return text, None


def is_index_artefact(header: object) -> bool:
    """Whether a header is an unnamed index column from a CSV round-trip."""
    return bool(_UNNAMED_RE.match(str(header).strip()))


def normalise_columns(headers: list[object]) -> dict[object, str]:
    """Map raw headers to unique snake_case names, preserving all information."""
    mapping: dict[object, str] = {}
    seen: dict[str, int] = {}
    for header in headers:
        base = snake_case(header) or "column"
        count = seen.get(base, 0)
        seen[base] = count + 1
        mapping[header] = base if count == 0 else f"{base}_{count + 1}"
    return mapping


def describe_columns(headers: list[object]) -> pd.DataFrame:
    """Build the curve metadata table: raw header, column name, curve, unit."""
    mapping = normalise_columns(headers)
    rows = []
    for header in headers:
        name, unit = split_header(header)
        rows.append(
            {
                "raw_header": str(header),
                "column_name": mapping[header],
                "curve": name,
                "unit": unit,
            }
        )
    return pd.DataFrame(rows)


@dataclass
class MissingnessAccumulator:
    """Accumulate null counts across chunks without holding the whole frame."""

    n_rows: int = 0
    n_missing: dict[str, int] = field(default_factory=dict)

    def update(self, chunk: pd.DataFrame) -> None:
        self.n_rows += len(chunk)
        for column, count in chunk.isna().sum().items():
            key = str(column)
            self.n_missing[key] = self.n_missing.get(key, 0) + int(count)

    def to_frame(self) -> pd.DataFrame:
        """Missingness percentage per column, worst first."""
        rows = [
            {
                "column_name": column,
                "n_missing": count,
                "n_rows": self.n_rows,
                "missing_pct": round(100.0 * count / self.n_rows, 2) if self.n_rows else 0.0,
            }
            for column, count in self.n_missing.items()
        ]
        frame = pd.DataFrame(
            rows, columns=["column_name", "n_missing", "n_rows", "missing_pct"]
        )
        return frame.sort_values(
            ["missing_pct", "column_name"], ascending=[False, True]
        ).reset_index(drop=True)


@dataclass
class DrillingLoad:
    """A materialised drilling frame plus its metadata."""

    frame: pd.DataFrame
    columns: pd.DataFrame
    missingness: pd.DataFrame

    @property
    def n_rows(self) -> int:
        return len(self.frame)

    @property
    def mean_missing_pct(self) -> float:
        if self.missingness.empty:
            return 0.0
        return float(self.missingness["missing_pct"].mean())


def read_raw_headers(path: str | Path) -> list[object]:
    """Read only the header row of the export."""
    return list(pd.read_csv(path, nrows=0).columns)


def _clean_chunk(
    chunk: pd.DataFrame,
    mapping: dict[object, str],
    index_name: str,
    index_kind: str,
) -> pd.DataFrame:
    chunk = chunk.rename(columns=mapping)

    for column in chunk.columns:
        if column == index_name:
            continue
        chunk[column] = pd.to_numeric(chunk[column], errors="coerce")

    if index_name in chunk.columns:
        if index_kind == "datetime":
            chunk[index_name] = pd.to_datetime(
                chunk[index_name], errors="coerce", format="ISO8601", utc=True
            )
        else:
            chunk[index_name] = pd.to_numeric(chunk[index_name], errors="coerce")
    return chunk


def iter_drilling_chunks(
    settings: Settings | None = None,
    *,
    path: str | Path | None = None,
    max_rows: int | None = None,
) -> Iterator[pd.DataFrame]:
    """Stream the drilling export in cleaned chunks.

    The file is hundreds of megabytes; it is never materialised whole here.
    Index-artefact columns are dropped, every other column is coerced to
    numeric, and the configured index column is parsed as datetime or float.
    """
    settings = settings or load_settings()
    source = Path(path) if path is not None else settings.drilling_path
    index_column = settings.drilling.index_column
    index_kind = settings.drilling.index_kind

    keep = [h for h in read_raw_headers(source) if not is_index_artefact(h)]
    if index_column not in keep:
        raise KeyError(
            f"Configured index_column {index_column!r} not in {source.name}. "
            f"First 15 columns present: {keep[:15]}"
        )
    mapping = normalise_columns(keep)
    index_name = mapping[index_column]

    emitted = 0
    with pd.read_csv(
        source,
        usecols=keep,
        chunksize=settings.drilling.chunksize,
        low_memory=False,
    ) as reader:
        for chunk in reader:
            if max_rows is not None and emitted >= max_rows:
                break
            if max_rows is not None:
                chunk = chunk.head(max_rows - emitted)
            emitted += len(chunk)
            yield _clean_chunk(chunk, mapping, index_name, index_kind)


def load_drilling_csv(
    settings: Settings | None = None,
    *,
    path: str | Path | None = None,
    max_rows: int | None = None,
) -> DrillingLoad:
    """Materialise the drilling export (or the first ``max_rows`` of it).

    Prefer :func:`iter_drilling_chunks` for the full file; this helper is for
    tests, EDA and the warehouse loader's bounded runs.
    """
    settings = settings or load_settings()
    source = Path(path) if path is not None else settings.drilling_path

    accumulator = MissingnessAccumulator()
    frames: list[pd.DataFrame] = []
    for chunk in iter_drilling_chunks(settings, path=source, max_rows=max_rows):
        accumulator.update(chunk)
        frames.append(chunk)

    frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    keep = [h for h in read_raw_headers(source) if not is_index_artefact(h)]
    return DrillingLoad(
        frame=frame,
        columns=describe_columns(keep),
        missingness=accumulator.to_frame(),
    )
