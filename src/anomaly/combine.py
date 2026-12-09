"""Combine detector scores and collapse flagged bins into reviewable events.

Four detectors on different scales (an Isolation Forest margin, a
reconstruction error, a fraction of control charts, a geometric mean of slopes)
cannot be added as they stand. Each is first mapped onto [0, 1] by its own
**training** distribution, so "1.0" means "as extreme as the worst thing seen
during normal drilling" for every detector alike.

The output an engineer actually uses is the event table, not the per-bin
series. Nobody reviews 163,000 rows; they review a dozen spans with a start, a
duration, a peak score and which detectors agreed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.anomaly.features import contiguous_blocks

#: Default weights. The Isolation Forest and the autoencoder carry the most
#: because they see all channels jointly; SPC is corroboration; the stuck-pipe
#: term is narrow but highly specific, so it is worth as much as the AE when it
#: does fire.
#: Label for a bin flagged by the combined score with no single detector over
#: its own threshold. Named because the dashboard banner shows it too, and the
#: two must not drift into saying different things about the same state.
COMBINED_ONLY_LABEL = "combined-score only"

DEFAULT_WEIGHTS: dict[str, float] = {
    "iforest": 0.3,
    "autoencoder": 0.3,
    "spc": 0.15,
    "stuck_pipe": 0.25,
}


def normalise_score(
    score: pd.Series,
    *,
    reference: np.ndarray | pd.Series | None = None,
    lower_quantile: float = 0.5,
    upper_quantile: float = 0.999,
) -> pd.Series:
    """Map a raw score onto [0, 1] using the training distribution.

    The median anchors zero and a high quantile anchors one, so the scale is
    robust to the long right tail every one of these detectors has. Values
    beyond the reference range clip rather than run away.
    """
    values = pd.to_numeric(score, errors="coerce")
    basis = values if reference is None else pd.Series(np.asarray(reference, float))
    basis = basis.dropna()
    if basis.empty:
        return pd.Series(0.0, index=score.index, name=score.name)

    low = float(basis.quantile(lower_quantile))
    high = float(basis.quantile(upper_quantile))
    if not np.isfinite(high - low) or high <= low:
        return pd.Series(0.0, index=score.index, name=score.name)
    return ((values - low) / (high - low)).clip(0.0, 1.0)


def combine_scores(
    components: dict[str, pd.Series],
    *,
    weights: dict[str, float] | None = None,
) -> pd.Series:
    """Weighted mean of the normalised components, over whichever are present.

    Weights are renormalised across the components that actually have a value
    at each bin, so a stretch with no standpipe pressure (and therefore no
    stuck-pipe term) is not penalised into a low score by the missing term.
    """
    weights = weights or DEFAULT_WEIGHTS
    if not components:
        return pd.Series(dtype=float, name="combined_score")

    index = next(iter(components.values())).index
    weighted = pd.DataFrame(index=index)
    mass = pd.DataFrame(index=index)

    for name, series in components.items():
        weight = float(weights.get(name, 0.0))
        if weight <= 0:
            continue
        values = pd.to_numeric(series, errors="coerce")
        weighted[name] = values.fillna(0.0) * weight
        mass[name] = values.notna().astype(float) * weight

    if weighted.empty:
        return pd.Series(0.0, index=index, name="combined_score")

    total_mass = mass.sum(axis=1).replace(0.0, np.nan)
    combined = (weighted.sum(axis=1) / total_mass).fillna(0.0)
    return combined.clip(0.0, 1.0).rename("combined_score")


def label_events(
    flag: pd.Series,
    *,
    min_bins: int = 3,
    bin_seconds: float = 10.0,
) -> pd.DataFrame:
    """Collapse contiguous flagged bins into events.

    Args:
        flag: Boolean series indexed by time.
        min_bins: Runs shorter than this are dropped as noise.
        bin_seconds: Used to report duration in minutes.

    Returns:
        One row per event: start, end, duration, and the bin positions, ready
        to be joined back to whatever context the reviewer wants.
    """
    mask = flag.fillna(value=False).astype(bool)
    blocks = contiguous_blocks(mask, min_length=min_bins)
    rows = []
    for event_id, (start, stop) in enumerate(blocks, start=1):
        rows.append(
            {
                "event_id": event_id,
                "start": mask.index[start],
                "end": mask.index[stop],
                "n_bins": stop - start + 1,
                "duration_min": round((stop - start + 1) * bin_seconds / 60.0, 2),
                "start_pos": start,
                "end_pos": stop,
            }
        )
    return pd.DataFrame(
        rows,
        columns=["event_id", "start", "end", "n_bins", "duration_min",
                 "start_pos", "end_pos"],
    )


def assign_event_ids(events: pd.DataFrame, index: pd.Index) -> pd.Series:
    """Map each bin to its event id, 0 where the bin is not in any event."""
    ids = pd.Series(0, index=index, dtype=int, name="event_id")
    for _, event in events.iterrows():
        ids.iloc[int(event["start_pos"]) : int(event["end_pos"]) + 1] = int(
            event["event_id"]
        )
    return ids


def summarise_events(
    events: pd.DataFrame,
    frame: pd.DataFrame,
    *,
    score_column: str = "combined_score",
    detector_columns: tuple[str, ...] = (
        "iforest_flag",
        "ae_flag",
        "spc_flag",
        "stuck_pipe_flag",
    ),
) -> pd.DataFrame:
    """Add peak score and which detectors fired to each event."""
    if events.empty:
        return events

    rows = []
    for _, event in events.iterrows():
        window = frame.iloc[int(event["start_pos"]) : int(event["end_pos"]) + 1]
        record = event.to_dict()
        record["peak_score"] = round(float(window[score_column].max()), 4)
        record["mean_score"] = round(float(window[score_column].mean()), 4)
        fired = [
            column.replace("_flag", "")
            for column in detector_columns
            if column in window.columns and bool(window[column].any())
        ]
        # An event can exist with no detector flag. The combined score is a
        # weighted mean of *continuous* normalised scores, so several detectors
        # can each run warm without any of them crossing its own binary
        # threshold. That is a legitimate lead and a weaker one, and labelling
        # it "none" reads like a bug rather than the distinction it is.
        record["detectors"] = "+".join(fired) if fired else COMBINED_ONLY_LABEL
        record["n_detectors"] = len(fired)
        if "is_on_bottom" in window.columns:
            record["on_bottom_frac"] = round(float(window["is_on_bottom"].mean()), 3)
        rows.append(record)

    result = pd.DataFrame(rows).drop(columns=["start_pos", "end_pos"])
    return result.sort_values("peak_score", ascending=False).reset_index(drop=True)


def detector_agreement(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    """Pairwise Jaccard overlap between detector flags.

    With no labels this is the closest thing to validation available:
    independent detectors agreeing well above their base rates is evidence the
    structure is in the data rather than in one model's quirks.
    """
    present = [c for c in columns if c in frame.columns]
    rows = []
    for i, left in enumerate(present):
        for right in present[i + 1 :]:
            a = frame[left].fillna(value=False).astype(bool)
            b = frame[right].fillna(value=False).astype(bool)
            union = int((a | b).sum())
            intersection = int((a & b).sum())
            rows.append(
                {
                    "detector_a": left.replace("_flag", ""),
                    "detector_b": right.replace("_flag", ""),
                    "rate_a": round(float(a.mean()), 4),
                    "rate_b": round(float(b.mean()), 4),
                    "both": intersection,
                    "jaccard": round(intersection / union, 4) if union else 0.0,
                    # If the detectors were independent, this is what overlap
                    # you would expect by chance alone.
                    "expected_by_chance": round(float(a.mean() * b.mean() * len(a)), 1),
                }
            )
    return pd.DataFrame(rows)
