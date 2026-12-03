"""``detect_anomalies(well_id)``: the single entry point.

Two tiers, for the reason established in the EDA: the dense six channels cover
99.7% of ten-second bins, while standpipe pressure and surface torque exist for
only 15.7% of wall-clock, in 12 contiguous blocks.

* **Tier A** (hookload, ROP, RPM, mud flow, WOB, mud density) feeds the
  Isolation Forest, the autoencoder and the SPC charts, across the whole log.
* **Tier B** adds standpipe pressure and surface torque, and exists so the
  stuck-pipe signature has its real inputs. It runs only inside the blocks.

Everything trainable is fitted on normal drilling from the chronologically
earliest 60% of that pool, and scored across the whole log.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.anomaly.autoencoder import LSTMAutoencoder
from src.anomaly.combine import (
    DEFAULT_WEIGHTS,
    assign_event_ids,
    combine_scores,
    detector_agreement,
    label_events,
    normalise_score,
    summarise_events,
)
from src.anomaly.features import (
    DEFAULT_BIN,
    TIER_A,
    build_features,
    chronological_split_masks,
    load_drilling_frame,
)
from src.anomaly.isolation import IsolationForestDetector
from src.anomaly.plots import (
    plot_channel_overlay,
    plot_error_distribution,
    plot_event_zoom,
    plot_score_distributions,
    plot_stuck_pipe,
)
from src.anomaly.spc import calibrate_spc_threshold, spc_flag, spc_scores
from src.anomaly.stuck_pipe import slope_scales, stuck_pipe_flag, stuck_pipe_score
from src.config import Settings, load_settings
from src.forecasting.registry import model_dir
from src.ingestion.warehouse import connect

DETECTOR_FLAGS = ("iforest_flag", "ae_flag", "spc_flag", "stuck_pipe_flag")


@dataclass
class AnomalyRun:
    """Per-bin scores plus everything needed to review them."""

    well_id: str
    frame: pd.DataFrame
    events: pd.DataFrame
    agreement: pd.DataFrame
    figures: dict[str, Path] = field(default_factory=dict)
    n_train_bins: int = 0
    n_calibration_bins: int = 0
    calibrated_rates: dict[str, float] = field(default_factory=dict)
    ae_threshold: float = float("nan")
    iforest_threshold: float = float("nan")
    output_directory: Path | None = None


def _resolve_well(well_id: str | None, settings: Settings) -> str:
    """Check the requested well is the one the drilling table actually holds.

    ``drilling_timeseries`` carries no well column (it is a single-well
    export) so an unrecognised id must raise rather than silently score the
    wrong well.
    """
    configured = settings.drilling.well_name
    if well_id is None:
        return configured
    if str(well_id).strip().casefold() != configured.strip().casefold():
        raise ValueError(
            f"No drilling log for well {well_id!r}. The configured drilling "
            f"export is {configured!r} (see config.toml [drilling]). "
            "The warehouse holds one well's log, not a multi-well table."
        )
    return configured


def run_detection(
    well_id: str | None = None,
    *,
    settings: Settings | None = None,
    bin_size: str = DEFAULT_BIN,
    contamination: float = 0.01,
    ae_percentile: float = 99.0,
    ae_window_seconds: float = 300.0,
    slope_window_seconds: float = 300.0,
    ae_epochs: int = 40,
    restrict_to_drilling: bool = True,
    fit_fraction: float = 0.6,
    target_flag_rate: float = 0.01,
    weights: dict[str, float] | None = None,
    combined_threshold: float = 0.5,
    min_event_bins: int = 3,
    make_plots: bool = True,
    figure_dir: str | Path | None = None,
) -> AnomalyRun:
    """Fit every detector, score the whole log and collapse flags into events."""
    settings = settings or load_settings()
    well = _resolve_well(well_id, settings)

    con = connect(settings, read_only=True)
    try:
        raw = load_drilling_frame(con)
    finally:
        con.close()

    features = build_features(raw, bin_size=bin_size)
    frame = features.frame.copy()
    tier_a = features.tier_a

    # Window lengths are specified in seconds and converted here, so changing
    # the grid does not silently change what a "window" means.
    bin_seconds = pd.Timedelta(bin_size).total_seconds()
    ae_window = max(int(round(ae_window_seconds / bin_seconds)), 2)
    slope_window = max(int(round(slope_window_seconds / bin_seconds)), 3)

    # Fitting and calibration are separate, chronological splits of the normal
    # pool. A threshold taken from the data a model was fitted to is optimistic,
    # and by wildly different amounts per detector: on this log both reproduce
    # their 1% target on the fit split by construction, while on unseen normal
    # drilling the forest flags 4.21% and the autoencoder 33.44%. Calibrating
    # on unseen data is what makes a weighted combination of them meaningful.
    normal = features.normal_pool()
    train_mask, calibration_mask = chronological_split_masks(
        normal, fit_fraction=fit_fraction
    )
    train = frame.loc[train_mask]
    calibration = frame.loc[calibration_mask]
    if train.empty:
        raise ValueError("No normal-drilling bins available to train on")
    if calibration.empty:
        raise ValueError(
            "No calibration bins left over; lower fit_fraction so some normal "
            "drilling stays unseen for threshold setting"
        )
    achieved: dict[str, float] = {}

    # -- Isolation Forest, Tier A -----------------------------------------
    forest = IsolationForestDetector(tier_a, contamination=contamination).fit(train)
    achieved["iforest"] = forest.calibrate(calibration, target_rate=target_flag_rate)
    frame["iforest_score"] = forest.score(frame)
    frame["iforest_flag"] = forest.flag(frame)

    # -- LSTM autoencoder, Tier A -----------------------------------------
    autoencoder = LSTMAutoencoder(
        tier_a, window=ae_window, epochs=ae_epochs, percentile=ae_percentile
    ).fit(train)
    achieved["autoencoder"] = autoencoder.calibrate(
        calibration, target_rate=target_flag_rate
    )
    frame["ae_error"] = autoencoder.reconstruction_error(frame)
    frame["ae_flag"] = autoencoder.flag(frame)

    # -- SPC, Tier A -------------------------------------------------------
    charts = spc_scores(frame, tier_a)
    frame = pd.concat([frame, charts], axis=1)
    spc_threshold = calibrate_spc_threshold(
        charts.loc[calibration_mask], target_rate=target_flag_rate
    )
    frame["spc_flag"] = spc_flag(charts, threshold=spc_threshold)
    achieved["spc"] = float(
        frame.loc[calibration_mask, "spc_flag"].mean()
    )

    # -- Stuck pipe, Tier B ------------------------------------------------
    has_tier_b = {"surface_torque", "standpipe_pressure"} <= set(frame.columns)
    if has_tier_b:
        scales = slope_scales(train, window=slope_window)
        signature = stuck_pipe_score(frame, scales, window=slope_window)
        frame = pd.concat([frame, signature], axis=1)
        frame["stuck_pipe_flag"] = stuck_pipe_flag(signature)
    else:
        frame["stuck_pipe_score"] = float("nan")
        frame["stuck_pipe_flag"] = False

    frame["tier_a_complete"] = features.tier_a_complete()
    frame["tier_b_complete"] = features.tier_b_complete()

    # -- combine -----------------------------------------------------------
    train_rows = frame.loc[train_mask]
    components = {
        "iforest": normalise_score(
            frame["iforest_score"], reference=train_rows["iforest_score"]
        ),
        "autoencoder": normalise_score(
            frame["ae_error"], reference=train_rows["ae_error"]
        ),
        "spc": frame["spc_fraction"].clip(0.0, 1.0),
        "stuck_pipe": frame["stuck_pipe_score"],
    }
    frame["combined_score"] = combine_scores(components, weights=weights or DEFAULT_WEIGHTS)

    # The detectors learned what *drilling* looks like. Scored against tripping
    # or circulating they fire on almost everything -- correctly, since that is
    # unfamiliar, but uselessly, since it is not a fault. Scores stay populated
    # everywhere for inspection; the actionable flags are confined to the
    # regime the models were actually trained on.
    in_regime = (
        frame["is_drilling"] if restrict_to_drilling
        else pd.Series(True, index=frame.index)
    )
    frame["in_regime"] = in_regime
    for column in DETECTOR_FLAGS:
        frame[column] = frame[column] & in_regime
    frame["combined_flag"] = (frame["combined_score"] >= combined_threshold) & in_regime

    events = label_events(
        frame["combined_flag"], min_bins=min_event_bins, bin_seconds=bin_seconds
    )
    frame["event_id"] = assign_event_ids(events, frame.index)
    events = summarise_events(events, frame)
    agreement = detector_agreement(frame, DETECTOR_FLAGS)

    run = AnomalyRun(
        well_id=well,
        frame=frame,
        events=events,
        agreement=agreement,
        n_train_bins=int(train_mask.sum()),
        n_calibration_bins=int(calibration_mask.sum()),
        calibrated_rates=achieved,
        ae_threshold=autoencoder.threshold_,
        iforest_threshold=forest.threshold_,
    )

    if make_plots:
        base = Path(figure_dir) if figure_dir else settings.root / "notebooks" / "figs"
        run.figures = {
            "error_distribution": plot_error_distribution(
                autoencoder.train_errors_, frame["ae_error"], autoencoder.threshold_,
                base / "anomaly_01_reconstruction_error.png",
                in_regime=in_regime,
            ),
            "score_distributions": plot_score_distributions(
                frame, base / "anomaly_02_score_distributions.png"
            ),
            "channels": plot_channel_overlay(
                frame, list(TIER_A), events, base / "anomaly_03_channels_flagged.png"
            ),
        }
        if has_tier_b:
            run.figures["stuck_pipe"] = plot_stuck_pipe(
                frame, base / "anomaly_04_stuck_pipe.png", events=events
            )
        if len(events):
            run.figures["top_event"] = plot_event_zoom(
                frame, events.iloc[0], list(TIER_A),
                base / "anomaly_05_top_event.png",
            )

    # Scoring the full log costs the better part of an hour, so the result is
    # written down rather than recomputed every time a figure needs redrawing.
    directory = model_dir(well, settings) / "anomaly"
    directory.mkdir(parents=True, exist_ok=True)
    try:
        frame.to_parquet(directory / "scores.parquet")
    except Exception:  # noqa: BLE001 - an optional artefact is never fatal
        frame.to_csv(directory / "scores.csv")
    events.to_csv(directory / "events.csv", index=False)
    agreement.to_csv(directory / "detector_agreement.csv", index=False)
    run.output_directory = directory

    return run


def detect_anomalies(well_id: str | None = None, **kwargs) -> pd.DataFrame:
    """Score a well's drilling log for anomalies.

    Args:
        well_id: Wellbore name. Defaults to the configured drilling export.
        **kwargs: Forwarded to :func:`run_detection`.

    Returns:
        One row per time bin, indexed by timestamp, carrying the drilling
        channels, the regime flags (``is_on_bottom``, ``is_drilling``,
        ``tier_a_complete``, ``tier_b_complete``), each detector's score and
        flag, the ``combined_score``/``combined_flag`` and an ``event_id``
        (0 where the bin belongs to no event).

        The event table, detector-agreement table and figure paths are attached
        as ``.attrs["events"]``, ``.attrs["agreement"]`` and
        ``.attrs["figures"]``.

    Note:
        The autoencoder is trained on on-bottom rotary drilling only, so
        tripping, connections and circulating score as unfamiliar. That is
        correct (they are not drilling) but they are not faults either, which
        is why ``is_on_bottom`` ships as a column rather than being filtered
        away silently.
    """
    run = run_detection(well_id, **kwargs)
    frame = run.frame
    frame.attrs["events"] = run.events
    frame.attrs["agreement"] = run.agreement
    frame.attrs["figures"] = run.figures
    frame.attrs["well_id"] = run.well_id
    frame.attrs["ae_threshold"] = run.ae_threshold
    frame.attrs["iforest_threshold"] = run.iforest_threshold
    frame.attrs["n_train_bins"] = run.n_train_bins
    frame.attrs["n_calibration_bins"] = run.n_calibration_bins
    frame.attrs["calibrated_rates"] = run.calibrated_rates
    return frame
