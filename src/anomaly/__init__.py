"""Drilling anomaly detection: Isolation Forest, LSTM-autoencoder, SPC charts."""

from src.anomaly.autoencoder import LSTMAutoencoder, windows_from_runs
from src.anomaly.combine import (
    COMBINED_ONLY_LABEL,
    assign_event_ids,
    combine_scores,
    detector_agreement,
    label_events,
    normalise_score,
    summarise_events,
)
from src.anomaly.features import (
    CHANNELS,
    TIER_A,
    TIER_B,
    DrillingFeatures,
    build_features,
    chronological_train_mask,
    contiguous_blocks,
    resample_channels,
)
from src.anomaly.isolation import IsolationForestDetector
from src.anomaly.pipeline import AnomalyRun, detect_anomalies, run_detection
from src.anomaly.spc import ewma_chart, rolling_control_chart, spc_flag, spc_scores
from src.anomaly.stuck_pipe import (
    rolling_slope,
    slope_scales,
    stuck_pipe_flag,
    stuck_pipe_score,
)

__all__ = [
    "CHANNELS",
    "TIER_A",
    "TIER_B",
    "AnomalyRun",
    "DrillingFeatures",
    "IsolationForestDetector",
    "LSTMAutoencoder",
    "assign_event_ids",
    "build_features",
    "chronological_train_mask",
    "COMBINED_ONLY_LABEL",
    "combine_scores",
    "contiguous_blocks",
    "detect_anomalies",
    "detector_agreement",
    "ewma_chart",
    "label_events",
    "normalise_score",
    "resample_channels",
    "rolling_control_chart",
    "rolling_slope",
    "run_detection",
    "slope_scales",
    "spc_flag",
    "spc_scores",
    "stuck_pipe_flag",
    "stuck_pipe_score",
    "summarise_events",
    "windows_from_runs",
]
