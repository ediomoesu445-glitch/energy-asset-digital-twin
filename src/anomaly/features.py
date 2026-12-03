"""Feature assembly for drilling anomaly detection.

The F-9A export is not a tidy matrix and pretending otherwise produces
nonsense. Three properties drive everything here, all measured rather than
assumed:

**Channels are interleaved across rows.** Only 4.7% of the 419,747 raw rows
carry all eight requested channels, in 19,786 fragments of one to three rows,
because several logging systems write to different rows of the same file.
Resampling onto a common grid repairs the interleaving.

**Two of the channels are genuinely sparse.** After resampling, joint
availability plateaus at 15.7% and stays there at 10s, 30s, 60s and 300s bins
alike, so this is not a grid artefact. Standpipe pressure and surface torque
exist for ~15.7% of wall-clock, in 12 contiguous blocks (longest 14.7 h),
because those sensors are live exactly when circulating and rotating. Hence
two tiers: the dense six everywhere, all eight inside the blocks.

**Most of the log is not drilling.** Filtering the dense-six bins to on-bottom
rotary drilling takes 163,463 bins down to 12,509 (34.7 h). That filtered pool
is what "normal" means for the autoencoder.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features.quality import mask_implausible, mask_stuck_values

TIME = "time_s"
DEFAULT_BIN = "10s"

#: Logical channel -> column in ``drilling_timeseries``. Chosen by lowest
#: observed missingness among the curves matching each concept; see
#: ``src.features.drilling.resolve_channels``.
CHANNELS: dict[str, str] = {
    "hookload": "weight_on_hook_kkgf",
    "standpipe_pressure": "average_standpipe_pressure_kpa",
    "surface_torque": "average_surface_torque_kn_m",
    "rop": "rate_of_penetration_m_h",
    "rpm": "averaged_rpm_rpm",
    "mud_flow": "flow_pumps_l_min",
    "wob": "averaged_wob_kkgf",
    "mud_density": "mud_density_in_g_cm3",
}

#: Depth channels, needed to decide whether the bit is on bottom.
DEPTH_CHANNELS: dict[str, str] = {
    "hole_depth": "total_depth_m",
    "bit_depth": "bit_depth_m",
}

#: Present across ~99.7% of ten-second bins.
TIER_A: tuple[str, ...] = ("hookload", "rop", "rpm", "mud_flow", "wob", "mud_density")

#: Adds the two block-sparse channels; complete in ~15.7% of bins.
TIER_B: tuple[str, ...] = (*TIER_A, "standpipe_pressure", "surface_torque")

#: Thresholds defining on-bottom rotary drilling.
ON_BOTTOM_TOLERANCE_M = 0.5
MIN_RPM = 5.0
MIN_FLOW_L_MIN = 100.0
MIN_WOB_KKGF = 0.5


@dataclass
class DrillingFeatures:
    """Resampled, masked drilling channels plus the regime masks."""

    frame: pd.DataFrame
    tier_a: list[str]
    tier_b: list[str]

    @property
    def n_bins(self) -> int:
        return len(self.frame)

    def tier_a_complete(self) -> pd.Series:
        return self.frame[self.tier_a].notna().all(axis=1)

    def tier_b_complete(self) -> pd.Series:
        return self.frame[self.tier_b].notna().all(axis=1)

    def normal_pool(self) -> pd.Series:
        """Bins usable as "normal drilling"."""
        return self.tier_a_complete() & self.frame["is_on_bottom"]


def load_drilling_frame(
    con,
    *,
    channels: dict[str, str] | None = None,
    depths: dict[str, str] | None = None,
    table: str = "drilling_timeseries",
) -> pd.DataFrame:
    """Read the channel columns out of the warehouse, oldest first."""
    channels = channels or CHANNELS
    depths = depths or DEPTH_CHANNELS
    columns = [*channels.values(), *depths.values()]
    selected = ", ".join(f'"{name}"' for name in columns)
    frame = con.execute(
        f'SELECT "{TIME}", {selected} FROM "{table}" ORDER BY "{TIME}"'
    ).fetch_df()
    return frame


def resample_channels(
    raw: pd.DataFrame,
    *,
    bin_size: str = DEFAULT_BIN,
    channels: dict[str, str] | None = None,
    depths: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Put every channel on one time grid, under logical names.

    Duplicate and null timestamps are dropped first: the full table carries 2
    nulls and 43 duplicates, and a duplicated index silently breaks the
    rolling windows every detector downstream depends on.
    """
    channels = channels or CHANNELS
    depths = depths or DEPTH_CHANNELS

    frame = raw.dropna(subset=[TIME]).copy()
    frame = frame.drop_duplicates(subset=[TIME], keep="first")
    frame = frame.sort_values(TIME).set_index(TIME)

    rename = {source: name for name, source in {**channels, **depths}.items()}
    frame = frame[list(rename)].rename(columns=rename)
    frame = frame.apply(pd.to_numeric, errors="coerce")
    return frame.resample(bin_size).mean()


def add_regime_flags(frame: pd.DataFrame) -> pd.DataFrame:
    """Add ``is_on_bottom`` and the component conditions behind it.

    On bottom means the bit has reached the bottom of the hole; drilling means
    it is also rotating, circulating and loaded. Keeping the components as
    columns makes a flagged event explainable rather than a bare boolean.
    """
    result = frame.copy()
    if {"bit_depth", "hole_depth"} <= set(result.columns):
        result["is_on_bottom"] = result["bit_depth"] >= (
            result["hole_depth"] - ON_BOTTOM_TOLERANCE_M
        )
    else:
        result["is_on_bottom"] = False
    result["is_rotating"] = result.get("rpm", pd.Series(index=result.index)) > MIN_RPM
    result["is_circulating"] = (
        result.get("mud_flow", pd.Series(index=result.index)) > MIN_FLOW_L_MIN
    )
    result["is_loaded"] = result.get("wob", pd.Series(index=result.index)) > MIN_WOB_KKGF
    result["is_drilling"] = (
        result["is_on_bottom"]
        & result["is_rotating"]
        & result["is_circulating"]
        & result["is_loaded"]
    )
    for column in ("is_on_bottom", "is_rotating", "is_circulating", "is_loaded",
                   "is_drilling"):
        result[column] = result[column].fillna(value=False).astype(bool)
    return result


def build_features(
    raw: pd.DataFrame,
    *,
    bin_size: str = DEFAULT_BIN,
    channels: dict[str, str] | None = None,
    mask_out_of_range: bool = True,
    mask_stuck: bool = True,
) -> DrillingFeatures:
    """Resample, mask bad values and flag the drilling regime.

    Two kinds of bad value, caught separately because they fail differently:

    ``mask_out_of_range``
        Physically impossible readings - ROP above 500 m/h, negative torque.
        11.3% of bins.
    ``mask_stuck``
        Readings that are present, in range, and stale. ROP sits in constant
        runs for 91.3% of its non-null bins, the longest holding 42.780 m/h
        for 182.8 hours while hookload and bit depth move underneath it. The
        range check passes every one of them.

        This costs coverage and is worth it: tier-A completeness falls from
        89.5% to 7.9%, but the pool that is actually scored - complete *and*
        on-bottom drilling - only falls from 36.2 to 27.7 hours, because 97.7%
        of held ROP occurs off bottom where it means nothing anyway. What it
        buys is that the remaining 23.5% of drilling bins that carried a stale
        ROP no longer teach the detectors a constant.
    """
    channels = channels or CHANNELS
    frame = resample_channels(raw, bin_size=bin_size, channels=channels)
    if mask_out_of_range:
        # Channel names are already logical here, so the mapping is identity.
        frame = mask_implausible(frame, {name: name for name in frame.columns})
    if mask_stuck:
        frame = mask_stuck_values(frame)
    frame = add_regime_flags(frame)
    return DrillingFeatures(
        frame=frame,
        tier_a=[c for c in TIER_A if c in frame.columns],
        tier_b=[c for c in TIER_B if c in frame.columns],
    )


def contiguous_blocks(mask: pd.Series, *, min_length: int = 1) -> list[tuple[int, int]]:
    """Start and end positions of each contiguous run of True.

    Used to segment the log where a tier is complete. Nothing is ever
    interpolated across a block boundary: the EDA showed missingness here is
    block-structured (whole windows where surface logging stopped) and a fill
    across one fabricates a flat line that reads as calm drilling.
    """
    values = np.asarray(mask.fillna(value=False), dtype=bool)
    if not values.any():
        return []
    positions = np.flatnonzero(values)
    breaks = np.flatnonzero(np.diff(positions) > 1)
    starts = np.r_[positions[0], positions[breaks + 1]]
    ends = np.r_[positions[breaks], positions[-1]]
    return [
        (int(s), int(e)) for s, e in zip(starts, ends, strict=True)
        if (e - s + 1) >= min_length
    ]


def chronological_split_masks(
    eligible: pd.Series, *, fit_fraction: float = 0.6
) -> tuple[pd.Series, pd.Series]:
    """Split the eligible pool into a fitting part and a calibration part.

    Both chronological, fitting first. The split exists because a threshold
    taken from the data a model was fitted to is optimistic, and the two
    detectors are optimistic by very different amounts: on this log both hit
    1.0% on their fit split by construction, but on unseen normal drilling the
    Isolation Forest flags 4.21% and the autoencoder 33.44%, whose median
    reconstruction error is 8.2x higher than on its own training window.

    Calibrating on data the model has never seen puts every detector on the
    same footing, which is what makes a weighted combination of them mean
    anything.
    """
    fit = chronological_train_mask(eligible, train_fraction=fit_fraction)
    calibration = eligible.fillna(value=False).astype(bool) & ~fit
    return fit, calibration


def chronological_train_mask(
    eligible: pd.Series, *, train_fraction: float = 0.6
) -> pd.Series:
    """The earliest ``train_fraction`` of eligible bins.

    CLAUDE.md rule 2 applies to unsupervised work too: taking a random subset
    of "normal" bins for training would let the model see the same minute from
    both sides of its own evaluation.
    """
    if not 0.0 < train_fraction < 1.0:
        raise ValueError(f"train_fraction must be in (0, 1), got {train_fraction}")
    flags = eligible.fillna(value=False).astype(bool)
    positions = np.flatnonzero(flags.to_numpy())
    cutoff = int(len(positions) * train_fraction)
    train = pd.Series(False, index=eligible.index)
    if cutoff:
        train.iloc[positions[:cutoff]] = True
    return train
