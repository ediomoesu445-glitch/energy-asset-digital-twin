"""Figures for unsupervised review.

With no labels, these plots *are* the evaluation. Three questions they have to
answer for a reviewer:

* Is the reconstruction-error threshold in a sensible place, or is it cutting
  through the middle of the normal distribution?
* Do the flagged spans land on things that look unusual in the raw channels?
* When the stuck-pipe heuristic fires, do torque, ROP and standpipe pressure
  actually move the way the signature claims?
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

FIG_DPI = 110

CHANNEL_COLOURS = {
    "hookload": "#1a237e",
    "standpipe_pressure": "#004d40",
    "surface_torque": "#4a148c",
    "rop": "#bf360c",
    "rpm": "#01579b",
    "mud_flow": "#33691e",
    "wob": "#880e4f",
    "mud_density": "#3e2723",
}


def _shade_events(ax, events: pd.DataFrame, colour: str = "#c62828") -> None:
    """Shade each event, and mark it with a line.

    An event lasting half a minute is roughly a thousandth of a pixel across a
    nineteen-day axis, so ``axvspan`` alone renders it invisible and the figure
    quietly claims to show something it does not. The vertical rule is what
    makes a short event legible at full-log zoom.
    """
    for _, event in events.iterrows():
        ax.axvspan(event["start"], event["end"], color=colour, alpha=0.25, lw=0)
        ax.axvline(event["start"], color=colour, lw=0.9, alpha=0.75)


def plot_error_distribution(
    train_errors: np.ndarray,
    all_errors: pd.Series,
    threshold: float,
    path: str | Path,
    *,
    in_regime: pd.Series | None = None,
) -> Path:
    """Reconstruction-error histograms with the training threshold marked.

    ``in_regime`` matters more than it looks. The autoencoder learns drilling,
    so tripping and circulating reconstruct terribly and ~74% of *all* scored
    bins clear the threshold. Quoting that number next to a 0.3% flag rate
    invites the wrong conclusion, since flags are confined to the regime the
    model was trained on. Both distributions are drawn, and the headline
    exceedance is the in-regime one.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scored = pd.to_numeric(all_errors, errors="coerce").dropna()
    regime = (
        pd.to_numeric(all_errors.where(in_regime), errors="coerce").dropna()
        if in_regime is not None
        else scored
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))

    positive = scored[scored > 0]
    bins = (
        np.logspace(np.log10(max(positive.min(), 1e-9)), np.log10(positive.max()), 80)
        if len(positive) > 1
        else 40
    )
    axes[0].hist(scored, bins=bins, alpha=0.35, color="#9e9e9e",
                 label=f"all scored bins ({len(scored):,})")
    axes[0].hist(regime, bins=bins, alpha=0.55, color="#b71c1c",
                 label=f"while drilling ({len(regime):,})")
    axes[0].hist(train_errors, bins=bins, alpha=0.75, color="#1b5e20",
                 label=f"train / normal ({len(train_errors):,})")
    axes[0].axvline(threshold, color="black", ls="--", lw=1.4,
                    label=f"threshold (p{99:g} of train) = {threshold:.4g}")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("reconstruction error (MSE per window, log)")
    axes[0].set_ylabel("bins")
    axes[0].set_title("Reconstruction error: train vs all", loc="left", fontsize=10)
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    ordered = np.sort(regime.to_numpy())
    axes[1].plot(np.linspace(0, 100, len(ordered)), ordered, lw=1.2, color="#0d47a1")
    axes[1].axhline(threshold, color="black", ls="--", lw=1.2)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("percentile of in-regime bins")
    axes[1].set_ylabel("reconstruction error (log)")
    axes[1].set_title(
        f"while drilling: {100 * (regime > threshold).mean():.2f}% exceed"
        f"   |   all bins: {100 * (scored > threshold).mean():.1f}% (mostly not drilling)",
        loc="left", fontsize=10,
    )
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_score_distributions(frame: pd.DataFrame, path: str | Path) -> Path:
    """Distribution of each detector's score, so their scales are comparable."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    panels = [
        ("iforest_score", "Isolation Forest score", "#1a237e"),
        ("ae_error", "Autoencoder error", "#b71c1c"),
        ("spc_max_sigma", "SPC max deviation (sigma)", "#004d40"),
        ("stuck_pipe_score", "Stuck-pipe score", "#4a148c"),
        ("combined_score", "Combined score", "#e65100"),
    ]
    available = [(c, label, colour) for c, label, colour in panels if c in frame.columns]

    fig, axes = plt.subplots(1, len(available), figsize=(3.1 * len(available), 3.6))
    if len(available) == 1:
        axes = [axes]
    for ax, (column, label, colour) in zip(axes, available, strict=True):
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        if values.empty:
            ax.set_visible(False)
            continue
        ax.hist(values, bins=60, color=colour, alpha=0.8)
        ax.set_yscale("log")
        ax.set_title(label, fontsize=9, loc="left")
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)
    fig.suptitle("Detector score distributions (log counts)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_channel_overlay(
    frame: pd.DataFrame,
    channels: list[str],
    events: pd.DataFrame,
    path: str | Path,
    *,
    title: str = "F-9A drilling channels with flagged events",
    max_points: int = 60_000,
) -> Path:
    """Channels over time with flagged spans shaded."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    plot_frame = frame
    if len(frame) > max_points:
        plot_frame = frame.iloc[:: max(len(frame) // max_points, 1)]

    present = [c for c in channels if c in plot_frame.columns]
    rows = len(present) + 1
    fig, axes = plt.subplots(rows, 1, figsize=(15, 1.7 * rows), sharex=True)

    for ax, channel in zip(axes[:-1], present, strict=True):
        ax.plot(
            plot_frame.index, plot_frame[channel], lw=0.5,
            color=CHANNEL_COLOURS.get(channel, "#37474f"),
        )
        _shade_events(ax, events)
        ax.set_ylabel(channel, fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.2)

    ax = axes[-1]
    if "combined_score" in plot_frame.columns:
        ax.plot(plot_frame.index, plot_frame["combined_score"], lw=0.6, color="#e65100")
    _shade_events(ax, events)
    ax.set_ylabel("combined\nscore", fontsize=7)
    ax.set_ylim(0, 1)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.2)
    ax.set_xlabel("time")

    fig.suptitle(f"{title}  ({len(events)} events shaded)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_stuck_pipe(
    frame: pd.DataFrame,
    path: str | Path,
    *,
    events: pd.DataFrame | None = None,
) -> Path:
    """The three signature channels and the score built from them."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    available = frame[frame[["surface_torque", "rop", "standpipe_pressure"]].notna().any(axis=1)]
    if available.empty:
        available = frame

    panels = [
        ("surface_torque", "surface torque (kN.m)", "#4a148c"),
        ("rop", "ROP (m/h)", "#bf360c"),
        ("standpipe_pressure", "standpipe pressure (kPa)", "#004d40"),
        ("stuck_pipe_score", "stuck-pipe score", "#c62828"),
    ]
    present = [p for p in panels if p[0] in available.columns]
    fig, axes = plt.subplots(len(present), 1, figsize=(15, 2.0 * len(present)), sharex=True)

    for ax, (column, label, colour) in zip(axes, present, strict=True):
        ax.plot(available.index, available[column], lw=0.6, color=colour)
        if events is not None and len(events):
            _shade_events(ax, events)
        ax.set_ylabel(label, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)
        if column == "stuck_pipe_score":
            ax.set_ylim(0, 1)

    fig.suptitle(
        "Stuck-pipe signature: rising torque + flat/falling ROP + rising standpipe pressure",
        fontsize=11,
    )
    axes[-1].set_xlabel("time")
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_event_zoom(
    frame: pd.DataFrame,
    event: pd.Series,
    channels: list[str],
    path: str | Path,
    *,
    pad_minutes: float = 20.0,
) -> Path:
    """Zoom on one event, with context either side.

    The full-log overlay proves an event exists; only this shows whether it
    looks like anything. Reviewing a lead means seeing the channels either side
    of it at a scale where a five-minute excursion is actually visible.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    pad = pd.Timedelta(minutes=pad_minutes)
    window = frame.loc[event["start"] - pad : event["end"] + pad]
    present = [c for c in channels if c in window.columns and window[c].notna().any()]

    rows = len(present) + 1
    fig, axes = plt.subplots(rows, 1, figsize=(13, 1.6 * rows), sharex=True)
    for ax, channel in zip(axes[:-1], present, strict=True):
        ax.plot(window.index, window[channel], lw=0.9,
                color=CHANNEL_COLOURS.get(channel, "#37474f"))
        ax.axvspan(event["start"], event["end"], color="#c62828", alpha=0.2, lw=0)
        ax.set_ylabel(channel, fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)

    ax = axes[-1]
    if "combined_score" in window.columns:
        ax.plot(window.index, window["combined_score"], lw=1.0, color="#e65100")
    ax.axvspan(event["start"], event["end"], color="#c62828", alpha=0.2, lw=0)
    ax.set_ylim(0, 1)
    ax.set_ylabel("combined score", fontsize=7)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25)
    ax.set_xlabel("time")

    fig.suptitle(
        f"Event {int(event['event_id'])}: {event['start']:%Y-%m-%d %H:%M:%S} "
        f"+{event['duration_min']:.1f} min   peak {event['peak_score']:.3f}   "
        f"detectors: {event['detectors']}",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return path
