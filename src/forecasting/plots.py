"""Actual-versus-predicted figures.

The multi-step panel is drawn as a rolling-origin fan rather than a single
line: each origin contributes its own 90-day trajectory, so you can see the
forecasts repeatedly diverge from and re-anchor to the truth. Averaging them
into one line would hide exactly the behaviour worth looking at.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from src.forecasting.base import DATE, TARGET  # noqa: E402

FIG_DPI = 110

_PALETTE = [
    "#1b5e20",
    "#0d47a1",
    "#b71c1c",
    "#4a148c",
    "#e65100",
    "#00695c",
    "#37474f",
]


def _colours(names) -> dict[str, str]:
    return {name: _PALETTE[i % len(_PALETTE)] for i, name in enumerate(names)}



def _limit_to_data(ax, actual: pd.DataFrame, series: list) -> None:
    """Scale to the truth, not to a diverging model.

    A recursive forecast that blows up (the LSTM reaches 15,000 Sm3/d here)
    would otherwise compress every other model into a flat line at the bottom
    of the axes. The divergence is still visible as a line leaving the frame,
    and the count of clipped series is annotated so nothing is hidden.
    """
    ceiling = float(np.nanpercentile(actual[TARGET].to_numpy(float), 99)) * 1.6
    if not np.isfinite(ceiling) or ceiling <= 0:
        return
    clipped = sum(1 for values in series if np.nanmax(values) > ceiling)
    ax.set_ylim(0, ceiling)
    if clipped:
        ax.text(
            0.995, 0.94, f"{clipped} series exceeds axis and is clipped",
            transform=ax.transAxes, ha="right", fontsize=8, color="#b71c1c",
        )


def plot_actual_vs_predicted(
    well_id: str,
    one_step: pd.DataFrame | None,
    multi_step: pd.DataFrame | None,
    actual: pd.DataFrame,
    path: str | Path,
    *,
    train_tail: pd.DataFrame | None = None,
) -> Path:
    """Two-panel figure: one-step predictions above, rolling forecasts below.

    Args:
        well_id: Wellbore name, for the title.
        one_step: Long predictions frame from ``evaluate_one_step``.
        multi_step: Long predictions frame from ``evaluate_multi_step``.
        actual: Hold-out rows carrying ``DATEPRD`` and the target.
        path: Where to write the PNG.
        train_tail: Optional trailing training rows, drawn for context.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    has_multi = multi_step is not None and len(multi_step) > 0
    n_panels = 2 if has_multi else 1
    fig, axes = plt.subplots(n_panels, 1, figsize=(14, 5.0 * n_panels), sharex=True)
    if n_panels == 1:
        axes = [axes]

    # -- panel 1: one step ahead ------------------------------------------
    ax = axes[0]
    if train_tail is not None and len(train_tail):
        ax.plot(
            train_tail[DATE], train_tail[TARGET], color="#9e9e9e", lw=1.0,
            label="train (context)",
        )
    ax.plot(actual[DATE], actual[TARGET], color="black", lw=1.4, label="actual", zorder=5)

    if one_step is not None and len(one_step):
        names = list(dict.fromkeys(one_step["model"]))
        colours = _colours(names)
        for name in names:
            group = one_step[one_step["model"] == name].sort_values(DATE)
            ax.plot(
                group[DATE], group["y_pred"], lw=0.9, alpha=0.85,
                color=colours[name], label=name,
            )
    _limit_to_data(
        ax,
        actual,
        [one_step[one_step["model"] == n]["y_pred"].to_numpy(float) for n in names]
        if one_step is not None and len(one_step)
        else [],
    )
    ax.set_ylabel("BORE_OIL_VOL (Sm3/d)")
    ax.set_title(f"{well_id} - one step ahead (yesterday's truth available)", loc="left")
    ax.legend(fontsize=8, ncol=4)
    ax.grid(alpha=0.25)

    # -- panel 2: rolling-origin forecasts --------------------------------
    if has_multi:
        ax = axes[1]
        ax.plot(
            actual[DATE], actual[TARGET], color="black", lw=1.4, label="actual", zorder=5
        )
        names = list(dict.fromkeys(multi_step["model"]))
        colours = _colours(names)
        for name in names:
            group = multi_step[multi_step["model"] == name]
            first = True
            for _, run in group.groupby("origin", sort=True):
                run = run.sort_values(DATE)
                ax.plot(
                    run[DATE], run["y_pred"], lw=0.9, alpha=0.55, color=colours[name],
                    label=name if first else None,
                )
                first = False
        _limit_to_data(
            ax,
            actual,
            [multi_step[multi_step["model"] == n]["y_pred"].to_numpy(float) for n in names],
        )
        ax.set_ylabel("BORE_OIL_VOL (Sm3/d)")
        ax.set_title(
            f"{well_id} - rolling-origin 90-day forecasts (no hold-out feedback)",
            loc="left",
        )
        ax.legend(fontsize=8, ncol=4)
        ax.grid(alpha=0.25)

    axes[-1].set_xlabel("date")
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return path
