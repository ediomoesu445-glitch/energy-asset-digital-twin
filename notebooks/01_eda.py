"""Exploratory data analysis for the Volve digital twin.

Run from the repository root::

    python notebooks/01_eda.py

Reads the DuckDB warehouse built by ``src.ingestion.load_all``, prints tables
to stdout and writes figures to ``notebooks/figs/``. Per CLAUDE.md this file
defines nothing reusable; every transformation is imported from ``src/``.

No modelling here: this is description only.
"""

from __future__ import annotations

import sys
from pathlib import Path

# The project is not pip-installed, and running a file inside notebooks/ puts
# notebooks/ on sys.path rather than the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import duckdb  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import missingno as msno  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import load_settings  # noqa: E402
from src.features.drilling import channel_map, resolve_channels  # noqa: E402
from src.features.production import (  # noqa: E402
    find_calendar_gaps,
    find_shut_in_periods,
    summarise_on_stream,
    well_summary,
)
from src.features.quality import (  # noqa: E402
    production_violations,
    range_violations,
    timestamp_integrity,
)

WELL = "NPD_WELL_BORE_NAME"
DATE = "DATEPRD"
FIG_DPI = 110
MISSINGNO_SAMPLE = 3_000
PLOT_SAMPLE = 40_000


def banner(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def save(fig: plt.Figure, path, name: str) -> None:
    target = path / name
    fig.tight_layout()
    fig.savefig(target, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {target.relative_to(target.parents[2])}")


def main() -> None:
    settings = load_settings()
    figs = settings.root / "notebooks" / "figs"
    figs.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(settings.paths.warehouse), read_only=True)
    try:
        daily = con.execute('SELECT * FROM "daily_production"').fetch_df()
        columns_meta = con.execute('SELECT * FROM "drilling_columns"').fetch_df()
        missingness = con.execute('SELECT * FROM "drilling_missingness"').fetch_df()

        # ------------------------------------------------------------------
        banner("1. PER-WELL PRODUCTION OVER TIME")
        # ------------------------------------------------------------------
        wells = sorted(daily[WELL].dropna().unique())
        fig, axes = plt.subplots(
            len(wells), 1, figsize=(13, 2.2 * len(wells)), sharex=True
        )
        for ax, well in zip(axes, wells, strict=True):
            slice_ = daily[daily[WELL] == well].sort_values(DATE)
            ax.plot(slice_[DATE], slice_["BORE_OIL_VOL"], lw=0.8, label="oil", color="#1b5e20")
            ax.plot(slice_[DATE], slice_["BORE_WAT_VOL"], lw=0.8, label="water", color="#0d47a1")
            twin = ax.twinx()
            twin.plot(slice_[DATE], slice_["BORE_GAS_VOL"], lw=0.6, label="gas", color="#b71c1c",
                      alpha=0.65)
            ax.set_ylabel("Sm3/d", fontsize=8)
            twin.set_ylabel("gas Sm3/d", fontsize=7, color="#b71c1c")
            ax.set_title(well, fontsize=9, loc="left")
            ax.tick_params(labelsize=7)
            twin.tick_params(labelsize=6, colors="#b71c1c")
            ax.grid(alpha=0.25)
        axes[0].legend(fontsize=7, loc="upper right")
        fig.suptitle("Volve daily production by wellbore (oil/water left, gas right)",
                     fontsize=11)
        save(fig, figs, "01_production_by_well.png")

        # Log scale: exponential decline plots as a straight line.
        producers = [w for w in wells if daily.loc[daily[WELL] == w, "BORE_OIL_VOL"].sum() > 0]
        fig, ax = plt.subplots(figsize=(13, 6))
        for well in producers:
            slice_ = daily[(daily[WELL] == well) & (daily["BORE_OIL_VOL"] > 0)]
            ax.semilogy(slice_[DATE], slice_["BORE_OIL_VOL"], lw=0.7, label=well)
        ax.set_ylabel("BORE_OIL_VOL (Sm3/d, log)")
        ax.set_title("Oil rate on a log axis - straight segments indicate exponential decline")
        ax.legend(fontsize=8, ncol=3)
        ax.grid(alpha=0.3, which="both")
        save(fig, figs, "02_oil_decline_log.png")

        summary = well_summary(daily)
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ranked = summary.sort_values("oil_share_pct", ascending=True)
        ax.barh(ranked[WELL], ranked["oil_share_pct"], color="#1b5e20")
        for y, value in enumerate(ranked["oil_share_pct"]):
            ax.text(value + 0.5, y, f"{value:.1f}%", va="center", fontsize=8)
        ax.set_xlabel("share of total field oil (%)")
        ax.set_title("Cumulative oil contribution by wellbore")
        ax.grid(axis="x", alpha=0.3)
        save(fig, figs, "03_oil_share_by_well.png")

        print()
        print(summary.to_string(index=False))

        # ------------------------------------------------------------------
        banner("2. DRILLING MISSINGNESS")
        # ------------------------------------------------------------------
        total_rows = con.execute('SELECT count(*) FROM "drilling_timeseries"').fetchone()[0]
        every = max(total_rows // MISSINGNO_SAMPLE, 1)
        sample = con.execute(
            f'SELECT * FROM "drilling_timeseries" '
            f"WHERE rowid % {every} = 0 LIMIT {MISSINGNO_SAMPLE}"
        ).fetch_df()
        print(f"  matrix drawn on {len(sample):,} rows sampled evenly from {total_rows:,}")

        fig = plt.figure(figsize=(18, 7))
        msno.matrix(sample, ax=fig.gca(), sparkline=False, labels=False, fontsize=6)
        fig.gca().set_title(
            f"missingno matrix - all {sample.shape[1]} drilling curves "
            f"({len(sample):,} sampled rows)",
            fontsize=11,
        )
        save(fig, figs, "04_drilling_missingno_all.png")

        usable = missingness[missingness["missing_pct"] < 50]["column_name"].tolist()
        usable = [c for c in usable if c in sample.columns]
        fig = plt.figure(figsize=(15, 7))
        msno.matrix(sample[usable], ax=fig.gca(), sparkline=False, fontsize=7)
        fig.gca().set_title(
            f"missingno matrix - the {len(usable)} curves under 50% missing", fontsize=11
        )
        save(fig, figs, "05_drilling_missingno_usable.png")

        print()
        print(f"  columns: {len(missingness)}   mean missing: "
              f"{missingness['missing_pct'].mean():.1f}%   "
              f"median: {missingness['missing_pct'].median():.1f}%")
        for lo, hi in [(100, 101), (95, 100), (50, 95), (0, 50)]:
            n = ((missingness["missing_pct"] >= lo) & (missingness["missing_pct"] < hi)).sum()
            label = "exactly 100%" if lo == 100 else f"{lo}% - {hi}%"
            print(f"    {label:>12} missing : {n:3d} columns")
        print()
        print("  20 densest curves:")
        densest = missingness.nsmallest(20, "missing_pct").merge(
            columns_meta, on="column_name", how="left"
        )
        print(densest[["column_name", "curve", "unit", "missing_pct"]].to_string(index=False))

        # ------------------------------------------------------------------
        banner("3. ON-STREAM VS OFF-STREAM")
        # ------------------------------------------------------------------
        on_stream = summarise_on_stream(daily)
        print(on_stream.to_string(index=False))

        shut_ins = find_shut_in_periods(daily, min_days=2)
        gaps = find_calendar_gaps(daily)
        print()
        print(f"  shut-in runs of >= 2 days : {len(shut_ins)}")
        print(f"  total shut-in days        : {int(shut_ins['n_days'].sum()):,}")
        print(f"  calendar gaps (no row)    : {len(gaps)}")
        if len(gaps):
            print(f"  total missing dates       : {int(gaps['n_missing_days'].sum()):,}")
        print()
        print("  10 longest shut-in periods:")
        print(shut_ins.nlargest(10, "n_days").to_string(index=False))
        if len(gaps):
            print()
            print("  10 longest calendar gaps:")
            print(gaps.nlargest(10, "n_missing_days").to_string(index=False))

        fig, ax = plt.subplots(figsize=(13, 4.5))
        for y, well in enumerate(wells):
            runs = shut_ins[shut_ins[WELL] == well]
            for _, run in runs.iterrows():
                ax.barh(y, (run["end"] - run["start"]).days + 1, left=run["start"],
                        color="#c62828", height=0.6)
            span = daily[daily[WELL] == well]
            ax.plot([span[DATE].min(), span[DATE].max()], [y, y], color="#9e9e9e",
                    lw=1, zorder=0)
        ax.set_yticks(range(len(wells)))
        ax.set_yticklabels(wells, fontsize=8)
        ax.set_title("Shut-in periods of 2+ days (red) against each wellbore's record (grey)")
        ax.grid(axis="x", alpha=0.3)
        save(fig, figs, "06_shut_in_timeline.png")

        # ------------------------------------------------------------------
        banner("4. DRILLING CHANNELS")
        # ------------------------------------------------------------------
        resolved = resolve_channels(columns_meta, missingness)
        print(resolved.to_string(index=False))
        mapping = channel_map(resolved)

        wanted = [c for c in mapping.values() if c in sample.columns]
        every = max(total_rows // PLOT_SAMPLE, 1)
        cols = ", ".join(f'"{c}"' for c in ["time_s", *wanted])
        channels = con.execute(
            f'SELECT {cols} FROM "drilling_timeseries" WHERE rowid % {every} = 0'
        ).fetch_df()
        print(f"\n  channel plots drawn on {len(channels):,} rows "
              f"(every {every}th of {total_rows:,})")

        plot_order = [
            ("hookload", "#1a237e"),
            ("standpipe_pressure", "#004d40"),
            ("surface_torque", "#4a148c"),
            ("rop", "#bf360c"),
            ("rpm", "#01579b"),
            ("mud_flow", "#33691e"),
        ]
        present = [(c, k) for c, k in plot_order if c in mapping]

        fig, axes = plt.subplots(len(present), 1, figsize=(13, 2.0 * len(present)), sharex=True)
        for ax, (channel, colour) in zip(axes, present, strict=True):
            column = mapping[channel]
            ax.plot(channels["time_s"], channels[column], lw=0.4, color=colour)
            unit = resolved.loc[resolved["channel"] == channel, "unit"].iloc[0]
            ax.set_ylabel(f"{channel}\n({unit})", fontsize=7)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.25)
        fig.suptitle("F-9 A drilling channels versus time", fontsize=11)
        save(fig, figs, "07_drilling_channels_vs_time.png")

        depth_column = mapping.get("measured_depth")
        if depth_column and depth_column in channels.columns:
            fig, axes = plt.subplots(1, len(present), figsize=(2.6 * len(present), 8),
                                     sharey=True)
            for ax, (channel, colour) in zip(axes, present, strict=True):
                column = mapping[channel]
                ax.plot(channels[column], channels[depth_column], lw=0.3, color=colour)
                unit = resolved.loc[resolved["channel"] == channel, "unit"].iloc[0]
                ax.set_xlabel(f"{channel}\n({unit})", fontsize=7)
                ax.tick_params(labelsize=6)
                ax.grid(alpha=0.25)
            axes[0].set_ylabel("measured depth (m)", fontsize=8)
            axes[0].invert_yaxis()
            fig.suptitle("F-9 A drilling channels versus depth", fontsize=11)
            save(fig, figs, "08_drilling_channels_vs_depth.png")

        # ------------------------------------------------------------------
        banner("5. SUMMARY STATISTICS PER WELL")
        # ------------------------------------------------------------------
        stats = (
            daily.groupby(WELL)[
                ["BORE_OIL_VOL", "BORE_GAS_VOL", "BORE_WAT_VOL", "ON_STREAM_HRS",
                 "AVG_DOWNHOLE_PRESSURE", "AVG_WHP_P"]
            ]
            .describe()
            .T
        )
        with pd.option_context("display.width", 200, "display.max_rows", 200):
            print(stats.round(1).to_string())

        # ------------------------------------------------------------------
        banner("6. DATA-QUALITY FLAGS (values present but not physically possible)")
        # ------------------------------------------------------------------
        print("  production columns:")
        print(production_violations(daily).to_string(index=False))
        print()
        print("  drilling channels outside plausible physical range:")
        print(range_violations(channels, mapping).to_string(index=False))
        print()
        integrity = timestamp_integrity(channels, "time_s")
        print(f"  drilling timestamp integrity (on the {len(channels):,}-row sample): {integrity}")
        print()
        zero_sensors = (
            daily.groupby(WELL)
            .apply(
                lambda g: pd.Series(
                    {
                        "dhp_zero_pct": round(
                            100.0 * (g["AVG_DOWNHOLE_PRESSURE"] == 0).sum()
                            / max(g["AVG_DOWNHOLE_PRESSURE"].notna().sum(), 1),
                            1,
                        ),
                        "whp_zero_pct": round(
                            100.0 * (g["AVG_WHP_P"] == 0).sum()
                            / max(g["AVG_WHP_P"].notna().sum(), 1),
                            1,
                        ),
                    }
                ),
                include_groups=False,
            )
            .reset_index()
        )
        print("  exact-zero sensor readings (zero used as a missing marker):")
        print(zero_sensors.to_string(index=False))
    finally:
        con.close()


if __name__ == "__main__":
    main()
