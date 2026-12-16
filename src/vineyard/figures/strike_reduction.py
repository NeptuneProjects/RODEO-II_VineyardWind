"""Per-strike denoising figure: strike exposure before and after denoising."""

import string
from collections.abc import Sequence
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.figure import Figure

from vineyard.figures.common import DENOISED_COLOR, ORIGINAL_COLOR, add_panel_label

_SENSORS = {"3dvha": "Site A", "vla1": "Site B", "vla2": "Site C"}
_STAGES = [
    # column, legend label, color
    ("LEp_ss_orig", "Original", ORIGINAL_COLOR),
    ("LEp_ss_den", "Denoised", DENOISED_COLOR),
]
_HIST_BINS = np.arange(-2.0, 22.0, 0.5)


def plot_strike_reduction(
    strikes_file: Path,
    time_ranges: Sequence[tuple[np.datetime64, np.datetime64]],
) -> Figure:
    """Plot each strike's call-band exposure before and after denoising, one row per site.

    Left column: single-strike sound exposure level in the 15-50 Hz denoising
    band, original and denoised, through the session, with the background
    noise exposure of a strike-length segment before piling (dashed). Right
    column: histogram of the reduction, original minus denoised. Strikes whose
    window overlaps an annotated call (about 11%) are omitted: denoising leaves
    the call in place, so their exposure after denoising includes the call
    rather than measuring the strike that remains.

    Args:
        strikes_file: Per-strike table written by scripts/snr_denoising.py.
        time_ranges: Active pile-driving intervals.
    """
    strikes = pl.read_csv(strikes_file, try_parse_dates=True).filter(~pl.col("overlaps_call"))

    fig, axs = plt.subplots(
        3,
        2,
        figsize=(7.0, 6.0),
        sharex="col",
        sharey="col",
        gridspec_kw={"width_ratios": [2.2, 1]},
    )
    letters = iter(string.ascii_lowercase)
    locator = mdates.MinuteLocator(byminute=[0, 15, 30, 45])
    formatter = mdates.ConciseDateFormatter(locator, offset_formats=["%Y-%b-%d"] * 6)

    for row, (sensor, site) in enumerate(_SENSORS.items()):
        s = strikes.filter(pl.col("sensor") == sensor)

        ax = axs[row, 0]
        for start, end in time_ranges:
            ax.axvspan(start, end, facecolor="0.92", edgecolor="none", zorder=0)
        for column, label, color in _STAGES:
            ax.scatter(s["time"], s[column], s=2, color=color, edgecolor="none", label=label)
        ax.axhline(
            s["LEp_bg"][0],
            color="0.3",
            lw=0.8,
            ls="--",
            zorder=3,
            label="Background noise before piling",
        )
        ax.set_ylabel(f"{site}\n" + r"$L_{E,p,\mathrm{ss}}$ (dB re 1 $\mu$Pa$^2$ s)")

        ax = axs[row, 1]
        reduction = s["reduction_db"]
        ax.hist(reduction, bins=_HIST_BINS, color="0.35")
        ax.text(
            0.04,
            0.78,
            f"median {reduction.median():.1f} dB\n"
            f"5–95%: {reduction.quantile(0.05):.1f}–{reduction.quantile(0.95):.1f} dB",
            transform=ax.transAxes,
            ha="left",
            va="top",
        )
        ax.set_ylabel("Strikes")

    for ax in axs.flat:
        ax.grid(axis="y", color="0.9", lw=0.5)
        ax.set_axisbelow(True)
        add_panel_label(ax, next(letters))
    axs[0, 0].set_title("Strike exposure level (15–50 Hz)")
    axs[0, 1].set_title("Reduction by denoising")
    axs[-1, 0].set_xlabel("Time (UTC)")
    axs[-1, 0].xaxis.set_major_locator(locator)
    axs[-1, 0].xaxis.set_major_formatter(formatter)
    axs[-1, 1].set_xlabel("Original minus denoised (dB)")

    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        markerscale=3.0,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig
