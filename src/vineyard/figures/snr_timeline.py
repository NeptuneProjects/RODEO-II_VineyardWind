"""Timeline of strike call-band exposure and whale call SNR before and after denoising."""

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
_STRIKE_GROUPS = [
    # overlaps_call, legend label, color
    (False, "Strikes", "0.2"),
    (True, "Strikes overlapping a call", "0.72"),
]
_CALL_GROUPS = [
    # condition, stage, legend label, color
    ("quiet", "original", "Calls, no piling", "0.6"),
    ("piling", "original", "Calls during piling, original", ORIGINAL_COLOR),
    ("piling", "denoised", "Calls during piling, denoised", DENOISED_COLOR),
]
_SNR_COLUMNS = [
    # column, title, reference label
    ("snr_db", "Call SNR, received pressure (15–30 Hz)", "no call"),
    ("snr_mf_real_db", "Call SNR, matched-filter output", "no call (median)"),
]


def _reference_line(ax, level: float, label: str) -> None:
    ax.axhline(level, color="0.4", lw=0.8, ls="--", zorder=1)
    ax.text(
        0.02,
        level,
        label,
        transform=ax.get_yaxis_transform(),
        ha="left",
        va="top",
        color="0.3",
        fontsize=6,
    )


def plot_snr_timeline(
    calls_file: Path,
    strikes_file: Path,
    time_ranges: Sequence[tuple[np.datetime64, np.datetime64]],
) -> Figure:
    """Plot strike call-band exposure and call SNRs through the session, one row per site.

    Columns: (1) single-strike sound exposure level of every strike in the
    15-30 Hz call band, which sets how strongly the strikes mask the calls;
    strikes whose window overlaps an annotated call are shown lighter, because
    their exposure includes the call; (2) SNR of every annotated call in
    received pressure, 15-30 Hz, as the ratio of signal plus noise to noise,
    for which 0 dB is the level with no call; (3) SNR of every
    call at the matched-filter output, with the median level the same peak
    estimator gives in call-free windows. Calls during piling are shown before
    and after denoising; calls outside piling are not denoised. Active
    pile-driving intervals are shaded.

    Args:
        calls_file: Per-call SNR table written by scripts/snr_denoising.py.
        strikes_file: Per-strike level table written by scripts/snr_denoising.py.
        time_ranges: Active pile-driving intervals.
    """
    calls = pl.read_csv(calls_file, try_parse_dates=True)
    strikes = pl.read_csv(strikes_file, try_parse_dates=True)

    fig, axs = plt.subplots(3, 3, figsize=(7.0, 6.0), sharex=True, sharey="col")
    letters = iter(string.ascii_lowercase)
    locator = mdates.MinuteLocator(byminute=[0, 30])
    formatter = mdates.ConciseDateFormatter(locator, offset_formats=["%Y-%b-%d"] * 6)

    for row, (sensor, site) in enumerate(_SENSORS.items()):
        s_calls = calls.filter(pl.col("sensor") == sensor)
        s_strikes = strikes.filter(pl.col("sensor") == sensor)

        ax = axs[row, 0]
        for overlaps, label, color in _STRIKE_GROUPS:
            g = s_strikes.filter(pl.col("overlaps_call") == overlaps)
            ax.scatter(
                g["time"], g["LEp_ss_band"], s=2, color=color, edgecolor="none", label=label
            )
        ax.set_ylabel(f"{site}\n" + r"$L_{E,p,\mathrm{ss}}$ (dB re 1 $\mu$Pa$^2$ s)")

        for col, (metric, _, ref_label) in enumerate(_SNR_COLUMNS, start=1):
            ax = axs[row, col]
            ref = 0.0 if metric == "snr_db" else s_calls["snr_mf_null_db"].median()
            _reference_line(ax, ref, ref_label)
            for condition, stage, label, color in _CALL_GROUPS:
                g = s_calls.filter(pl.col("condition") == condition, pl.col("stage") == stage)
                ax.scatter(
                    g["time"], g[metric], s=4, color=color, edgecolor="none", label=label, zorder=2
                )
            ax.set_ylabel("SNR (dB)")

    for ax in axs.flat:
        for start, end in time_ranges:
            ax.axvspan(start, end, facecolor="0.92", edgecolor="none", zorder=0)
        ax.grid(axis="y", color="0.9", lw=0.5)
        ax.set_axisbelow(True)
        add_panel_label(ax, next(letters))
    for ax, title in zip(axs[0], ["Strike exposure level (15–30 Hz)"] + [t for _, t, _ in _SNR_COLUMNS]):
        ax.set_title(title)
    for ax in axs[-1]:
        ax.set_xlabel("Time (UTC)")
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)

    handles, labels = [], []
    for ax in (axs[0, 0], axs[0, 1]):
        h, lab = ax.get_legend_handles_labels()
        handles += h
        labels += lab
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        markerscale=2.5,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig
