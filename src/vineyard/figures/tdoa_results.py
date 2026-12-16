"""Plot the whale's direction of arrival through the pile driving."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import polars as pl
from matplotlib.figure import Figure

from vineyard.figures import add_panel_label
from vineyard.figures.common import DENOISED_COLOR, NOISE_MODEL_COLOR, ORIGINAL_COLOR


def _centred(brg: np.ndarray | float) -> np.ndarray | float:
    """Map compass bearings to (-180, 180] so bearings near north do not wrap."""
    return ((np.asarray(brg) + 180.0) % 360.0) - 180.0


def _plot_strike_levels(ax: plt.Axes, strikes_file: Path, site: str) -> None:
    """Call-band exposure of each strike at one site, original and denoised.

    Strikes overlapping an annotated call are left out, since their denoised
    exposure includes the call.
    """
    df = pl.read_csv(strikes_file, try_parse_dates=True).filter(
        (pl.col("sensor") == site) & ~pl.col("overlaps_call")
    )
    channels = [
        ("LEp_ss_orig_call", "Original", ORIGINAL_COLOR),
        ("LEp_ss_den_call", "Denoised", DENOISED_COLOR),
    ]
    for col, label, color in channels:
        ax.scatter(df["time"], df[col], s=3, lw=0, color=color, alpha=0.5, zorder=2, label=label)


def plot_whale_data(
    whale_data: Path,
    time_ranges: Sequence[tuple[np.datetime64, np.datetime64]],
    brg_ylim: tuple[float, float] | None = None,
    brg_ref: float | None = None,
    recovery_data: Path | None = None,
    strikes_file: Path | None = None,
    strike_site: str = "3dvha",
) -> Figure:
    """Direction of arrival of each localized call against time.

    Bearings are true compass azimuths from site B, ticked as compass values
    and centred on north. Shading marks pile driving. The uncertainty of the
    estimates is reported in Methods, not here.

    With recovery_data, each estimate is marked by whether the original
    channel alone would have detected its call at every site (navy), only the
    denoised channel would have (open brick circles), or the call fell outside
    pile driving (grey). Calls during pile driving that matched no annotated
    call ("unmatched") are not plotted.

    With strikes_file, a second panel shows the call-band (15-30 Hz) exposure
    of each strike at strike_site on the original and denoised channels.

    Args:
        whale_data: Localization table (data/acoustic/tdoa/localization.csv).
        time_ranges: Active pile-driving intervals.
        brg_ylim: Optional y-axis limits, as compass bearings (degrees).
        brg_ref: Optional reference bearing to mark (degrees).
        recovery_data: Optional DOA recovery table
            (reports/evaluation/doa_recovery.csv).
        strikes_file: Optional per-strike levels
            (reports/evaluation/strike_levels.csv).
        strike_site: Site of the strike-level panel.
    """
    df = pl.read_csv(whale_data, try_parse_dates=True)

    if strikes_file is None:
        fig, ax = plt.subplots(figsize=(7.0, 2.4))
        axes = [ax]
    else:
        fig, axes = plt.subplots(
            2, 1, figsize=(7.0, 4.2), sharex=True, height_ratios=[3, 2]
        )
        ax = axes[0]
    for a in axes:
        for start, end in time_ranges:
            a.axvspan(start, end, facecolor="0.85", edgecolor="none", zorder=0)
    t = df["timestamp"].to_numpy()
    brg = _centred(df["doa_brg"].to_numpy())
    if recovery_data is None:
        ax.scatter(t, brg, color="k", s=6, lw=0, zorder=3)
    else:
        status = (
            pl.read_csv(recovery_data, try_parse_dates=True)
            .join(df.select("timestamp"), on="timestamp", how="right")["status"]
            .fill_null("unmatched")
            .to_numpy()
        )
        styles = {
            "outside_piling": ("Outside pile driving", dict(s=7, lw=0, color="0.55", zorder=2)),
            "original": (
                "Detected at all sites without denoising",
                dict(s=9, lw=0, color=DENOISED_COLOR, zorder=3),
            ),
            "denoised_only": (
                "Recovered only by denoising",
                dict(s=22, lw=0.9, facecolor="none", edgecolor=NOISE_MODEL_COLOR, zorder=4),
            ),
        }
        for key, (label, kw) in styles.items():
            sel = status == key
            ax.scatter(t[sel], brg[sel], label=f"{label} ({sel.sum()})", **kw)
        ax.legend(loc="lower right", fontsize=7, framealpha=1.0, borderpad=0.4, handletextpad=0.3)

    if brg_ylim is not None:
        lo, hi = _centred(brg_ylim[0]), _centred(brg_ylim[1])
        ax.set_ylim(min(lo, hi), max(lo, hi))
    if brg_ref is not None:
        ax.axhline(_centred(brg_ref), color="k", ls="--", lw=0.75, zorder=2)

    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v % 360:.0f}°"))
    ax.set_ylabel("DOA (°T)")

    if strikes_file is not None:
        _plot_strike_levels(axes[1], strikes_file, strike_site)
        axes[1].set_ylabel("Strike exposure, 15–30 Hz\n(dB re 1 μPa² s)")
        leg = axes[1].legend(
            loc="lower right", fontsize=7, framealpha=1.0, borderpad=0.4, markerscale=3
        )
        for h in leg.legend_handles:
            h.set_alpha(1.0)

    for i, a in enumerate(axes):
        a.grid(color="0.8", lw=0.5)
        a.set_axisbelow(True)
        if len(axes) > 1:
            add_panel_label(a, label=chr(97 + i))
    axes[-1].set_xlabel("Time (UTC)")
    locator = mdates.AutoDateLocator()
    axes[-1].xaxis.set_major_locator(locator)
    axes[-1].xaxis.set_major_formatter(
        mdates.ConciseDateFormatter(locator, offset_formats=["%Y-%b-%d"] * 6)
    )
    fig.tight_layout()
    return fig
