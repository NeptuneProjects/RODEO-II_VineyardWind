"""Plot the whale's direction of arrival through the pile driving."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import polars as pl
from matplotlib.figure import Figure


def _centred(brg: np.ndarray | float) -> np.ndarray | float:
    """Map compass bearings to (-180, 180] so bearings near north do not wrap."""
    return ((np.asarray(brg) + 180.0) % 360.0) - 180.0


def plot_whale_data(
    whale_data: Path,
    time_ranges: Sequence[tuple[np.datetime64, np.datetime64]],
    brg_ylim: tuple[float, float] | None = None,
    brg_ref: float | None = None,
) -> Figure:
    """Direction of arrival of each localized call against time.

    Bearings are true compass azimuths from site B, ticked as compass values
    and centred on north. Shading marks pile driving. The uncertainty of the
    estimates is reported in Methods, not here.

    Args:
        whale_data: Localization table (data/acoustic/tdoa/localization.csv).
        time_ranges: Active pile-driving intervals.
        brg_ylim: Optional y-axis limits, as compass bearings (degrees).
        brg_ref: Optional reference bearing to mark (degrees).
    """
    df = pl.read_csv(whale_data, try_parse_dates=True)

    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    for start, end in time_ranges:
        ax.axvspan(start, end, facecolor="0.85", edgecolor="none", zorder=0)
    ax.scatter(df["timestamp"].to_numpy(), _centred(df["doa_brg"].to_numpy()), color="k", s=6, lw=0, zorder=3)

    if brg_ylim is not None:
        lo, hi = _centred(brg_ylim[0]), _centred(brg_ylim[1])
        ax.set_ylim(min(lo, hi), max(lo, hi))
    if brg_ref is not None:
        ax.axhline(_centred(brg_ref), color="k", ls="--", lw=0.75, zorder=2)

    ax.grid(color="0.8", lw=0.5)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v % 360:.0f}°"))
    ax.set_ylabel("DOA (°T)")
    ax.set_xlabel("Time (UTC)")
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(
        mdates.ConciseDateFormatter(locator, offset_formats=["%Y-%b-%d"] * 6)
    )
    fig.tight_layout()
    return fig
