"""Timing and bearing uncertainty of the localized calls before and after denoising."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from vineyard.figures.common import DENOISED_COLOR, ORIGINAL_COLOR, add_panel_label

_SITES = {"3dvha": "Site A", "vla1": "Site B", "vla2": "Site C"}
_QUIET_COLOR = "0.6"


def _ecdf(ax: plt.Axes, values: np.ndarray, **kw) -> None:
    v = np.sort(values[np.isfinite(values)])
    ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", **kw)


def _panel(ax: plt.Axes, df: pl.DataFrame, stem: str, title: str) -> None:
    """ECDFs of one quantity: pile driving on both channels, quiet as reference.

    Outside pile driving the two channels are identical, so one quiet curve is
    drawn.
    """
    quiet = df.filter(pl.col("condition") == "quiet")
    piling = df.filter(pl.col("condition") == "piling")
    _ecdf(ax, quiet[f"{stem}_denoised"].to_numpy(), color=_QUIET_COLOR, lw=1.0)
    _ecdf(ax, piling[f"{stem}_original"].to_numpy(), color=ORIGINAL_COLOR, lw=1.4)
    _ecdf(ax, piling[f"{stem}_denoised"].to_numpy(), color=DENOISED_COLOR, lw=1.4)

    ratio = (piling[f"{stem}_original"] / piling[f"{stem}_denoised"]).drop_nans().drop_nulls()
    ax.text(
        0.97,
        0.05,
        f"Median reduction ×{ratio.median():.1f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7,
        bbox=dict(boxstyle="square,pad=0.3", fc="white", ec="0.7", lw=0.5),
    )
    ax.set_title(title)
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.grid(color="0.8", lw=0.5, which="major")
    ax.set_axisbelow(True)


def plot_doa_uncertainty(calls_file: Path) -> Figure:
    """Cumulative distributions of sigma_t per site and of sigma_theta.

    Solid coloured curves are the localized calls during pile driving on the
    original and denoised channels; the grey curve is the calls outside pile
    driving, where both channels are identical.

    Args:
        calls_file: Per-call table (reports/evaluation/doa_uncertainty.csv).
    """
    df = pl.read_csv(calls_file, try_parse_dates=True)

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0), sharey=True)
    axes = axes.ravel()
    for i, (sensor, site) in enumerate(_SITES.items()):
        _panel(axes[i], df, f"sigma_t_ms_{sensor}", site)
        axes[i].set_xlabel("Timing uncertainty, $\\mathregular{σ_t}$ (ms)")
    for ax in axes[1:3]:
        ax.sharex(axes[0])
    _panel(axes[3], df, "sigma_theta_deg", "Direction of arrival")
    axes[3].set_xlabel("Bearing uncertainty, $\\mathregular{σ_θ}$ (°)")

    for i, ax in enumerate(axes):
        add_panel_label(ax, chr(97 + i))
        if i % 2 == 0:
            ax.set_ylabel("Fraction of calls")

    # Calls with an estimate on both channels (the first call's noise window
    # starts before the record)
    valid = df.filter(
        pl.col("sigma_theta_deg_original").is_finite()
        & pl.col("sigma_theta_deg_denoised").is_finite()
    )
    n_piling = valid.filter(pl.col("condition") == "piling").height
    n_quiet = valid.filter(pl.col("condition") == "quiet").height
    handles = [
        Line2D([], [], color=ORIGINAL_COLOR, lw=1.4, label=f"Pile driving, original (N = {n_piling})"),
        Line2D([], [], color=DENOISED_COLOR, lw=1.4, label=f"Pile driving, denoised (N = {n_piling})"),
        Line2D([], [], color=_QUIET_COLOR, lw=1.0, label=f"No pile driving (N = {n_quiet})"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    return fig
