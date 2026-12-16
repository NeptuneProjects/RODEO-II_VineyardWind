"""Blind detection of whale calls through the pile driving, before and after denoising."""

import tomllib
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredText

from vineyard.figures.common import DENOISED_COLOR, ORIGINAL_COLOR

_SENSORS = {"3dvha": "Site A", "vla1": "Site B", "vla2": "Site C"}
_CHANNELS = [
    # channel, legend label, color
    ("original", "Original", ORIGINAL_COLOR),
    ("denoised", "Denoised", DENOISED_COLOR),
]
_GAP_COLOR = "0.92"
_US = np.timedelta64(1, "us")


def _panel_label(ax, label: str, loc: str = "lower left") -> None:
    """Boxed panel label as in common.add_panel_label, at any corner."""
    text = AnchoredText(
        label,
        loc=loc,
        prop={"size": 8, "weight": "bold"},
        frameon=True,
        pad=0.0,
        borderpad=0.5,
    )
    text.patch.set_boxstyle("square,pad=0.3")
    text.patch.set_edgecolor("black")
    text.patch.set_facecolor("white")
    text.zorder = 50
    ax.add_artist(text)


def _detector_config(config_file: Path):
    # imported here: vineyard.detectability imports vineyard.process, which
    # imports this package
    from vineyard.detectability import DetectabilityConfig

    with open(config_file, "rb") as f:
        return DetectabilityConfig(**tomllib.load(f)["detectability"])


def _plot_detector(ax, sensor: str, calls: pl.DataFrame, summary: pl.DataFrame, cfg) -> None:
    """Threshold and call peaks of the blind detector on both channels at one site.

    Threshold: running median of the matched-filter envelope times the offset
    that gives the operating false-alarm rate. Markers: envelope peak at each
    annotated call (filled: detected, open: missed). Levels are in dB relative
    to the median denoised noise level. The boxes count the calls detected
    before and after the stretch of pile driving with no calls (shaded).
    """
    from vineyard.detectability import noise_level

    z = np.load(cfg.envelope_dir / f"{sensor}_envelope.npz")
    t0 = np.datetime64(str(z["t_start"]), "us")
    bin_s, lag = float(z["bin_s"]), float(z["offset_s"])
    c = calls.filter(pl.col("sensor") == sensor).sort("time")
    t_call = c["time"].to_numpy().astype("datetime64[us]")
    k = int(np.argmax(np.diff(t_call)))
    gap0, gap1 = t_call[k], t_call[k + 1]
    early, late = t_call <= gap0, t_call >= gap1
    ax.axvspan(gap0, gap1, color=_GAP_COLOR, lw=0, zorder=0)

    levels = {ch: noise_level(z[ch], bin_s, cfg) for ch, _, _ in _CHANNELS}
    ref = np.median(levels["denoised"])
    tb = t0 + (np.arange(len(levels["denoised"])) * bin_s * 1e6).astype(np.int64) * _US
    span = (tb >= t_call.min() - np.timedelta64(60, "s")) & (
        tb <= t_call.max() + np.timedelta64(60, "s")
    )
    centre = np.round(((t_call - t0) / _US * 1e-6 + lag) / bin_s).astype(int)
    half = round(cfg.match_tolerance_s / bin_s)
    counts = {}
    for ch, label, color in _CHANNELS:
        delta = summary.filter((pl.col("sensor") == sensor) & (pl.col("channel") == ch))[
            "delta_db"
        ][0]
        thr = 20 * np.log10(levels[ch] / ref) + delta
        step = round(1.0 / bin_s)  # plot once per second
        ax.plot(tb[span][::step], thr[span][::step], color=color, lw=0.9, zorder=3)
        peak = np.array([z[ch][i - half : i + half + 1].max() for i in centre])
        peak_db = 20 * np.log10(peak / ref)
        hit = c[f"hit_{ch}"].to_numpy()
        ax.scatter(t_call[hit], peak_db[hit], s=6, color=color, lw=0, alpha=0.8, zorder=2)
        ax.scatter(
            t_call[~hit],
            peak_db[~hit],
            s=9,
            facecolor="white",
            edgecolor=color,
            lw=0.6,
            zorder=2,
        )
        counts[label] = (hit[early].sum(), early.sum(), hit[late].sum(), late.sum())

    kw = {
        "va": "bottom",
        "fontsize": 6,
        "color": "0.15",
        "bbox": {"facecolor": "white", "edgecolor": "0.7", "lw": 0.5, "pad": 2.0},
        "zorder": 5,
        "multialignment": "center",
    }
    early_text = "\n".join(f"{k}: {v[0]} of {v[1]} detected" for k, v in counts.items())
    late_text = "\n".join(f"{k}: {v[2]} of {v[3]} detected" for k, v in counts.items())
    ax.text(
        t_call.min() + (gap0 - t_call.min()) / 2,
        0.04,
        early_text,
        transform=ax.get_xaxis_transform(),
        ha="center",
        **kw,
    )
    ax.text(0.98, 0.04, late_text, transform=ax.transAxes, ha="right", **kw)
    ax.text(
        gap0 + (gap1 - gap0) / 2,
        0.06,
        "No vocalizations",
        ha="center",
        va="bottom",
        color="0.45",
        fontsize=6,
        transform=ax.get_xaxis_transform(),
    )
    ax.xaxis.set_major_locator(mdates.MinuteLocator(byminute=[0, 15, 30, 45]))
    ax.xaxis.set_minor_locator(mdates.MinuteLocator(byminute=range(0, 60, 5)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_xlabel("Time (UTC)")


def _plot_curve(
    ax,
    sensor: str,
    sweep: pl.DataFrame,
    fa_rates_per_hour: list[float] | None,
    operating_fa_per_hour: float,
) -> None:
    """Fraction of calls detected against false alarms per hour at one site.

    Each curve traces the detector on one channel as the threshold offset is
    swept; dotted lines mark the comparison rates and the dashed line the
    operating point.
    """
    for ch, label, color in _CHANNELS:
        s = sweep.filter((pl.col("sensor") == sensor) & (pl.col("channel") == ch)).sort(
            "fa_per_hour"
        )
        ax.plot(s["fa_per_hour"], s["pd"], color=color, lw=1.2, label=label)
    for r in fa_rates_per_hour or []:
        if r != operating_fa_per_hour:
            ax.axvline(r, color="0.6", lw=0.6, ls=":", zorder=0)
    ax.axvline(operating_fa_per_hour, color="0.25", lw=0.8, ls="--", zorder=0)
    ax.set_xscale("log")
    ax.set_xlim(3, 1000)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False alarms per hour")


def plot_detection(
    summary_file: Path,
    calls_file: Path,
    sweep_file: Path,
    config_file: Path,
    fa_rate_per_hour: float = 20.0,
    fa_rates_per_hour: list[float] | None = None,
) -> Figure:
    """Blind detection of the annotated calls before and after denoising.

    Top: one full-width row per site, sharing the time axis, showing the
    detector through the pile driving at the operating false-alarm rate (see
    _plot_detector). Bottom: one panel per site with the fraction of calls
    detected against false alarms per hour (see _plot_curve).
    """
    cfg = _detector_config(config_file)
    summary = pl.read_csv(summary_file).filter(pl.col("target_fa_per_hour") == fa_rate_per_hour)
    calls = pl.read_csv(calls_file, try_parse_dates=True).filter(
        pl.col("target_fa_per_hour") == fa_rate_per_hour
    )
    sweep = pl.read_csv(sweep_file)

    fig = plt.figure(figsize=(7.0, 7.6))
    outer = fig.add_gridspec(2, 1, height_ratios=[3, 1.15], hspace=0.24, top=0.93, bottom=0.07)
    gs_t = outer[0].subgridspec(3, 1, hspace=0.12)
    gs_b = outer[1].subgridspec(1, 3, wspace=0.08)
    top = [fig.add_subplot(gs_t[0])]
    top += [fig.add_subplot(gs_t[i], sharex=top[0], sharey=top[0]) for i in (1, 2)]
    bottom = [fig.add_subplot(gs_b[0])]
    bottom += [fig.add_subplot(gs_b[j], sharex=bottom[0], sharey=bottom[0]) for j in (1, 2)]

    for j, (sensor, title) in enumerate(_SENSORS.items()):
        _plot_detector(top[j], sensor, calls, summary, cfg)
        top[j].set_ylabel(title)
        _panel_label(top[j], f"{'abc'[j]})", loc="upper left")
        if j < 2:
            top[j].tick_params(labelbottom=False)
            top[j].set_xlabel("")
        _plot_curve(bottom[j], sensor, sweep, fa_rates_per_hour, fa_rate_per_hour)
        bottom[j].set_title(title)
        _panel_label(bottom[j], f"{'def'[j]})")
        if j > 0:
            bottom[j].tick_params(labelleft=False)
    for ax in top + bottom:
        ax.grid(color="0.8", lw=0.5)
        ax.set_axisbelow(True)
    top[0].set_ylim(0, top[0].get_ylim()[1])
    bottom[0].set_ylabel("Fraction of calls\ndetected")
    box = top[0].get_position().union([ax.get_position() for ax in top])
    fig.text(
        0.03,
        (box.y0 + box.y1) / 2,
        "Matched-filter output (dB re denoised background)",
        rotation=90,
        ha="left",
        va="center",
    )

    handles = [
        Line2D([], [], color=color, marker="o", ls="", ms=4, label=label)
        for _, label, color in _CHANNELS
    ] + [
        Line2D([], [], color="0.4", lw=0.9, label="Threshold"),
        Line2D([], [], color="0.4", marker="o", ls="", ms=3, label="Call, detected"),
        Line2D([], [], color="0.4", marker="o", ls="", ms=3, mfc="white", label="Call, missed"),
        Line2D(
            [],
            [],
            color="0.25",
            lw=0.8,
            ls="--",
            label=f"Operating point ({fa_rate_per_hour:.0f} false alarms/h)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=6,
        frameon=False,
        handletextpad=0.3,
        columnspacing=1.0,
        fontsize=6.5,
    )
    return fig
