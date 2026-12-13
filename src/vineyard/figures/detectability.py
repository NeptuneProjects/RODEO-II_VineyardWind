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

_SENSORS = {"3dvha": "Site A", "vla1": "Site B", "vla2": "Site C"}
_CHANNELS = [
    # channel, legend label, color
    ("original", "Original", "#e8692e"),
    ("denoised", "Denoised", "#2a78d6"),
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


def plot_detection_timeline(
    summary_file: Path,
    calls_file: Path,
    strikes_file: Path,
    config_file: Path,
    fa_rate_per_hour: float = 20.0,
) -> Figure:
    """Strike levels, detector threshold and detected calls through the pile driving.

    One column per site, two rows sharing the time axis:
    (1) single-strike sound exposure level (15-50 Hz) of every strike that
        does not overlap a call, original and denoised, with the pre-piling
        background;
    (2) the blind detector on each channel at the given false-alarm rate:
        threshold (line; running median of the matched-filter envelope times
        the offset that gives that rate) and the envelope peak at each
        annotated call (filled: detected, open: missed), in dB relative to the
        median denoised noise level. The boxes count the calls detected before
        and after the stretch of pile driving with no calls (shaded).
    """
    from vineyard.detectability import noise_level

    cfg = _detector_config(config_file)
    summary = pl.read_csv(summary_file).filter(
        pl.col("target_fa_per_hour") == fa_rate_per_hour
    )
    calls = pl.read_csv(calls_file, try_parse_dates=True).filter(
        pl.col("target_fa_per_hour") == fa_rate_per_hour
    )
    strikes = pl.read_csv(strikes_file, try_parse_dates=True).filter(
        ~pl.col("overlaps_call")
    )

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(7.0, 4.6),
        sharex=True,
        sharey="row",
        gridspec_kw={"wspace": 0.08, "hspace": 0.1},
    )
    for j, (sensor, title) in enumerate(_SENSORS.items()):
        z = np.load(cfg.envelope_dir / f"{sensor}_envelope.npz")
        t0 = np.datetime64(str(z["t_start"]), "us")
        bin_s, lag = float(z["bin_s"]), float(z["offset_s"])
        c = calls.filter(pl.col("sensor") == sensor).sort("time")
        st = strikes.filter(pl.col("sensor") == sensor)
        t_call = c["time"].to_numpy().astype("datetime64[us]")
        k = int(np.argmax(np.diff(t_call)))
        gap0, gap1 = t_call[k], t_call[k + 1]
        early, late = t_call <= gap0, t_call >= gap1
        ax_s, ax_d = axes[:, j]
        for ax in (ax_s, ax_d):
            ax.axvspan(gap0, gap1, color=_GAP_COLOR, lw=0, zorder=0)

        # (1) strike levels
        for ch, _, color in _CHANNELS:
            ax_s.scatter(
                st["time"],
                st["LEp_ss_orig" if ch == "original" else "LEp_ss_den"],
                s=1,
                color=color,
                lw=0,
                alpha=0.5,
                zorder=2,
                rasterized=True,
            )
        bg = st["LEp_bg"][0]
        ax_s.axhline(bg, color="0.3", lw=0.8, ls="--", zorder=1)
        ax_s.text(
            0.02,
            bg + 1,
            "pre-piling background",
            transform=ax_s.get_yaxis_transform(),
            ha="left",
            va="bottom",
            fontsize=6,
            color="0.3",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 0.5},
            zorder=4,
        )

        # (2) detector: threshold and call peaks
        levels = {ch: noise_level(z[ch], bin_s, cfg) for ch, _, _ in _CHANNELS}
        ref = np.median(levels["denoised"])
        tb = (
            t0
            + (np.arange(len(levels["denoised"])) * bin_s * 1e6).astype(np.int64) * _US
        )
        span = (tb >= t_call.min() - np.timedelta64(60, "s")) & (
            tb <= t_call.max() + np.timedelta64(60, "s")
        )
        centre = np.round(((t_call - t0) / _US * 1e-6 + lag) / bin_s).astype(int)
        half = round(cfg.match_tolerance_s / bin_s)
        counts = {}
        for ch, label, color in _CHANNELS:
            delta = summary.filter(
                (pl.col("sensor") == sensor) & (pl.col("channel") == ch)
            )["delta_db"][0]
            thr = 20 * np.log10(levels[ch] / ref) + delta
            step = round(1.0 / bin_s)  # plot once per second
            ax_d.plot(
                tb[span][::step], thr[span][::step], color=color, lw=1.2, zorder=3
            )
            peak = np.array([z[ch][i - half : i + half + 1].max() for i in centre])
            peak_db = 20 * np.log10(peak / ref)
            hit = c[f"hit_{ch}"].to_numpy()
            ax_d.scatter(
                t_call[hit], peak_db[hit], s=6, color=color, lw=0, alpha=0.8, zorder=2
            )
            ax_d.scatter(
                t_call[~hit],
                peak_db[~hit],
                s=9,
                facecolor="white",
                edgecolor=color,
                lw=0.6,
                zorder=2,
            )
            counts[label] = (hit[early].sum(), early.sum(), hit[late].sum(), late.sum())

        box = {"facecolor": "white", "edgecolor": "0.7", "lw": 0.5, "pad": 2.0}
        kw = {
            "va": "top",
            "fontsize": 6,
            "color": "0.15",
            "bbox": box,
            "zorder": 5,
            "multialignment": "center",
        }
        early_text = "Detected\n" + "\n".join(
            f"{k}: {v[0]} of {v[1]}" for k, v in counts.items()
        )
        late_text = "Detected\n" + "\n".join(
            f"{k}: {v[2]} of {v[3]}" for k, v in counts.items()
        )
        ax_d.text(
            t_call.min() + (gap0 - t_call.min()) / 2,
            0.97,
            early_text,
            transform=ax_d.get_xaxis_transform(),
            ha="center",
            **kw,
        )
        ax_d.text(0.98, 0.97, late_text, transform=ax_d.transAxes, ha="right", **kw)
        ax_d.text(
            gap0 + (gap1 - gap0) / 2,
            0.06,
            "no calls",
            ha="center",
            va="bottom",
            color="0.45",
            fontsize=6,
            transform=ax_d.get_xaxis_transform(),
        )

        ax_s.set_title(title)
        ax_d.xaxis.set_major_locator(mdates.MinuteLocator(byminute=[0, 30]))
        ax_d.xaxis.set_minor_locator(mdates.MinuteLocator(byminute=[15, 45]))
        ax_d.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax_d.set_xlabel("Time (UTC)")
        if j == 0:
            ax_s.set_ylabel("Strike exposure\n(dB re 1 µPa$^2$s)")
            ax_d.set_ylabel("Matched-filter envelope\n(dB re denoised noise level)")
        _panel_label(ax_s, f"{'abc'[j]})")
        _panel_label(ax_d, f"{'def'[j]})")
    lo, hi = axes[1, 0].get_ylim()
    axes[1, 0].set_ylim(lo, hi + 10)

    handles = [
        Line2D([], [], color=color, marker="o", ls="", ms=4, label=label)
        for _, label, color in _CHANNELS
    ] + [
        Line2D(
            [],
            [],
            color="0.4",
            lw=1.2,
            label=f"Threshold ({fa_rate_per_hour:.0f} false alarms/h)",
        ),
        Line2D([], [], color="0.4", marker="o", ls="", ms=3, label="Call, detected"),
        Line2D(
            [],
            [],
            color="0.4",
            marker="o",
            ls="",
            ms=3,
            mfc="white",
            label="Call, missed",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=5,
        frameon=False,
        handletextpad=0.3,
        columnspacing=1.2,
    )
    return fig


def plot_detection_curves(
    sweep_file: Path,
    fa_rates_per_hour: list[float] | None = None,
    operating_fa_per_hour: float | None = None,
) -> Figure:
    """Fraction of calls detected against false alarms per hour, one panel per site.

    Each curve traces the blind detector on one channel as the threshold
    offset is swept; dotted lines mark the comparison rates and a darker
    dashed line marks the operating point.
    """
    sweep = pl.read_csv(sweep_file)
    fig, axes = plt.subplots(
        1, 3, figsize=(7.0, 2.4), sharey=True, gridspec_kw={"wspace": 0.08}
    )
    for j, (ax, (sensor, title)) in enumerate(zip(axes, _SENSORS.items())):
        for ch, label, color in _CHANNELS:
            s = sweep.filter(
                (pl.col("sensor") == sensor) & (pl.col("channel") == ch)
            ).sort("fa_per_hour")
            ax.plot(s["fa_per_hour"], s["pd"], color=color, lw=1.2, label=label)
        for r in fa_rates_per_hour or []:
            if r != operating_fa_per_hour:
                ax.axvline(r, color="0.6", lw=0.6, ls=":", zorder=0)
        if operating_fa_per_hour is not None:
            ax.axvline(operating_fa_per_hour, color="0.25", lw=0.8, ls="--", zorder=0)
        ax.set_xscale("log")
        ax.set_xlim(3, 1000)
        ax.set_ylim(0, 1.02)
        ax.set_title(title)
        ax.set_xlabel("False alarms per hour")
        if j == 0:
            ax.set_ylabel("Fraction of calls detected")
        _panel_label(ax, f"{'abc'[j]})")
    axes[2].legend(loc="lower right", frameon=False)
    return fig
