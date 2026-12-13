"""Illustration of the blind detector on 60 s of Site B data (loud-strike period)."""

import sys
import tomllib

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from vineyard.detectability import DetectabilityConfig, detect, match, noise_level
from vineyard.evaluate import load_annotations

plt.style.use("config/scirep_fig_style.mplstyle")
SENSOR = "vla1"
T_A = np.datetime64(sys.argv[1] if len(sys.argv) > 1 else "2023-12-01T22:16:30", "us")
DUR = 60.0
COL = {"original": "#e8692e", "denoised": "#2a78d6"}
US = np.timedelta64(1, "us")

cfg = DetectabilityConfig(**tomllib.load(open("config/config.toml", "rb"))["detectability"])
z = np.load(cfg.envelope_dir / f"{SENSOR}_envelope.npz")
t0, b, lag = np.datetime64(str(z["t_start"]), "us"), float(z["bin_s"]), float(z["offset_s"])
summ = pl.read_csv(cfg.output_summary).filter(
    (pl.col("sensor") == SENSOR) & (pl.col("target_fa_per_hour") == 60.0)
)
ann = load_annotations(cfg.annotations_file if cfg.annotations_file else "data/acoustic/annotations_cleaned.csv")
ann = ann.filter(pl.col("sensor") == SENSOR)
call_all = (ann["time"].to_numpy().astype("datetime64[us]") - t0) / US * 1e-6
a0 = (T_A - t0) / US * 1e-6
i0, i1 = round(a0 / b), round((a0 + DUR) / b)
tt = np.arange(i0, i1) * b - a0
calls = call_all[(call_all > a0 - 5) & (call_all < a0 + DUR + 5)]

level = {ch: noise_level(z[ch], b, cfg) for ch in COL}
ref = np.median(level["denoised"])


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-12) / ref)


fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.6), sharex=True, sharey=True, gridspec_kw={"hspace": 0.3})
for ax, ch in zip(axes, ["original", "denoised"]):
    delta = summ.filter(pl.col("channel") == ch)["delta_db"][0]
    env = z[ch]
    peaks_all = detect(env, level[ch], delta, b, cfg)
    det_s = (peaks_all + 0.5) * b - lag
    m = match(det_s, call_all, cfg.match_tolerance_s)
    hit_det = np.zeros(len(det_s), bool)
    hit_det[m[m >= 0]] = True
    # peaks above threshold before merging (for illustration)
    from scipy.signal import find_peaks

    raw = find_peaks(env[i0:i1], height=(level[ch] * 10 ** (delta / 20))[i0:i1])[0] + i0

    # scoring layer: tolerance windows at the annotated calls
    for c in calls:
        x = c - a0 + lag  # annotation + matched-filter lag
        ax.axvspan(x - cfg.match_tolerance_s, x + cfg.match_tolerance_s, color="0.85", lw=0, zorder=0)

    ax.plot(tt, db(env[i0:i1]), color=COL[ch], lw=0.6, zorder=2)
    ax.plot(tt, db(level[ch][i0:i1]), color="0.35", lw=1.0, ls=":", zorder=3)
    ax.plot(tt, db(level[ch][i0:i1]) + delta, color="0.1", lw=1.2, zorder=3)
    ax.plot((raw - i0) * b, db(env[raw]), "o", ms=3, mfc="white", mec="0.4", mew=0.6, zorder=4)

    sel = (peaks_all >= i0) & (peaks_all < i1)
    for p, h in zip(peaks_all[sel], hit_det[sel]):
        x, y = (p - i0) * b, db(env[p])
        ax.plot(x, y + 2.5, marker="v", ms=6, color="black" if h else "#c0392b", zorder=5)
    # missed calls
    for k, c in enumerate(call_all):
        if a0 <= c <= a0 + DUR and m[k] < 0:
            ax.text(c - a0 + lag, 0.97, "missed", transform=ax.get_xaxis_transform(), ha="center",
                    va="top", fontsize=6, color="#c0392b")
    n_hit = int(np.sum(hit_det[sel]))
    n_fa = int(np.sum(~hit_det[sel]))
    n_calls = int(np.sum((call_all >= a0) & (call_all <= a0 + DUR)))
    ax.set_title(
        f"{ch.capitalize()}: offset {delta:.1f} dB; {n_hit} of {n_calls} calls found, {n_fa} false alarms in 60 s",
        loc="left", fontsize=7,
    )
    ax.set_ylabel("Matched-filter envelope\n(dB re denoised noise level)")
axes[1].set_xlabel(f"Time after {str(T_A)[11:19]} UTC (s)")
axes[0].set_xlim(0, DUR)
axes[0].set_ylim(-5, 42)

handles = [
    Line2D([], [], color="0.5", lw=0.6, label="Matched-filter envelope"),
    Line2D([], [], color="0.35", lw=1.0, ls=":", label="Noise level (running median, ±30 s)"),
    Line2D([], [], color="0.1", lw=1.2, label="Threshold (noise level + offset)"),
    Line2D([], [], color="0.4", marker="o", ls="", ms=3, mfc="white", label="Peak above threshold"),
    Line2D([], [], color="black", marker="v", ls="", ms=5, label="Detection (largest within 4.75 s) — hit"),
    Line2D([], [], color="#c0392b", marker="v", ls="", ms=5, label="Detection — false alarm"),
    Patch(color="0.85", label="Annotated call ±0.5 s (scoring only)"),
]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.92), ncol=3, frameon=False)
fig.savefig(sys.argv[2] if len(sys.argv) > 2 else "reports/figures/detector_illustration.png", dpi=300, bbox_inches="tight", facecolor="white")
