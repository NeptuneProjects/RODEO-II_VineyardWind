"""Per-sensor SNR of annotated fin whale calls: original vs denoised vs quiet,
in the waveform domain and the pulse-compressed (matched-filter) domain.

Domains
-------
  waveform -- {sensor}.h5     ch0 "Original Signal" / ch1 "Filtered Signal"
              bandpass 15-30 Hz (fin whale 20-Hz call band)
  pc       -- {sensor}_pc.h5  ch3 "PC Original Type 2" / ch5 "PC Denoised Type 2"
              bandpass 15-50 Hz (detector band, config [process.whale_detection])

Windows (s, relative to c = t_a + offset_sensor, as [start, stop))
-------
  sn      [-0.5, +0.5)  call + noise
  n       [-5.5, -0.5)  noise
  null_s  [-3.0, -2.0)  call-free "signal" window  } estimator null test
  null_n  [-8.0, -3.0)  call-free noise window     }
t_a is the manual annotation time. offset_sensor is the median envelope-peak lag
of *quiet-period* calls on the *original* channel, measured per sensor and
domain. It is independent of the piling data being evaluated, and it is not a
per-call peak pick, which would inflate SNR on noisy calls. Measured: waveform
~0 ms; PC +234/+264/+330 ms (3dvha/vla1/vla2).

Estimators
----------
  P      = mean(x^2) over a window (sample power; distribution-free, unbiased)
  SNR    = (P_sn - P_n) / P_n
  P_s    = P_sn - P_n                          (call power)
"Noise" is everything that is not the call, including pile-strike energy.
median(env^2)/ln2 ("ray", the production estimator) is also computed for
the null-test comparison. A calibrated estimator gives pooled
P_null_s / P_null_n ~ 0 dB.

Groups and comparisons (always per sensor; never pooled across sensors,
because the sensors sit in different acoustic environments)
---------------------------------------------------------------
  quiet         -- calls outside [process].time_ranges (no denoising applied)
  piling_orig   -- calls during piling, original channel
  piling_den    -- calls during piling, denoised channel
  A  piling_orig vs piling_den   paired:   denoising gain
  B  quiet vs piling_den         unpaired: residual piling impact after denoising
  C  quiet vs piling_orig        unpaired: piling impact before denoising
Unpaired comparisons are confounded by changes in received call level over the
session (the whale moves), so SNR differences are decomposed into call-power
(P_s) and noise-power (P_n) differences, and repeated against three quiet
baselines:
  all  -- every quiet call
  pre  -- quiet calls before piling began (21:00-21:07); received call level
          matches the piling calls most closely (whale is louder after 22:26)
  gap  -- quiet calls in pauses inside the piling span (closest in time; n~11)

PC domain only:
  detect         -- fraction of calls whose causal-filtered envelope peak (as
                    in process._detect_on_channel) exceeds the sensor threshold
                    x max(envelope over the whole file, same channel).
  false_trigger  -- fraction of call-free 1-s windows (null_s) whose envelope
                    peak exceeds the same threshold.
  sigma_t        -- timing error 1/(2 pi sqrt(beta^2 SNR)), as in
                    process.estimate_detection_snr (19-24 Hz chirp).

Usage:
    python scripts/snr_analysis.py --domain waveform
    python scripts/snr_analysis.py --domain pc
    python scripts/snr_analysis.py --domain pc --replot   # reuse per-call CSV
"""

import argparse
import json
import tomllib
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.fft import next_fast_len
from scipy.signal import butter, detrend, hilbert, sosfilt, sosfiltfilt
from scipy.stats import mannwhitneyu, wilcoxon
from tqdm import tqdm
from tritonoa.data.reader import read_hdf5_stats
from tritonoa.data.signal import bandpass as tritonoa_bandpass

from vineyard.evaluate import label_condition, load_annotations

CONFIG_FILE = Path("config/config.toml")
DATA_PATH = Path("data/acoustic/denoised")
ANNOTATIONS_FILE = Path("data/acoustic/annotations_cleaned.csv")
REPORT_DIR = Path("reports/evaluation")
FIG_DIR = Path("reports/figures")
SENSORS = ["3dvha", "vla1", "vla2"]

DOMAINS = {
    "waveform": {
        "file": "{sensor}.h5",
        "channels": {"original": 0, "denoised": 1},
        "band": (15.0, 30.0),
    },
    "pc": {
        "file": "{sensor}_pc.h5",
        "channels": {"original": 3, "denoised": 5},
        "band": (15.0, 50.0),
    },
}
FILTER_ORDER = 4
PAD_S = 3.0  # filter edge padding on each side of every read
WINDOWS = {
    "sn": (-0.5, 0.5),
    "n": (-5.5, -0.5),
    "null_s": (-3.0, -2.0),
    "null_n": (-8.0, -3.0),
}
READ_START_S = min(a for a, _ in WINDOWS.values())
READ_STOP_S = max(b for _, b in WINDOWS.values())
OFFSET_SEARCH_S = 1.5  # +/- search for the quiet-call envelope peak

# Timing-error model, as in process.estimate_detection_snr / config [tdoa]
F_LOW_HZ, F_HIGH_HZ = 19.0, 24.0
BETA_SQ = (F_LOW_HZ**2 + F_LOW_HZ * F_HIGH_HZ + F_HIGH_HZ**2) / 3.0

N_BOOT = 2000
GROUPS = {
    "quiet": ("quiet", "original"),
    "piling_orig": ("piling", "original"),
    "piling_den": ("piling", "denoised"),
}
COLORS = {"quiet": "0.45", "piling_orig": "#eb6834", "piling_den": "#2a78d6"}
LABELS = {
    "quiet": "quiet (no denoising)",
    "piling_orig": "piling, original",
    "piling_den": "piling, denoised",
}


# --- configuration ---------------------------------------------------------


def load_config() -> dict:
    with CONFIG_FILE.open("rb") as f:
        return tomllib.load(f)


def piling_ranges(config: dict) -> list[tuple[np.datetime64, np.datetime64]]:
    return [
        (np.datetime64(a, "us"), np.datetime64(b, "us"))
        for a, b in config["process"]["time_ranges"]
    ]


def detector_thresholds(config: dict) -> dict[str, float]:
    return {
        s["name"]: float(s["threshold"])
        for s in config["process"]["whale_detection"]["sensors"]
    }


# --- signal helpers --------------------------------------------------------


def envelope(x: np.ndarray) -> np.ndarray:
    """Hilbert amplitude envelope along the last axis (FFT-friendly length)."""
    n = x.shape[-1]
    return np.abs(hilbert(x, N=next_fast_len(n), axis=-1)[..., :n])


def sample_index(t: np.datetime64, t0: np.datetime64, fs: float) -> int:
    return round((t - t0) / np.timedelta64(1, "us") * 1e-6 * fs)


def measure_offset(dset, fs, t0, times, channel, sos) -> float:
    """Median envelope-peak lag (s) of the given calls relative to t_a."""
    pad = round(PAD_S * fs)
    half = round(OFFSET_SEARCH_S * fs)
    lags = []
    for t_a in times:
        c = sample_index(t_a, t0, fs)
        start, stop = c - half - pad, c + half + pad
        if start < 0 or stop > dset.shape[1]:
            continue
        x = sosfiltfilt(sos, dset[channel, start:stop])[pad:-pad]
        lags.append((np.argmax(envelope(x)) - half) / fs)
    return float(np.median(lags))


def detector_file_max(dset, stats, channel: int, band) -> float:
    """max(|hilbert|) over the whole file, filtered as process._detect_on_channel
    does it (linear detrend + tritonoa causal Butterworth bandpass)."""
    x = detrend(dset[channel, :][None, :], axis=-1)
    x = tritonoa_bandpass(x, band, float(stats.sampling_rate))
    return float(np.max(envelope(x[0])))


def window_metrics(x: np.ndarray, fs: float, t_rel0: float) -> dict[str, float]:
    """Mean-square and median(env^2)/ln2 powers in each window.

    x: zero-phase bandpassed waveform whose first sample is at t_rel0 (s, rel. c).
    """
    env_sq = envelope(x) ** 2
    out = {}
    for name, (a, b) in WINDOWS.items():
        # max(): rounding can put t_rel0 a sample after the earliest window
        # start, and a negative i0 would silently give an empty slice.
        i0, i1 = max(0, round((a - t_rel0) * fs)), round((b - t_rel0) * fs)
        out[f"ms_{name}"] = float(np.mean(x[i0:i1] ** 2))
        out[f"ray_{name}"] = float(np.median(env_sq[i0:i1]) / np.log(2.0))
    return out


# --- extraction -----------------------------------------------------------


def extract(domain: str, config: dict) -> tuple[pl.DataFrame, dict]:
    """Per-call window powers for both stages, all sensors (serial: one HDF5
    slice read + filter per call takes ~15 ms, so the whole run is I/O-light)."""
    spec = DOMAINS[domain]
    band = spec["band"]
    ranges = piling_ranges(config)
    thresholds = detector_thresholds(config)
    ann = label_condition(load_annotations(ANNOTATIONS_FILE), "time", ranges)
    rows, meta = [], {"offset_s": {}, "file_max": {}}

    for sensor in SENSORS:
        sann = ann.filter(pl.col("sensor") == sensor)
        path = DATA_PATH / spec["file"].format(sensor=sensor)
        with h5py.File(path, "r") as f:
            stats = read_hdf5_stats(f)
            fs = float(stats.sampling_rate)
            t0 = stats.time_init
            dset = f["data"]
            # Same 4th-order Butterworth as tritonoa.data.signal.bandpass; applied
            # zero-phase for window powers and causally for detector peaks.
            sos = butter(FILTER_ORDER, band, btype="bandpass", fs=fs, output="sos")
            pad = round(PAD_S * fs)

            quiet_times = sann.filter(pl.col("condition") == "quiet")["time"].to_numpy()
            offset = measure_offset(
                dset, fs, t0, quiet_times, spec["channels"]["original"], sos
            )
            meta["offset_s"][sensor] = offset

            if domain == "pc":
                meta["file_max"][sensor] = {
                    stage: detector_file_max(dset, stats, ch, band)
                    for stage, ch in tqdm(
                        spec["channels"].items(), desc=f"{sensor} file max", leave=False
                    )
                }

            chans = list(spec["channels"].values())
            for t_a, cond in tqdm(
                sann.select("time", "condition").iter_rows(),
                total=len(sann),
                desc=f"{domain} {sensor}",
            ):
                c = sample_index(np.datetime64(t_a), t0, fs) + round(offset * fs)
                start = c + round((READ_START_S - PAD_S) * fs)
                stop = c + round((READ_STOP_S + PAD_S) * fs)
                if start < 0 or stop > dset.shape[1]:
                    continue
                raw = dset[chans, start:stop]
                x = sosfiltfilt(sos, raw, axis=-1)[:, pad:-pad]
                t_rel0 = (start + pad - c) / fs
                if domain == "pc":
                    # Causal filter over the padded read; peak searched in the
                    # sn window widened by 0.25 s for the filter's group delay.
                    env_det = envelope(sosfilt(sos, raw, axis=-1))
                    i0 = round((WINDOWS["sn"][0] - (READ_START_S - PAD_S)) * fs)
                    i1 = round((WINDOWS["sn"][1] + 0.25 - (READ_START_S - PAD_S)) * fs)
                    j0 = round((WINDOWS["null_s"][0] - (READ_START_S - PAD_S)) * fs)
                    j1 = round((WINDOWS["null_s"][1] - (READ_START_S - PAD_S)) * fs)
                for k, (stage, xi) in enumerate(zip(spec["channels"], x)):
                    row = {
                        "sensor": sensor,
                        "time": t_a,
                        "condition": cond,
                        "stage": stage,
                    } | window_metrics(xi, fs, t_rel0)
                    if domain == "pc":
                        row["env_peak"] = float(env_det[k, i0:i1].max())
                        row["env_peak_null"] = float(env_det[k, j0:j1].max())
                    rows.append(row)

    df = pl.DataFrame(rows)
    df = df.with_columns(
        ((pl.col("ms_sn") - pl.col("ms_n")) / pl.col("ms_n")).alias("snr"),
        ((pl.col("ms_sn") - pl.col("ray_n")) / pl.col("ray_n")).alias("snr_ray"),
        (pl.col("ms_sn") - pl.col("ms_n")).alias("p_s"),
        (pl.col("ms_null_s") / pl.col("ms_null_n")).alias("null_ratio"),
        (pl.col("ms_null_s") / pl.col("ray_null_n")).alias("null_ratio_ray"),
    )
    if domain == "pc":
        df = add_detector_columns(df, meta["file_max"], thresholds)
    first, last = min(a for a, _ in ranges), max(b for _, b in ranges)
    df = df.with_columns(
        pl.when(pl.col("condition") != "quiet")
        .then(None)
        .when(pl.col("time") < first)
        .then(pl.lit("pre"))
        .when(pl.col("time") <= last)
        .then(pl.lit("gap"))
        .otherwise(pl.lit("post"))
        .alias("quiet_period")
    )
    return df, meta


def add_detector_columns(df, file_max, thresholds) -> pl.DataFrame:
    own = pl.Series(
        [file_max[s][st] for s, st in df.select("sensor", "stage").iter_rows()]
    )
    thr = pl.Series([thresholds[s] for s in df["sensor"]])
    snr = df["snr"].to_numpy()
    sigma_t = np.where(
        snr > 0,
        1.0 / (2.0 * np.pi * np.sqrt(BETA_SQ * np.clip(snr, 1e-12, None))),
        np.inf,
    )
    return df.with_columns(
        (pl.col("env_peak") / own >= thr).alias("detect"),
        (pl.col("env_peak_null") / own >= thr).alias("false_trigger"),
        pl.Series("sigma_t_ms", sigma_t * 1e3),
    )


# --- statistics -----------------------------------------------------------


def db(v):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10.0 * np.log10(v)


def median_db(lin: np.ndarray) -> float:
    """dB of the median of linear values (rank-based, so SNR <= 0 calls count)."""
    m = np.median(lin)
    return float(db(m)) if m > 0 else float("nan")


def boot(stat, arrays, rng, paired=True) -> tuple[float, float]:
    """95% percentile-bootstrap CI. paired=True resamples rows jointly;
    otherwise each array is resampled independently."""
    vals = []
    for _ in range(N_BOOT):
        if paired:
            idx = rng.integers(0, len(arrays[0]), len(arrays[0]))
            vals.append(stat(*(a[idx] for a in arrays)))
        else:
            vals.append(stat(*(a[rng.integers(0, len(a), len(a))] for a in arrays)))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def group(df, sensor, name, period: str = "all") -> pl.DataFrame:
    cond, stage = GROUPS[name]
    g = df.filter(
        (pl.col("sensor") == sensor)
        & (pl.col("condition") == cond)
        & (pl.col("stage") == stage)
    )
    return g if period == "all" else g.filter(pl.col("quiet_period") == period)


def paired_piling(df, sensor) -> pl.DataFrame:
    cols = ["snr", "snr_ray", "p_s", "ms_n"]
    o = group(df, sensor, "piling_orig").select(
        "time", *[pl.col(c).alias(f"{c}_orig") for c in cols]
    )
    d = group(df, sensor, "piling_den").select(
        "time", *[pl.col(c).alias(f"{c}_den") for c in cols]
    )
    return o.join(d, on="time")


def summarize(df: pl.DataFrame, domain: str) -> pl.DataFrame:
    """Long-format table: sensor, section, item, metric, value, ci_lo, ci_hi, n, p."""
    rng = np.random.default_rng(0)
    out = []

    def add(sensor, section, item, metric, value, ci=(np.nan, np.nan), n=None, p=None):
        out.append(
            {
                "sensor": sensor,
                "section": section,
                "item": item,
                "metric": metric,
                "value": float(value),
                "ci_lo": ci[0],
                "ci_hi": ci[1],
                "n": n,
                "p": None if p is None else float(p),
            }
        )

    for sensor in SENSORS:
        # -- group descriptives
        for name in GROUPS:
            g = group(df, sensor, name)
            snr = g["snr"].to_numpy()
            n = len(g)
            add(
                sensor,
                "group",
                name,
                "median_snr_db",
                median_db(snr),
                boot(median_db, [snr], rng),
                n,
            )
            add(sensor, "group", name, "frac_snr_le_0", np.mean(snr <= 0), n=n)
            ps = g["p_s"].to_numpy()
            add(
                sensor,
                "group",
                name,
                "median_call_power_db",
                median_db(ps),
                boot(median_db, [ps], rng),
                n,
            )
            pn = g["ms_n"].to_numpy()
            add(
                sensor,
                "group",
                name,
                "median_noise_power_db",
                median_db(pn),
                boot(median_db, [pn], rng),
                n,
            )
            if domain == "pc":
                for col in ["detect", "false_trigger"]:
                    v = g[col].to_numpy().astype(float)
                    add(
                        sensor,
                        "group",
                        name,
                        f"frac_{col}",
                        v.mean(),
                        boot(np.mean, [v], rng),
                        n,
                    )
                st = g["sigma_t_ms"].to_numpy()
                add(
                    sensor,
                    "group",
                    name,
                    "median_sigma_t_ms",
                    np.median(st),
                    boot(np.median, [st], rng),
                    n,
                )
            # null test, both estimators
            for est, col, den in [
                ("ms", "null_ratio", "ms_null_n"),
                ("ray", "null_ratio_ray", "ray_null_n"),
            ]:
                num, dd = g["ms_null_s"].to_numpy(), g[den].to_numpy()
                pooled = lambda a, b: db(a.sum() / b.sum())
                add(
                    sensor,
                    "null_test",
                    name,
                    f"pooled_bias_db_{est}",
                    pooled(num, dd),
                    boot(pooled, [num, dd], rng),
                    n,
                )
                r = db(g[col].to_numpy())
                add(
                    sensor, "null_test", name, f"p05_db_{est}", np.percentile(r, 5), n=n
                )
                add(
                    sensor,
                    "null_test",
                    name,
                    f"p95_db_{est}",
                    np.percentile(r, 95),
                    n=n,
                )

        # -- A: paired denoising gain
        pp = paired_piling(df, sensor)
        so, sd = pp["snr_orig"].to_numpy(), pp["snr_den"].to_numpy()
        ok = (so > 0) & (sd > 0)
        g = db(sd[ok] / so[ok])
        add(
            sensor,
            "A_orig_vs_den",
            "piling",
            "median_gain_db",
            np.median(g),
            boot(np.median, [g], rng),
            int(ok.sum()),
            wilcoxon(sd - so).pvalue,
        )
        add(
            sensor,
            "A_orig_vs_den",
            "piling",
            "frac_improved",
            np.mean(sd > so),
            n=len(so),
        )
        sro, srd = pp["snr_ray_orig"].to_numpy(), pp["snr_ray_den"].to_numpy()
        okr = (sro > 0) & (srd > 0)
        add(
            sensor,
            "A_orig_vs_den",
            "piling",
            "median_gain_db_ray_estimator",
            np.median(db(srd[okr] / sro[okr])),
            n=int(okr.sum()),
        )
        no, nd = pp["ms_n_orig"].to_numpy(), pp["ms_n_den"].to_numpy()
        nr = db(no / nd)
        add(
            sensor,
            "A_orig_vs_den",
            "piling",
            "median_noise_reduction_db",
            np.median(nr),
            boot(np.median, [nr], rng),
            len(nr),
        )
        po, pd_ = pp["p_s_orig"].to_numpy(), pp["p_s_den"].to_numpy()
        ratio = lambda a, b: db(b.sum() / a.sum())
        add(
            sensor,
            "A_orig_vs_den",
            "piling",
            "call_power_retained_db",
            ratio(po, pd_),
            boot(ratio, [po, pd_], rng),
            len(po),
        )

        # -- B, C: quiet vs piling, against each quiet baseline
        for section, other in [
            ("B_quiet_vs_den", "piling_den"),
            ("C_quiet_vs_orig", "piling_orig"),
        ]:
            for period in ["all", "pre", "gap"]:
                item = f"{period}_quiet"
                q = group(df, sensor, "quiet", period)
                o = group(df, sensor, other)
                for col, metric in [
                    ("snr", "snr"),
                    ("p_s", "call_power"),
                    ("ms_n", "noise_power"),
                ]:
                    a, b = q[col].to_numpy(), o[col].to_numpy()
                    diff = lambda a, b: median_db(b) - median_db(a)
                    p = mannwhitneyu(b, a).pvalue if metric == "snr" else None
                    add(
                        sensor,
                        section,
                        item,
                        f"{metric}_diff_db (piling - quiet)",
                        diff(a, b),
                        boot(diff, [a, b], rng, paired=False),
                        len(a),
                        p,
                    )
    return pl.DataFrame(out)


def print_summary(s: pl.DataFrame, domain: str) -> None:
    def fmt(r):
        v = f"{r['value']:+7.2f}"
        if np.isfinite(r["ci_lo"]):
            v += f"  [{r['ci_lo']:+6.2f}, {r['ci_hi']:+6.2f}]"
        if r["n"] is not None:
            v += f"  n={r['n']}"
        if r["p"] is not None:
            v += f"  p={r['p']:.1e}"
        return v

    for sensor in SENSORS:
        print(f"\n===== {domain.upper()} | {sensor} =====")
        for r in s.filter(pl.col("sensor") == sensor).iter_rows(named=True):
            print(f"  {r['section']:<16}{r['item']:<12}{r['metric']:<40}{fmt(r)}")


# --- figure ---------------------------------------------------------------


def plot(df, meta, domain, ranges, path: Path) -> None:
    fig, axes = plt.subplots(4, 3, figsize=(16, 18), constrained_layout=True)
    floor = -20.0
    clip_db = lambda v: np.maximum(db(np.where(v > 0, v, 1e-12)), floor)

    for j, sensor in enumerate(SENSORS):
        # (a) time series: call power (denoised) and noise power, both stages
        ax = axes[0, j]
        for a, b in ranges:
            ax.axvspan(a, b, color="0.92", lw=0)
        for name, marker, col in [
            ("piling_orig", ".", "ms_n"),
            ("piling_den", ".", "ms_n"),
            ("quiet", ".", "ms_n"),
        ]:
            g = group(df, sensor, name)
            ax.plot(
                g["time"],
                db(g[col].to_numpy()),
                marker,
                ms=3,
                color=COLORS[name],
                label=f"noise P_n, {LABELS[name]}",
            )
        # P_s <= 0 (call below the noise estimate) has no dB value; omit it.
        sig = df.filter(
            (pl.col("sensor") == sensor)
            & (pl.col("stage") == "denoised")
            & (pl.col("p_s") > 0)
        )
        ax.plot(
            sig["time"],
            db(sig["p_s"].to_numpy()),
            "x",
            ms=3,
            color="k",
            label="call power P_s (denoised ch.)",
        )
        ax.set(
            title=f"{sensor}: (a) call and noise power over session",
            ylabel="Power (dB re 1 µPa²)"
            if domain == "waveform"
            else "Power (dB, relative PC units)",
        )
        ax.tick_params(axis="x", labelrotation=30)
        if j == 0:
            ax.legend(fontsize=7, loc="lower left")

        # (b) SNR distributions per group
        ax = axes[1, j]
        bins = np.arange(floor, 46, 2)
        for name in GROUPS:
            snr = group(df, sensor, name)["snr"].to_numpy()
            ax.hist(
                clip_db(snr),
                bins,
                histtype="step",
                lw=2,
                color=COLORS[name],
                label=f"{LABELS[name]} (median {median_db(snr):.1f} dB)",
            )
        snr = group(df, sensor, "quiet", "pre")["snr"].to_numpy()
        ax.hist(
            clip_db(snr),
            bins,
            histtype="step",
            lw=1.5,
            ls="--",
            color=COLORS["quiet"],
            label=f"quiet, pre-piling only (median {median_db(snr):.1f} dB)",
        )
        ax.set(
            title="(b) SNR by group",
            xlabel=f"SNR (dB; ≤ {floor:.0f} at floor)",
            ylabel="Calls",
        )
        ax.legend(fontsize=7)

        # (c) paired SNR during piling
        ax = axes[2, j]
        pp = paired_piling(df, sensor)
        so, sd = clip_db(pp["snr_orig"].to_numpy()), clip_db(pp["snr_den"].to_numpy())
        ax.scatter(
            so, sd, s=12, facecolor="none", edgecolor=COLORS["piling_den"], lw=0.8
        )
        lim = [floor, max(so.max(), sd.max()) + 2]
        ax.plot(lim, lim, color="0.3", lw=1, ls="--", label="no change")
        ax.set(
            xlim=lim,
            ylim=lim,
            xlabel="SNR, original (dB)",
            ylabel="SNR, denoised (dB)",
            title="(c) Paired SNR, piling calls",
        )
        ax.legend(fontsize=7, loc="lower right")

        # (d) estimator null test, piling, both stages, both estimators
        ax = axes[3, j]
        nb = np.arange(-15, 15.5, 1)
        for name in ["piling_orig", "piling_den"]:
            g = group(df, sensor, name)
            for col, den, ls, est in [
                ("null_ratio", "ms_null_n", "-", "mean-square"),
                ("null_ratio_ray", "ray_null_n", ":", "median/ln2"),
            ]:
                pooled = db(g["ms_null_s"].sum() / g[den].sum())
                ax.hist(
                    db(g[col].to_numpy()),
                    nb,
                    histtype="step",
                    lw=1.8,
                    ls=ls,
                    color=COLORS[name],
                    label=f"{LABELS[name]}, {est}: pooled {pooled:+.1f} dB",
                )
        ax.axvline(0, color="0.3", lw=1)
        ax.set(
            xlabel="P(call-free 1 s) / P_n (dB)",
            ylabel="Windows",
            title="(d) Null test (0 dB = unbiased)",
        )
        ax.legend(fontsize=6.5)

    offs = ", ".join(f"{s} {1e3 * v:+.0f} ms" for s, v in meta["offset_s"].items())
    band = DOMAINS[domain]["band"]
    fig.suptitle(
        f"{domain} domain, {band[0]:g}–{band[1]:g} Hz — per sensor "
        f"(window offsets: {offs})",
        fontsize=13,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    print(f"Saved: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--domain", choices=list(DOMAINS), required=True)
    parser.add_argument(
        "--replot", action="store_true", help="reuse saved per-call CSV"
    )
    args = parser.parse_args()
    config = load_config()
    calls_csv = REPORT_DIR / f"snr_{args.domain}_calls.csv"
    meta_json = REPORT_DIR / f"snr_{args.domain}_meta.json"

    if args.replot and calls_csv.exists():
        df = pl.read_csv(calls_csv, try_parse_dates=True)
        meta = json.loads(meta_json.read_text())
    else:
        df, meta = extract(args.domain, config)
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        df.write_csv(calls_csv)
        meta_json.write_text(json.dumps(meta, indent=2))
        print(f"Saved: {calls_csv}")

    summary = summarize(df, args.domain)
    summary.write_csv(REPORT_DIR / f"snr_{args.domain}_summary.csv")
    print_summary(summary, args.domain)
    plot(
        df, meta, args.domain, piling_ranges(config), FIG_DIR / f"snr_{args.domain}.png"
    )


if __name__ == "__main__":
    main()
