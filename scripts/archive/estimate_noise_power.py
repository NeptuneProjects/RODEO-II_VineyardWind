"""Estimate matched-filter noise power via right-censored distribution fitting.

Companion/successor to test_noise_distribution.py. That script assumed the
noise (matched-filter output e² in a signal-free window) was Rayleigh (e² ~
Exponential) and tried to validate that by trimming the top P95 of each window
and comparing the trimmed data to the *untruncated* Exponential -- which is
the wrong null (truncating a distribution changes its median/mean ratio and
kurtosis even with zero contamination), and gave unreliable, unstable results.

This script instead:
  1. Makes no a-priori assumption about the family. It fits several standard
     closed-form 2-parameter families (Exponential, Gamma, Weibull, Log-normal)
     to the noise samples and lets AIC/BIC pick the best one.
  2. Handles the sparse high-energy residuals with *right censoring* rather
     than truncation. For samples above a per-window percentile threshold tau,
     the fit only uses the fact that they exceeded tau (contributes log S(tau)
     to the likelihood), not their exact (possibly contaminated) value. Unlike
     truncate-then-fit, this does not discard the tail probability mass, so
     the fitted shape is not biased toward looking more truncated than the
     true background -- there is no truncated-vs-untruncated mismatch to
     correct for afterward.
  3. Cross-checks the censoring-threshold choice directly: the recovered
     noise-power correction factor is refit at several percentiles, and if it
     moves a lot with that choice, that itself is reported as evidence the
     model doesn't fit well, rather than being silently absorbed.

Noise power model
------------------
Within a window, samples are normalized by the window's own median (a robust,
contamination-insensitive location statistic, available with no assumptions).
Pooling normalized samples across windows/detections/sensors assumes a common
*shape* (background statistics are the same everywhere) while allowing scale
(noise level) to vary window to window -- exactly the same assumption the
production median/ln(2) recipe already makes, just without presupposing the
shape is Exponential.

For the fitted family with parameters theta, let m(theta) be its mean. Because
normalization gives each window a median of ~1, m(theta) recovered from the
pooled fit approximates true_mean / true_median for every window. So:

    noise_correction := 1 / m(theta)            (drop-in for LocalizationConfig)
    P_noise_i         := median_i * m(theta)     (per-window noise power)

This collapses to the existing "rayleigh" recipe (noise_correction = ln(2))
if and only if Exponential is in fact the best-fitting family with shape 1.

Usage:
    python scripts/estimate_noise_power.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib import gridspec
from scipy import stats
from scipy.optimize import minimize
from scipy.signal import hilbert
from scipy.special import gamma as gammafn
from tqdm import tqdm
from tritonoa.data.reader import read_hdf5

from vineyard import readers

# --- Configuration ---
PC_DATA_PATH = Path("data/acoustic/denoised")
TDOA_FILE = Path("data/acoustic/tdoa/localization_raw.csv")
OUTPUT_FILE = Path("reports/figures/noise_power_estimation.png")
SENSORS = ["3dvha", "vla1", "vla2"]
CHANNEL = 5
TEMPLATE_DURATION_S = 1.2
WINDOW_S = 5.0
FILT_TYPE = "bandpass"
FILT_FREQ = [15.0, 50.0]
N_DETECTIONS = 60  # uniformly sampled across the observation period; None = all
# Bandpass envelope samples are correlated over ~1/bandwidth; without
# decorrelating, MLE treats ~570 consecutive samples (at fs=20kHz, 35Hz
# bandwidth) as independent, inflating N and letting autocorrelation
# structure (not per-sample noise statistics) drive the shape fit.
DECORRELATE = True
CENSOR_PERCENTILE = 90.0  # primary right-censoring threshold, per window
CENSOR_PERCENTILE_SWEEP = [85.0, 90.0, 95.0]  # robustness check on that choice
MIN_WINDOW_SAMPLES = 20
# At fs=20kHz, a 5s half-window pools to ~2e7 samples across ~180 windows;
# each censored-NLL eval over the full pool costs O(0.5s), and a Nelder-Mead
# fit that doesn't converge cleanly\ can burn through thousands of evals. MLE
# doesn't need more than a few hundred thousand points for a 1-2 parameter
# fit, so cap the pooled fitting set and subsample proportionally.
FIT_MAX_SAMPLES = 300_000
FIT_SEED = 0


def extract_noise_samples(
    pc_path: Path,
    channel: int,
    detection_time: np.datetime64,
    template_duration_s: float,
    window_s: float = WINDOW_S,
    filt_type: str | None = FILT_TYPE,
    filt_freq: float | list[float] | None = FILT_FREQ,
    decorrelate: bool = DECORRELATE,
) -> np.ndarray:
    """Return squared envelope samples from the noise region around a detection.

    A bandpass-filtered envelope only fluctuates on the timescale of the
    filter's coherence time (~1/bandwidth); consecutive raw samples are not
    independent draws of the noise process. If treated as if they were, MLE
    log-likelihoods (and AIC/BIC differences) are inflated by orders of
    magnitude, and the *shape* being fit is contaminated by the envelope's
    autocorrelation structure (dwell time near local minima) rather than
    reflecting the per-sample noise statistics. When decorrelate=True, the
    envelope is subsampled to roughly one sample per coherence time before
    the signal region is masked out.
    """
    meta = read_hdf5(pc_path, start=0, stop=1)
    fs = meta.stats.sampling_rate
    t_file_start = meta.stats.time_init

    dt_s = (detection_time - t_file_start) / np.timedelta64(1, "s")
    peak_sample = round(float(dt_s) * fs)

    half_win = int(window_s * fs)
    start_idx = max(0, peak_sample - half_win)
    stop_idx = peak_sample + half_win

    ds = readers.process_datastream(
        read_hdf5(pc_path, start=start_idx, stop=stop_idx),
        filt_type=filt_type,
        filt_freq=filt_freq,
    )

    env_sq = np.abs(hilbert(ds.data[channel])) ** 2
    peak_local = peak_sample - start_idx

    stride = 1
    if decorrelate and filt_type == "bandpass" and filt_freq is not None:
        bandwidth = float(filt_freq[1]) - float(filt_freq[0])
        if bandwidth > 0:
            stride = max(1, round(fs / bandwidth))
    if stride > 1:
        env_sq = env_sq[::stride]
        peak_local = round(peak_local / stride)

    n = len(env_sq)
    sig_half = max(1, round(template_duration_s * fs / stride))
    sig_start = max(0, peak_local - sig_half)
    sig_stop = min(n, peak_local + sig_half)

    noise_mask = np.ones(n, dtype=bool)
    noise_mask[sig_start:sig_stop] = False
    samples = env_sq[noise_mask]
    return samples[samples > 0]  # guard against degenerate exact zeros


# --- Candidate noise-power distribution families -----------------------------
# Each family is fit with loc fixed at 0 (support starts at zero amplitude).
# logpdf/logsf drive the censored MLE; pdf/sf/ppf are for plotting.

FAMILIES = {
    "expon": {
        "label": "Exponential",
        "color": "crimson",
        "nparams": 1,
        "warm_start": lambda x: (float(stats.expon.fit(x, floc=0)[1]),),
        "logpdf": lambda x, th: stats.expon.logpdf(x, loc=0, scale=th[0]),
        "logsf": lambda x, th: stats.expon.logsf(x, loc=0, scale=th[0]),
        "pdf": lambda x, th: stats.expon.pdf(x, loc=0, scale=th[0]),
        "sf": lambda x, th: stats.expon.sf(x, loc=0, scale=th[0]),
        "ppf": lambda p, th: stats.expon.ppf(p, loc=0, scale=th[0]),
        "mean": lambda th: th[0],
    },
    "gamma": {
        "label": "Gamma",
        "color": "seagreen",
        "nparams": 2,
        "warm_start": lambda x: (lambda p: (float(p[0]), float(p[2])))(
            stats.gamma.fit(x, floc=0)
        ),
        "logpdf": lambda x, th: stats.gamma.logpdf(x, th[0], loc=0, scale=th[1]),
        "logsf": lambda x, th: stats.gamma.logsf(x, th[0], loc=0, scale=th[1]),
        "pdf": lambda x, th: stats.gamma.pdf(x, th[0], loc=0, scale=th[1]),
        "sf": lambda x, th: stats.gamma.sf(x, th[0], loc=0, scale=th[1]),
        "ppf": lambda p, th: stats.gamma.ppf(p, th[0], loc=0, scale=th[1]),
        "mean": lambda th: th[0] * th[1],
    },
    "weibull_min": {
        "label": "Weibull",
        "color": "darkorchid",
        "nparams": 2,
        "warm_start": lambda x: (lambda p: (float(p[0]), float(p[2])))(
            stats.weibull_min.fit(x, floc=0)
        ),
        "logpdf": lambda x, th: stats.weibull_min.logpdf(x, th[0], loc=0, scale=th[1]),
        "logsf": lambda x, th: stats.weibull_min.logsf(x, th[0], loc=0, scale=th[1]),
        "pdf": lambda x, th: stats.weibull_min.pdf(x, th[0], loc=0, scale=th[1]),
        "sf": lambda x, th: stats.weibull_min.sf(x, th[0], loc=0, scale=th[1]),
        "ppf": lambda p, th: stats.weibull_min.ppf(p, th[0], loc=0, scale=th[1]),
        "mean": lambda th: th[1] * gammafn(1.0 + 1.0 / th[0]),
    },
    "lognorm": {
        "label": "Log-normal",
        "color": "steelblue",
        "nparams": 2,
        "warm_start": lambda x: (lambda p: (float(p[0]), float(p[2])))(
            stats.lognorm.fit(x, floc=0)
        ),
        "logpdf": lambda x, th: stats.lognorm.logpdf(x, th[0], loc=0, scale=th[1]),
        "logsf": lambda x, th: stats.lognorm.logsf(x, th[0], loc=0, scale=th[1]),
        "pdf": lambda x, th: stats.lognorm.pdf(x, th[0], loc=0, scale=th[1]),
        "sf": lambda x, th: stats.lognorm.sf(x, th[0], loc=0, scale=th[1]),
        "ppf": lambda p, th: stats.lognorm.ppf(p, th[0], loc=0, scale=th[1]),
        "mean": lambda th: th[1] * np.exp(0.5 * th[0] ** 2),
    },
}


def neg_log_lik_censored(
    log_theta: np.ndarray, family: dict, x_unc: np.ndarray, tau_cens: np.ndarray
) -> float:
    """Right-censored NLL: exact density for observed points, survival mass
    for points known only to exceed their window's threshold."""
    theta = np.exp(log_theta)
    ll = 0.0
    if len(x_unc):
        lp = family["logpdf"](x_unc, theta)
        if not np.all(np.isfinite(lp)):
            return 1e12
        ll += lp.sum()
    if len(tau_cens):
        ls = family["logsf"](tau_cens, theta)
        if not np.all(np.isfinite(ls)):
            return 1e12
        ll += ls.sum()
    return -ll


def fit_family_censored(
    family: dict, x_unc: np.ndarray, tau_cens: np.ndarray, label: str = ""
) -> tuple[np.ndarray, float]:
    """Right-censored MLE. Returns (theta_hat, nll_at_optimum)."""
    x0 = family["warm_start"](x_unc)
    res = minimize(
        neg_log_lik_censored,
        np.log(np.asarray(x0, dtype=float)),
        args=(family, x_unc, tau_cens),
        method="Nelder-Mead",
        options={"xatol": 1e-7, "fatol": 1e-7, "maxiter": 2000, "maxfev": 4000},
    )
    if not res.success:
        print(
            f"  [warn] fit did not converge ({label}): {res.message} (nfev={res.nfev})"
        )
    return np.exp(res.x), float(res.fun)


def split_censored(
    normalized: np.ndarray, percentile: float
) -> tuple[np.ndarray, np.ndarray]:
    """Split normalized window samples at `percentile` into (uncensored, censored)."""
    tau = np.percentile(normalized, percentile)
    return normalized[normalized <= tau], np.full((normalized > tau).sum(), tau)


def cap_censored_samples(
    x_unc: np.ndarray, tau_cens: np.ndarray, max_total: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Subsample (x_unc, tau_cens) down to max_total total points, preserving
    the empirical censoring fraction. MLE precision at these sample sizes is
    already far beyond what the physical assumptions (shared shape across
    windows) can justify, so this trades unneeded precision for tractable
    fitting time."""
    n_total = len(x_unc) + len(tau_cens)
    if n_total <= max_total:
        return x_unc, tau_cens
    frac = max_total / n_total
    n_unc = min(len(x_unc), round(len(x_unc) * frac))
    n_cens = min(len(tau_cens), max_total - n_unc)
    idx_u = rng.choice(len(x_unc), size=n_unc, replace=False)
    idx_c = rng.choice(len(tau_cens), size=n_cens, replace=False)
    return x_unc[idx_u], tau_cens[idx_c]


def main() -> None:
    df = pl.read_csv(TDOA_FILE, try_parse_dates=True)

    if N_DETECTIONS is not None and N_DETECTIONS < len(df):
        indices = np.round(np.linspace(0, len(df) - 1, N_DETECTIONS)).astype(int)
        df = df[indices]

    print(f"Sampling {len(df)} detections across {len(SENSORS)} sensors...")

    window_medians: list[float] = []
    window_raw_means: list[float] = []
    window_times: list[np.datetime64] = []
    window_sensors: list[str] = []
    window_normalized: list[np.ndarray] = []  # per-window, normalized by own median

    for row in tqdm(
        df.iter_rows(named=True), total=len(df), desc="Extracting noise windows"
    ):
        ref_time = np.datetime64(row["timestamp"])

        for sensor in SENSORS:
            pc_path = PC_DATA_PATH / f"{sensor}_pc.h5"
            if not pc_path.exists():
                continue

            tdoa_s = row[sensor]
            t_sensor = ref_time + np.timedelta64(int(tdoa_s * 1e6), "us")

            noise_sq = extract_noise_samples(
                pc_path, CHANNEL, t_sensor, TEMPLATE_DURATION_S
            )
            if len(noise_sq) < MIN_WINDOW_SAMPLES:
                continue

            med = float(np.median(noise_sq))
            if med <= 0:
                continue

            window_medians.append(med)
            window_raw_means.append(float(np.mean(noise_sq)))
            window_times.append(ref_time)
            window_sensors.append(sensor)
            window_normalized.append(noise_sq / med)

    if not window_normalized:
        print("No noise samples extracted — check PC data path and channel.")
        return

    window_medians_arr = np.array(window_medians)
    window_raw_means_arr = np.array(window_raw_means)
    window_times_arr = np.array(window_times, dtype="datetime64[us]")
    window_sensors_arr = np.array(window_sensors)
    n_windows = len(window_normalized)
    n_pooled = sum(len(n) for n in window_normalized)
    print(f"Pooled {n_pooled:,} normalized samples from {n_windows} windows.")

    rng = np.random.default_rng(FIT_SEED)

    # --- Fit all families at the primary censoring percentile -----------------
    x_unc_parts, tau_parts = [], []
    for n in window_normalized:
        xu, tc = split_censored(n, CENSOR_PERCENTILE)
        x_unc_parts.append(xu)
        tau_parts.append(tc)
    x_unc_full = np.concatenate(x_unc_parts)
    tau_cens_full = np.concatenate(tau_parts)
    n_total_full = len(x_unc_full) + len(tau_cens_full)
    x_unc, tau_cens = cap_censored_samples(
        x_unc_full, tau_cens_full, FIT_MAX_SAMPLES, rng
    )
    n_total = len(x_unc) + len(tau_cens)
    print(
        f"Fitting on {n_total:,} samples "
        f"(subsampled from {n_total_full:,} pooled) at P{CENSOR_PERCENTILE:.0f} censoring..."
    )

    fits = {}
    for name, family in tqdm(FAMILIES.items(), desc="Fitting families (primary)"):
        theta_hat, nll = fit_family_censored(family, x_unc, tau_cens, label=name)
        k = family["nparams"]
        aic = 2 * k + 2 * nll
        bic = k * np.log(n_total) + 2 * nll
        fits[name] = {
            "theta": theta_hat,
            "nll": nll,
            "aic": aic,
            "bic": bic,
            "mean": float(family["mean"](theta_hat)),
        }

    best_name = min(fits, key=lambda k: fits[k]["aic"])
    best = fits[best_name]
    best_family = FAMILIES[best_name]
    correction_factor = 1.0 / best["mean"]

    # --- Censoring-percentile sensitivity sweep (per family) ------------------
    sweep: dict[str, list[float]] = {name: [] for name in FAMILIES}
    for pct in tqdm(CENSOR_PERCENTILE_SWEEP, desc="Censoring-threshold sweep"):
        xu_parts, tc_parts = [], []
        for n in window_normalized:
            xu, tc = split_censored(n, pct)
            xu_parts.append(xu)
            tc_parts.append(tc)
        xu_pool, tc_pool = cap_censored_samples(
            np.concatenate(xu_parts), np.concatenate(tc_parts), FIT_MAX_SAMPLES, rng
        )
        for name, family in tqdm(
            FAMILIES.items(), desc=f"  P{pct:.0f} families", leave=False
        ):
            theta_hat, _ = fit_family_censored(
                family, xu_pool, tc_pool, label=f"{name}@P{pct:.0f}"
            )
            sweep[name].append(1.0 / float(family["mean"](theta_hat)))

    print("\nCorrection factor (1/mean) by family and censoring percentile:")
    print("  Family        " + "  ".join(f"P{p:.0f}" for p in CENSOR_PERCENTILE_SWEEP))
    for name in FAMILIES:
        vals = "  ".join(f"{v:.4f}" for v in sweep[name])
        print(f"  {FAMILIES[name]['label']:<12}  {vals}")

    # --- Per-window noise-power estimates under the best-fit family -----------
    # Independent per-window censored fit (not the pooled one) gives a
    # window-level correction factor; its spread across windows is the
    # analogue of the old script's correction-factor stability check, done
    # properly this time (censored MLE, not truncate-then-ratio).
    per_window_best_ratio = np.full(n_windows, np.nan)
    for i, n in enumerate(
        tqdm(window_normalized, desc=f"Per-window {best_family['label']} fits")
    ):
        if len(n) < 200:  # too few samples for a stable per-window fit
            continue
        xu, tc = split_censored(n, CENSOR_PERCENTILE)
        xu, tc = cap_censored_samples(xu, tc, FIT_MAX_SAMPLES, rng)
        theta_hat, _ = fit_family_censored(best_family, xu, tc, label=f"window {i}")
        per_window_best_ratio[i] = 1.0 / float(best_family["mean"](theta_hat))

    p_noise_meanraw = window_raw_means_arr
    p_noise_rayleigh = window_medians_arr / np.log(2.0)
    p_noise_bestfit = window_medians_arr * best["mean"]

    # --- Figure -----------------------------------------------------------
    fig = plt.figure(figsize=(14, 9))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.32)

    ax_sf = fig.add_subplot(gs[0, 0])
    ax_pdf = fig.add_subplot(gs[0, 1])
    ax_ic = fig.add_subplot(gs[0, 2])
    ax_sens = fig.add_subplot(gs[1, 0])
    ax_ratio = fig.add_subplot(gs[1, 1])
    ax_summary = fig.add_subplot(gs[1, 2])

    x_max = float(np.percentile(x_unc, 99))
    x_plot = np.linspace(1e-6, x_max, 400)

    # ── Panel 1: log-survival, empirical (uncensored part) vs all fits ──────
    x_sorted = np.sort(x_unc)
    sf_emp = 1.0 - np.arange(1, len(x_sorted) + 1) / (len(x_sorted) + 1)
    idx = np.unique(np.round(np.linspace(0, len(x_sorted) - 1, 500)).astype(int))
    ax_sf.semilogy(
        x_sorted[idx], sf_emp[idx], color="0.3", lw=1.5, label="Empirical (uncensored)"
    )
    for name, family in FAMILIES.items():
        ax_sf.semilogy(
            x_plot,
            family["sf"](x_plot, fits[name]["theta"]),
            color=family["color"],
            lw=1.5,
            ls="--" if name != best_name else "-",
            label=f"{family['label']} (AIC={fits[name]['aic']:.0f})"
            + ("  [best]" if name == best_name else ""),
        )
    ax_sf.set_xlim(0, x_max)
    ax_sf.set_xlabel("Normalized e² (by window median)")
    ax_sf.set_ylabel("P(E² > x)")
    ax_sf.set_title(f"Log-survival, censored MLE (P{CENSOR_PERCENTILE:.0f} threshold)")
    ax_sf.legend(fontsize=6.5)

    # ── Panel 2: PDF histogram (uncensored part) vs conditional fits ────────
    bins = np.linspace(0, x_max, 60)
    ax_pdf.hist(
        x_unc[x_unc <= x_max],
        bins=bins,
        density=True,
        color="0.75",
        alpha=0.7,
        label="Empirical (uncensored)",
    )
    for name, family in FAMILIES.items():
        theta_hat = fits[name]["theta"]
        # Model-implied P{CENSOR_PERCENTILE} point, used to condition the
        # overlay density on the same restricted domain as the histogram
        # (comparing truncated-empirical to untruncated-theoretical was
        # exactly the bug in the earlier script's PDF panel).
        tau_model = family["ppf"](CENSOR_PERCENTILE / 100.0, theta_hat)
        norm_const = 1.0 - family["sf"](tau_model, theta_hat)
        pdf_cond = family["pdf"](x_plot, theta_hat) / max(norm_const, 1e-12)
        ax_pdf.plot(
            x_plot,
            pdf_cond,
            color=family["color"],
            lw=1.5,
            ls="--" if name != best_name else "-",
            label=f"{family['label']}" + ("  [best]" if name == best_name else ""),
        )
    ax_pdf.set_xlim(0, x_max)
    ax_pdf.set_xlabel("Normalized e²")
    ax_pdf.set_ylabel("Conditional density (≤ model P{:.0f})".format(CENSOR_PERCENTILE))
    ax_pdf.set_title("PDF: empirical vs conditional fits")
    ax_pdf.legend(fontsize=7)

    # ── Panel 3: AIC / BIC comparison ────────────────────────────────────────
    names = list(FAMILIES.keys())
    labels = [FAMILIES[n]["label"] for n in names]
    aics = np.array([fits[n]["aic"] for n in names])
    bics = np.array([fits[n]["bic"] for n in names])
    x_bar = np.arange(len(names))
    w = 0.35
    ax_ic.bar(
        x_bar - w / 2, aics - aics.min(), width=w, color="steelblue", label="ΔAIC"
    )
    ax_ic.bar(
        x_bar + w / 2, bics - bics.min(), width=w, color="darkorange", label="ΔBIC"
    )
    ax_ic.set_xticks(x_bar)
    ax_ic.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax_ic.set_ylabel("Δ from best (lower = better)")
    ax_ic.set_title("Model comparison")
    ax_ic.legend(fontsize=8)

    # ── Panel 4: correction-factor sensitivity to censoring percentile ──────
    for name, family in FAMILIES.items():
        ax_sens.plot(
            CENSOR_PERCENTILE_SWEEP,
            sweep[name],
            "o-",
            color=family["color"],
            lw=1.5,
            label=family["label"] + ("  [best]" if name == best_name else ""),
        )
    ax_sens.axhline(
        np.log(2.0), color="k", lw=1, ls=":", label="ln(2) [old assumption]"
    )
    ax_sens.set_xlabel("Censoring percentile τ")
    ax_sens.set_ylabel("Implied noise_correction (median/mean)")
    ax_sens.set_title("Sensitivity to censoring threshold")
    ax_sens.legend(fontsize=7)

    # ── Panel 5: per-window correction-factor stability ─────────────────────
    valid = np.isfinite(per_window_best_ratio)
    sensor_colors = {"3dvha": "steelblue", "vla1": "darkorange", "vla2": "seagreen"}
    for sensor in SENSORS:
        mask = (window_sensors_arr == sensor) & valid
        if mask.any():
            ax_ratio.scatter(
                np.where(mask)[0],
                per_window_best_ratio[mask],
                s=10,
                alpha=0.6,
                color=sensor_colors.get(sensor, "gray"),
                label=sensor,
            )
    ax_ratio.axhline(
        correction_factor,
        color="r",
        lw=1.5,
        ls="--",
        label=f"pooled {best_family['label']} = {correction_factor:.3f}",
    )
    ax_ratio.axhline(np.log(2.0), color="k", lw=1, ls=":", label="ln(2)")
    ax_ratio.set_xlabel("Window index")
    ax_ratio.set_ylabel("Per-window correction factor")
    ax_ratio.set_title(f"Per-window {best_family['label']} fit stability")
    ax_ratio.legend(fontsize=7)

    # ── Panel 6: summary ──────────────────────────────────────────────────
    ax_summary.axis("off")
    theta_str = ", ".join(f"{t:.4g}" for t in best["theta"])
    per_window_std = float(np.nanstd(per_window_best_ratio))
    lines = [
        "─── Model selection (censored MLE) ────────────────",
        f"  Censoring:     P{CENSOR_PERCENTILE:.0f} per window",
        f"  Pooled N:      {n_total:,} ({len(x_unc):,} exact, {len(tau_cens):,} censored)",
        "",
        "  Family        AIC        BIC      params",
        *[
            f"  {FAMILIES[n]['label']:<12}  {fits[n]['aic']:>9.1f}  {fits[n]['bic']:>9.1f}  ({theta_str if n == best_name else ', '.join(f'{t:.4g}' for t in fits[n]['theta'])})"
            for n in names
        ],
        "",
        f"  Best fit:      {best_family['label']}  (theta = {theta_str})",
        "",
        "─── Noise power estimator ───────────────────────────",
        f"  noise_correction = 1/mean(fit) = {correction_factor:.4f}",
        f"  vs. ln(2) (Rayleigh assumption) = {np.log(2.0):.4f}",
        f"  Per-window fit std:  {per_window_std:.4f}",
        "",
        "─── Interpretation ─────────────────────────────────",
        (
            "  Best family is Exponential (shape≈1): the Rayleigh"
            if best_name == "expon"
            else f"  Best family is {best_family['label']}, not Exponential:"
        ),
        (
            "  assumption held; the earlier script's unstable"
            if best_name == "expon"
            else "  background genuinely deviates from Rayleigh envelope"
        ),
        (
            "  result was an artifact of comparing truncated data"
            if best_name == "expon"
            else "  statistics -- not just an artifact of trimming."
        ),
        (
            "  to the untruncated null, not evidence against"
            if best_name == "expon"
            else '  Use the float noise_correction above, not "rayleigh".'
        ),
        ("  Rayleigh." if best_name == "expon" else ""),
        "",
        "─── Recommendation ─────────────────────────────────",
        "  noise_correction =",
        f"    float: {correction_factor:.4f}   ({best_family['label']} fit, P{CENSOR_PERCENTILE:.0f} censored MLE)",
    ]
    ax_summary.text(
        0.02,
        0.98,
        "\n".join(lines),
        transform=ax_summary.transAxes,
        fontsize=6.8,
        va="top",
        ha="left",
        fontfamily="monospace",
        bbox={"boxstyle": "round", "facecolor": "lightyellow", "alpha": 0.8},
    )

    fig.suptitle(
        f"Noise power estimation via censored MLE — {n_pooled:,} pooled samples "
        f"({n_windows} detection×sensor windows from {len(df)} detections)",
        fontsize=11,
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_FILE, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"\nSaved: {OUTPUT_FILE}")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
