"""Signal-to-noise ratio of annotated fin whale calls before and after denoising.

The SNR follows ISO 18406:2017 (Sec. 3.17): the ratio of the mean-square sound
pressure of the signal to that of the noise, both computed in the same frequency
band. No model of the noise distribution is needed.

For each manually annotated call at time t_a, on each hydrophone, in the
fin whale call band (15-30 Hz, zero-phase 4th-order Butterworth):

  signal window  [t_a - 0.5 s, t_a + 0.5 s)   call, plus any noise in the window
  noise window   [t_a - 5.5 s, t_a - 0.5 s)   pile driving and background noise

  SNR = 10 log10( mean(p^2 over signal window) / mean(p^2 over noise window) )

Because the signal window also contains noise, this is the ratio of signal
plus noise to noise (ISO 18406, Sec. 3.17). The ratio is never negative in
linear units, and no call power has to be separated from the strikes. Annotated
calls are at least 8.7 s apart, so the noise window never contains another call.

The same calls are measured on the original and denoised channels of
{sensor}.h5 (channel 0 "Original Signal", channel 1 "Denoised Signal"), so the
SNR gain of each call is a paired difference. Calls outside the active
pile-driving intervals ([process].time_ranges) are not denoised; their SNR on
the original channel is reported as a reference. Calls at the edges of an
interval can have windows with little or no strike energy; their SNR is
unchanged by denoising, and they are kept in the statistics.

Matched-filter SNR and timing bound
-----------------------------------
For a known signal of energy E in noise of one-sided power spectral density
N0, the peak output SNR of a matched filter is 2E/N0 (Kay 1993). Both are
taken from the same windows:

  E   = (mean(p^2, signal) - mean(p^2, noise)) * T     call sound exposure
  N0  = mean(p^2, noise) / B                           noise is white in band
  SNR_MF = 2E/N0 = 2BT * (SNR_lin - 1)

where T = 1 s and B is the noise-equivalent bandwidth of the zero-phase
bandpass filter. SNR_MF is the SNR of a filter matched to each received call
(the ideal filter).

The detector's matched filter correlates the data with a template cut from a
real high-SNR call (type 2 in data/acoustic/templates/whale_templates.h5). Its
realized output SNR is measured on the pulse-compressed channels of
{sensor}_pc.h5 (channel 3 original, channel 5 denoised), whose output y(t) is
real-valued:

  SNR_MF,real = max(y^2 over peak window) / mean(y^2 over noise window) - 1

  peak window    [t_a - 0.5 s, t_a + 1.0 s)   the output peak lags t_a by ~0.3 s
  noise window   [t_a - 6.5 s, t_a - 1.5 s)   clear of the call's ~1.2 s response

For a template identical to the received call, SNR_MF,real equals 2E/N0; the
ratio of the two is the mismatch loss. On the original channel during piling,
the peak can be a strike's response rather than the call's.

The peak estimator has a floor: the maximum of noise over a 1.5 s search window
lies well above its mean. The floor is measured with the same estimator on
call-free windows (snr_mf_null_db: peak window [t_a - 3.0 s, t_a - 1.5 s),
noise window [t_a - 7.0 s, t_a - 4.0 s)). A call whose SNR_MF,real is near
this level cannot be told apart from noise.

The timing bound (Cramer-Rao, Kay 1993) is evaluated for both SNRs:

  sigma_t = 1 / (2 pi beta sqrt(SNR)),   beta^2 = sum f^2 |S(f)|^2 / sum |S(f)|^2

with S(f) the spectrum of each sensor's type-2 template. SNRs and sigma_t are
undefined when the signal holds less power than the noise.

The white-noise assumption is checked with the Welch power spectral density of
the noise window: n0_template_db is the mean density in the 19-24 Hz template
band relative to N0. Values near 0 dB mean the noise is white enough in the
band that B, rather than the noise spectrum, sets SNR_MF.

Outputs:
  reports/evaluation/snr_denoising_calls.csv    per call and stage
  reports/evaluation/snr_denoising_summary.csv  per sensor
  reports/evaluation/snr_denoising_timing.csv   SNR_MF and sigma_t^2 per group
  reports/figures/snr_denoising.png             denoised vs original SNR
  reports/evaluation/strike_levels.csv          strike levels (see strike_levels,
                                                strike_reduction)
  reports/evaluation/strike_reduction_summary.csv  strike reduction per sensor

Usage:
    python scripts/snr_denoising.py
"""

import tomllib
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.signal import butter, sosfiltfilt, sosfreqz, welch
from tqdm import tqdm
from tritonoa.data.reader import read_hdf5_stats

from vineyard.evaluate import label_condition, load_annotations

CONFIG_FILE = Path("config/config.toml")
STYLE_FILE = Path("config/scirep_fig_style.mplstyle")
DATA_PATH = Path("data/acoustic/denoised")
ANNOTATIONS_FILE = Path("data/acoustic/annotations_cleaned.csv")
REPORT_DIR = Path("reports/evaluation")
FIG_DIR = Path("reports/figures")

SENSORS = {"3dvha": "Site A", "vla1": "Site B", "vla2": "Site C"}
CHANNELS = {"original": 0, "denoised": 1}
BAND_HZ = (15.0, 30.0)
FILTER_ORDER = 4
PAD_S = 3.0  # filter edge padding on each side of every read
SIGNAL_WINDOW_S = (-0.5, 0.5)
NOISE_WINDOW_S = (-5.5, -0.5)
TEMPLATE_BAND_HZ = (19.0, 24.0)
TEMPLATE_FILE = Path("data/acoustic/templates/whale_templates.h5")
PC_CHANNELS = {"original": 3, "denoised": 5}
PC_PEAK_WINDOW_S = (-0.5, 1.0)
PC_NOISE_WINDOW_S = (-6.5, -1.5)
# Call-free windows for the null test of the peak estimator: same peak-window
# length, noise window clear of the null peak window and of the previous call.
PC_NULL_PEAK_WINDOW_S = (-3.0, -1.5)
PC_NULL_NOISE_WINDOW_S = (-7.0, -4.0)
PC_READ_S = (PC_NULL_NOISE_WINDOW_S[0], PC_PEAK_WINDOW_S[1])

# Levels of each strike within +/-0.6 s of its detection time: the broadband
# peak sound pressure level above a 10 Hz high-pass, as in the construction
# soundscape analysis (ISO 18406), and the single-strike sound exposure level
# in the call band, BAND_HZ.
STRIKE_INDEX = Path("data/acoustic/strikes/strike_index.csv")
STRIKE_DATA = Path("data/acoustic/strikes/strike_data.h5")
STRIKE_HIGHPASS_HZ = 10.0
STRIKE_WINDOW_S = (-0.6, 0.6)

# Bands of the strike reduction: the denoising band and the call band. The
# stored channels were already band-passed 15-50 Hz by the denoiser, but with
# a causal 4th-order Butterworth whose skirts pass 12-21% of strike energy
# (about 30% after denoising) outside the band, so each band is applied again
# here, zero-phase, with REDUCTION_PAD_S of data on each side.
REDUCTION_BANDS_HZ = {"": (15.0, 50.0), "_call": BAND_HZ}
REDUCTION_PAD_S = 3.0

# Background noise for the strike reduction: consecutive segments of the strike
# window's length between the start of the denoised data and the first piling
# interval, on the original channel of {sensor}.h5, in each band of
# REDUCTION_BANDS_HZ. Soft-start strikes occur in this period. Their times at VLA1 were
# taken from the construction soundscape strike detector
# (results/vineyard/events/AN36/detections_VLA1.csv in that project) and are
# shifted to the other hydrophones by the median strike delay between sites;
# segments within STRIKE_WINDOW_S of a soft-start strike are excluded.
SOFT_START_FILE = Path("data/acoustic/strikes/soft_start_vla1.csv")
SOFT_START_REFERENCE = "vla1"


def load_piling_ranges() -> list[tuple[np.datetime64, np.datetime64]]:
    with CONFIG_FILE.open("rb") as f:
        config = tomllib.load(f)
    return [
        (np.datetime64(a, "us"), np.datetime64(b, "us"))
        for a, b in config["process"]["time_ranges"]
    ]


def mean_square(x: np.ndarray, fs: float, window: tuple[float, float]) -> np.ndarray:
    """Mean-square value of x over a window (s) relative to the start of x."""
    i0, i1 = round(window[0] * fs), round(window[1] * fs)
    return np.mean(x[..., i0:i1] ** 2, axis=-1)


def noise_bandwidth(sos: np.ndarray, fs: float) -> float:
    """Noise-equivalent bandwidth (Hz) of the zero-phase filter, |H(f)|^4."""
    f, h = sosfreqz(sos, worN=2**16, fs=fs)
    return float(np.trapezoid(np.abs(h) ** 4, f))


def template_beta_sq(sensor: str) -> float:
    """Mean-square bandwidth (Hz^2) of the sensor's type-2 whale call template."""
    with h5py.File(TEMPLATE_FILE, "r") as f:
        g = f[f"{sensor}/type2"]
        s = g["data"][()].squeeze()
        fs = float(g.attrs["sampling_rate"])
    spec = np.abs(np.fft.rfft(s)) ** 2
    freq = np.fft.rfftfreq(len(s), 1 / fs)
    return float(np.sum(freq**2 * spec) / np.sum(spec))


def template_band_density(x: np.ndarray, fs: float, window: tuple[float, float]) -> np.ndarray:
    """Mean one-sided Welch PSD (1-s segments) over the template band."""
    i0, i1 = round(window[0] * fs), round(window[1] * fs)
    f, g = welch(x[..., i0:i1], fs=fs, nperseg=round(fs), axis=-1)
    in_band = (f >= TEMPLATE_BAND_HZ[0]) & (f <= TEMPLATE_BAND_HZ[1])
    return g[..., in_band].mean(axis=-1)


def extract() -> pl.DataFrame:
    """Signal- and noise-window mean squares for every call, sensor and stage."""
    ann = label_condition(load_annotations(ANNOTATIONS_FILE), "time", load_piling_ranges())
    read_start_s = NOISE_WINDOW_S[0] - PAD_S
    read_stop_s = SIGNAL_WINDOW_S[1] + PAD_S
    # Windows relative to the first sample kept after trimming the padding.
    sig_win = tuple(t - NOISE_WINDOW_S[0] for t in SIGNAL_WINDOW_S)
    noise_win = tuple(t - NOISE_WINDOW_S[0] for t in NOISE_WINDOW_S)

    def pc_slice(window: tuple[float, float], fs: float) -> slice:
        """Matched-filter output window as a slice of the PC read."""
        return slice(*(round((t - PC_READ_S[0]) * fs) for t in window))

    rows = []
    for sensor in SENSORS:
        sann = ann.filter(pl.col("sensor") == sensor)
        beta_sq = template_beta_sq(sensor)
        with (
            h5py.File(DATA_PATH / f"{sensor}.h5", "r") as f,
            h5py.File(DATA_PATH / f"{sensor}_pc.h5", "r") as f_pc,
        ):
            stats = read_hdf5_stats(f)
            fs = float(stats.sampling_rate)
            dset, dset_pc = f["data"], f_pc["data"]
            sos = butter(FILTER_ORDER, BAND_HZ, btype="bandpass", fs=fs, output="sos")
            pad = round(PAD_S * fs)
            bandwidth = noise_bandwidth(sos, fs)
            for t_a, condition in tqdm(
                sann.select("time", "condition").iter_rows(), total=len(sann), desc=sensor
            ):
                c = round((np.datetime64(t_a) - stats.time_init) / np.timedelta64(1, "us") * 1e-6 * fs)
                start, stop = c + round(read_start_s * fs), c + round(read_stop_s * fs)
                pc_start, pc_stop = (c + round(t * fs) for t in PC_READ_S)
                if min(start, pc_start) < 0 or max(stop, pc_stop) > dset.shape[1]:
                    continue
                x = sosfiltfilt(sos, dset[list(CHANNELS.values()), start:stop], axis=-1)
                x = x[:, pad:-pad]
                ms_signal = mean_square(x, fs, sig_win)
                ms_noise = mean_square(x, fs, noise_win)
                g_template = template_band_density(x, fs, noise_win)
                y_sq = dset_pc[list(PC_CHANNELS.values()), pc_start:pc_stop] ** 2
                pc_peak = y_sq[:, pc_slice(PC_PEAK_WINDOW_S, fs)].max(axis=-1)
                pc_noise = y_sq[:, pc_slice(PC_NOISE_WINDOW_S, fs)].mean(axis=-1)
                pc_null_peak = y_sq[:, pc_slice(PC_NULL_PEAK_WINDOW_S, fs)].max(axis=-1)
                pc_null_noise = y_sq[:, pc_slice(PC_NULL_NOISE_WINDOW_S, fs)].mean(axis=-1)
                for k, stage in enumerate(CHANNELS):
                    rows.append(
                        {
                            "sensor": sensor,
                            "time": t_a,
                            "condition": condition,
                            "stage": stage,
                            "ms_signal": float(ms_signal[k]),
                            "ms_noise": float(ms_noise[k]),
                            "n0": float(ms_noise[k]) / bandwidth,
                            "n0_template": float(g_template[k]),
                            "bandwidth_hz": bandwidth,
                            "pc_peak": float(pc_peak[k]),
                            "pc_noise": float(pc_noise[k]),
                            "pc_null_peak": float(pc_null_peak[k]),
                            "pc_null_noise": float(pc_null_noise[k]),
                            "beta_sq": beta_sq,
                        }
                    )

    t_sig = SIGNAL_WINDOW_S[1] - SIGNAL_WINDOW_S[0]
    df = pl.DataFrame(rows).with_columns(
        (10 * (pl.col("ms_signal") / pl.col("ms_noise")).log10()).alias("snr_db"),
        (10 * pl.col("ms_signal").log10()).alias("L_signal_db"),
        (10 * pl.col("ms_noise").log10()).alias("L_noise_db"),
        (10 * (pl.col("n0_template") / pl.col("n0")).log10()).alias("n0_template_db"),
        ((pl.col("ms_signal") - pl.col("ms_noise")) * t_sig).alias("E_call"),
    )
    snr_mf = pl.when(pl.col("E_call") > 0).then(2 * pl.col("E_call") / pl.col("n0"))
    def peak_snr(peak: str, noise: str) -> pl.Expr:
        return pl.when(pl.col(peak) > pl.col(noise)).then(pl.col(peak) / pl.col(noise) - 1)

    snr_real = peak_snr("pc_peak", "pc_noise")

    def sigma_t_ms(snr: pl.Expr) -> pl.Expr:
        return 1e3 / (2 * np.pi * (pl.col("beta_sq") * snr).sqrt())

    return df.with_columns(
        (10 * snr_mf.log10()).alias("snr_mf_db"),
        sigma_t_ms(snr_mf).alias("sigma_t_ms"),
        (10 * snr_real.log10()).alias("snr_mf_real_db"),
        sigma_t_ms(snr_real).alias("sigma_t_real_ms"),
        (10 * peak_snr("pc_null_peak", "pc_null_noise").log10()).alias("snr_mf_null_db"),
    ).with_columns((pl.col("snr_mf_db") - pl.col("snr_mf_real_db")).alias("mismatch_loss_db"))


def strike_levels() -> pl.DataFrame:
    """Peak level and call-band exposure level of every detected strike.

    Lp_pk        L_p,pk, broadband above 10 Hz          dB re 1 uPa
    LEp_ss_band  L_E,p,ss in the 15-30 Hz call band     dB re 1 uPa^2 s

    The exposure is summed over the 1.2 s window centered on the detection
    time, not over the interval between neighboring strikes. overlaps_call
    marks strikes whose window overlaps the 1 s window of an annotated call on
    the same hydrophone; their call-band exposure includes the call. The broadband
    peak is set mainly by energy above the call band and can miss changes in
    the strike energy that masks the calls; the call-band exposure does not.

    Strikes are the calibrated, unfiltered 2-s windows saved by the strike
    extraction step (data/acoustic/strikes/strike_data.h5).
    """
    index = pl.read_csv(STRIKE_INDEX, try_parse_dates=True)
    rows = []
    with h5py.File(STRIKE_DATA, "r") as f:
        for sensor in SENSORS:
            for strike, t_detect in (
                index.filter(pl.col("sensor") == sensor)
                .select("strike_index", "time")
                .iter_rows()
            ):
                g = f[f"{sensor}/{strike:04d}"]
                stats = read_hdf5_stats(g)
                fs = float(stats.sampling_rate)
                x = g["data"][0]
                hp = butter(FILTER_ORDER, STRIKE_HIGHPASS_HZ, btype="highpass", fs=fs, output="sos")
                bp = butter(FILTER_ORDER, BAND_HZ, btype="bandpass", fs=fs, output="sos")
                p, p_band = sosfiltfilt(hp, x), sosfiltfilt(bp, x)
                t0 = (np.datetime64(t_detect) - stats.time_init) / np.timedelta64(1, "us") * 1e-6
                i0, i1 = (round((t0 + t) * fs) for t in STRIKE_WINDOW_S)
                rows.append(
                    {
                        "sensor": sensor,
                        "strike_index": strike,
                        "time": t_detect,
                        "Lp_pk": float(20 * np.log10(np.abs(p[i0:i1]).max())),
                        "LEp_ss_band": float(10 * np.log10(np.sum(p_band[i0:i1] ** 2) / fs)),
                    }
                )

    # Strike and call windows overlap when their centers are closer than the
    # sum of their half-widths.
    max_gap_us = round(1e6 * (STRIKE_WINDOW_S[1] + SIGNAL_WINDOW_S[1]))
    calls = (
        load_annotations(ANNOTATIONS_FILE)
        .select("sensor", pl.col("time").alias("t_call"))
        .sort("t_call")
    )
    return (
        pl.DataFrame(rows)
        .sort("time")
        .join_asof(
            calls,
            left_on="time",
            right_on="t_call",
            by="sensor",
            strategy="nearest",
            check_sortedness=False,
        )
        .with_columns(
            ((pl.col("time") - pl.col("t_call")).dt.total_microseconds().abs() < max_gap_us)
            .fill_null(False)
            .alias("overlaps_call")
        )
        .drop("t_call")
        .sort("sensor", "strike_index")
    )


def strike_reduction(levels: pl.DataFrame) -> pl.DataFrame:
    """Add each strike's exposure before and after denoising and its background.

    LEp_ss_orig, LEp_ss_den  L_E,p,ss over STRIKE_WINDOW_S, 15-50 Hz, on the
                             original and denoised channels   dB re 1 uPa^2 s
    reduction_db             LEp_ss_orig - LEp_ss_den                    dB
    LEp_bg                   median L_E,p over background segments of the
                             same length (see SOFT_START_FILE)  dB re 1 uPa^2 s
    residual_db              LEp_ss_den - LEp_bg; 0 dB would mean the strike
                             was removed down to the background noise    dB

    The same columns with the suffix _call are computed in the 15-30 Hz call
    band (REDUCTION_BANDS_HZ). Both bands are zero-phase Butterworth filters
    of order FILTER_ORDER.

    Denoising leaves a call in place, so strikes that overlap a call
    (overlaps_call) show a smaller reduction than the strike alone would.
    """
    with CONFIG_FILE.open("rb") as f:
        config = tomllib.load(f)
    bg_start = np.datetime64(config["process"]["start_time"], "us")
    bg_stop = load_piling_ranges()[0][0]

    index = pl.read_csv(STRIKE_INDEX, try_parse_dates=True)
    by_strike = index.pivot(on="sensor", index="strike_index", values="time")
    soft_start = pl.read_csv(SOFT_START_FILE, try_parse_dates=True)["time"].to_numpy()

    frames = []
    for sensor in SENSORS:
        delay = (by_strike[sensor] - by_strike[SOFT_START_REFERENCE]).median()
        soft = soft_start.astype("datetime64[us]") + np.timedelta64(delay)
        s = levels.filter(pl.col("sensor") == sensor)
        with h5py.File(DATA_PATH / f"{sensor}.h5", "r") as f:
            stats = read_hdf5_stats(f)
            fs = float(stats.sampling_rate)
            dset = f["data"]

            def sample(t: np.datetime64, t0=stats.time_init, fs=fs) -> int:
                return round((t - t0) / np.timedelta64(1, "us") * 1e-6 * fs)

            n = round((STRIKE_WINDOW_S[1] - STRIKE_WINDOW_S[0]) * fs)
            i0 = round(STRIKE_WINDOW_S[0] * fs)
            pad = round(REDUCTION_PAD_S * fs)
            soses = {
                suffix: butter(FILTER_ORDER, band, btype="bandpass", fs=fs, output="sos")
                for suffix, band in REDUCTION_BANDS_HZ.items()
            }
            # exposures[suffix]: strikes x (original, denoised)
            exposures = {suffix: [] for suffix in soses}
            for c in (sample(np.datetime64(t)) for t in s["time"]):
                x = dset[list(CHANNELS.values()), c + i0 - pad : c + i0 + n + pad]
                for suffix, sos in soses.items():
                    xf = sosfiltfilt(sos, x, axis=-1)[:, pad : pad + n]
                    exposures[suffix].append(np.sum(xf**2, axis=-1) / fs)

            b0 = sample(bg_start)
            x = dset[CHANNELS["original"], b0 : sample(bg_stop)]
            k = len(x) // n
            seg_start = bg_start + (np.arange(k) * n / fs * 1e6).astype("timedelta64[us]")
            seg_len = np.timedelta64(round(n / fs * 1e6), "us")
            margin = np.timedelta64(round(-STRIKE_WINDOW_S[0] * 1e6), "us")
            # Exclude segments near soft-start strikes and within the filter
            # edge transients at either end of the background period.
            clean = np.array(
                [not np.any((soft >= t - margin) & (soft < t + seg_len + margin)) for t in seg_start]
            )
            clean &= (np.arange(k) * n >= pad) & ((np.arange(k) + 1) * n <= len(x) - pad)
            le_bg = {
                suffix: float(
                    10
                    * np.log10(
                        np.median(
                            np.sum(sosfiltfilt(sos, x)[: k * n].reshape(k, n) ** 2, axis=-1)[clean]
                            / fs
                        )
                    )
                )
                for suffix, sos in soses.items()
            }

        columns = [pl.lit(int(clean.sum())).alias("n_bg_segments")]
        for suffix in soses:
            e = 10 * np.log10(np.array(exposures[suffix]))
            columns += [
                pl.Series(f"LEp_ss_orig{suffix}", e[:, 0]),
                pl.Series(f"LEp_ss_den{suffix}", e[:, 1]),
                pl.lit(le_bg[suffix]).alias(f"LEp_bg{suffix}"),
            ]
        frames.append(s.with_columns(columns))
    return pl.concat(frames).with_columns(
        expr
        for suffix in REDUCTION_BANDS_HZ
        for expr in (
            (pl.col(f"LEp_ss_orig{suffix}") - pl.col(f"LEp_ss_den{suffix}")).alias(
                f"reduction_db{suffix}"
            ),
            (pl.col(f"LEp_ss_den{suffix}") - pl.col(f"LEp_bg{suffix}")).alias(f"residual_db{suffix}"),
        )
    )


def summarize_strikes(strikes: pl.DataFrame) -> pl.DataFrame:
    """Medians and 5th-95th percentiles of strike reduction per sensor and call
    overlap, in each band of REDUCTION_BANDS_HZ."""

    def stats(col: str) -> list[pl.Expr]:
        return [
            pl.col(col).median().alias(f"{col}_median"),
            pl.col(col).quantile(0.05).alias(f"{col}_p05"),
            pl.col(col).quantile(0.95).alias(f"{col}_p95"),
        ]

    return (
        strikes.with_columns(
            (pl.col(f"LEp_ss_orig{s}") - pl.col(f"LEp_bg{s}")).alias(f"excess_orig_db{s}")
            for s in REDUCTION_BANDS_HZ
        )
        .group_by("sensor", "overlaps_call")
        .agg(
            pl.len().alias("n"),
            *(
                expr
                for s in REDUCTION_BANDS_HZ
                for expr in (
                    pl.col(f"LEp_bg{s}").first(),
                    *stats(f"reduction_db{s}"),
                    *stats(f"excess_orig_db{s}"),
                    *stats(f"residual_db{s}"),
                )
            ),
        )
        .sort("sensor", "overlaps_call")
    )


def paired_piling(df: pl.DataFrame) -> pl.DataFrame:
    """One row per piling call, with original and denoised values side by side."""
    return (
        df.filter(pl.col("condition") == "piling")
        .pivot(on="stage", index=["sensor", "time"], values=["snr_db", "L_signal_db", "L_noise_db"])
        .with_columns(
            (pl.col("snr_db_denoised") - pl.col("snr_db_original")).alias("gain_db"),
            (pl.col("L_noise_db_original") - pl.col("L_noise_db_denoised")).alias("noise_drop_db"),
            (pl.col("L_signal_db_original") - pl.col("L_signal_db_denoised")).alias("signal_drop_db"),
        )
    )


def summarize(df: pl.DataFrame) -> pl.DataFrame:
    """Medians and 5th-95th percentiles per sensor."""

    def stats(name: str, x: np.ndarray) -> dict:
        return {
            f"{name}_median": np.median(x),
            f"{name}_p05": np.percentile(x, 5),
            f"{name}_p95": np.percentile(x, 95),
        }

    paired = paired_piling(df)
    quiet = df.filter(pl.col("condition") == "quiet", pl.col("stage") == "original")
    rows = []
    for sensor, site in SENSORS.items():
        p = paired.filter(pl.col("sensor") == sensor)
        q = quiet.filter(pl.col("sensor") == sensor)
        gain = p["gain_db"].to_numpy()
        rows.append(
            {"sensor": sensor, "site": site, "n_piling": len(p), "n_quiet": len(q)}
            | stats("snr_original", p["snr_db_original"].to_numpy())
            | stats("snr_denoised", p["snr_db_denoised"].to_numpy())
            | stats("gain", gain)
            | {"pct_improved": 100 * np.mean(gain > 0)}
            | stats("noise_drop", p["noise_drop_db"].to_numpy())
            | stats("signal_drop", p["signal_drop_db"].to_numpy())
            | stats("snr_quiet", q["snr_db"].to_numpy())
        )
    return pl.DataFrame(rows)


def summarize_timing(df: pl.DataFrame) -> pl.DataFrame:
    """SNR_MF and sigma_t^2 per sensor and group, as in the manuscript's Table 2."""
    groups = {
        "quiet": ("quiet", "original"),
        "piling_original": ("piling", "original"),
        "piling_denoised": ("piling", "denoised"),
    }
    rows = []
    for sensor, site in SENSORS.items():
        for name, (condition, stage) in groups.items():
            g = df.filter(
                pl.col("sensor") == sensor,
                pl.col("condition") == condition,
                pl.col("stage") == stage,
            )
            row = {
                "sensor": sensor,
                "site": site,
                "group": name,
                "n": len(g),
                "beta_sq_hz2": g["beta_sq"][0],
            }
            for label, snr_col, sigma_col in [
                ("ideal", "snr_mf_db", "sigma_t_ms"),
                ("real", "snr_mf_real_db", "sigma_t_real_ms"),
            ]:
                defined = g.filter(pl.col(sigma_col).is_not_null())
                var = (defined[sigma_col].to_numpy() * 1e-3) ** 2 * 1e6  # 1e-6 s^2
                row |= {
                    f"{label}_n_undefined": len(g) - len(defined),
                    f"{label}_snr_db_median": defined[snr_col].median(),
                    f"{label}_sigma_t2_median": np.median(var),
                    f"{label}_sigma_t2_q1": np.percentile(var, 25),
                    f"{label}_sigma_t2_q3": np.percentile(var, 75),
                }
            row |= {
                "mismatch_loss_db_median": g["mismatch_loss_db"].median(),
                "n0_template_db_median": g["n0_template_db"].median(),
                "n0_template_db_p05": g["n0_template_db"].quantile(0.05),
                "n0_template_db_p95": g["n0_template_db"].quantile(0.95),
            }
            rows.append(row)
    return pl.DataFrame(rows)


def plot(df: pl.DataFrame, path: Path) -> None:
    """Denoised against original SNR for each piling call, one panel per site."""
    paired = paired_piling(df)
    lo = np.floor(min(paired["snr_db_original"].min(), paired["snr_db_denoised"].min()) / 5) * 5
    hi = np.ceil(max(paired["snr_db_original"].max(), paired["snr_db_denoised"].max()) / 5) * 5

    with plt.style.context(STYLE_FILE):
        fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.6), sharex=True, sharey=True)
        for ax, (sensor, site) in zip(axs, SENSORS.items()):
            p = paired.filter(pl.col("sensor") == sensor)
            ax.plot([lo, hi], [lo, hi], color="0.6", lw=1, zorder=1)
            ax.scatter(
                p["snr_db_original"],
                p["snr_db_denoised"],
                s=10,
                color="#2a78d6",
                edgecolor="white",
                linewidth=0.4,
                zorder=2,
            )
            ax.text(
                0.04,
                0.96,
                f"{site}\nmedian gain {p['gain_db'].median():.1f} dB\n"
                f"{100 * (p['gain_db'] > 0).mean():.0f}% of {len(p)} calls improved",
                transform=ax.transAxes,
                va="top",
            )
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal")
            ax.grid(color="0.92", lw=0.5)
            ax.set_axisbelow(True)
            ax.set_xlabel("SNR, original (dB)")
        axs[0].set_ylabel("SNR, denoised (dB)")
        fig.tight_layout()
        fig.savefig(path, dpi=300)
        plt.close(fig)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = extract()
    df.write_csv(REPORT_DIR / "snr_denoising_calls.csv")
    summary = summarize(df)
    summary.write_csv(REPORT_DIR / "snr_denoising_summary.csv")
    timing = summarize_timing(df)
    timing.write_csv(REPORT_DIR / "snr_denoising_timing.csv")
    with pl.Config(tbl_cols=-1, tbl_width_chars=200, float_precision=1):
        print(summary)
        print(timing)
    plot(df, FIG_DIR / "snr_denoising.png")
    print(f"Saved: {FIG_DIR / 'snr_denoising.png'}")
    strikes = strike_reduction(strike_levels())
    strikes.write_csv(REPORT_DIR / "strike_levels.csv")
    summarize_strikes(strikes).write_csv(REPORT_DIR / "strike_reduction_summary.csv")


if __name__ == "__main__":
    main()
