"""Visualize how the noise distribution changes across the processing pipeline.

Three stages, using the HDF5 channel semantics recorded in the denoised data's
own metadata (channel_names):

  1. Original noise      -- {sensor}.h5, channel 1 ("Denoised Signal"): the
                             broadband noise-only time series, no filtering.
  2. Bandpassed noise     -- the same channel, bandpass-filtered (15-50 Hz).
                             Isolates the "bandpass Gaussian noise -> Rayleigh
                             envelope" assumption from pulse compression: if
                             non-Rayleigh behavior already appears here, it
                             isn't something pulse compression introduced.
  3. Pulse-compressed     -- {sensor}_pc.h5, channel 5 ("Pulse Compression
     noise (env^2)           Denoised Type 2"), bandpass-filtered, squared
                             Hilbert envelope. This is a^2(t), the quantity
                             modeled throughout the noise-power analysis
                             (test_noise_distribution.py, estimate_noise_power.py)
                             and used in the manuscript's SNR calculation.

For each stage, two sets of samples are pooled across detections/sensors,
both from the same +/-WINDOW_S window used by compare_snr_denoising.py:
"noise only" (everything outside +/-TEMPLATE_DURATION_S of the peak) and
"signal + noise" (the full window, unmasked). Both are scaled by the same
per-window scale, derived from the noise-only samples, so they're directly
comparable. The noise-only set is what's compared against the reference
model relevant to each stage (Normal for the two amplitude stages,
Exponential for the squared envelope); the signal+noise set is overlaid to
show how much the excluded signal region actually pulls the full window away
from that reference.

Detections are restricted to active pile-driving periods (config/config.toml's
[process].time_ranges, same load_piling_ranges/_is_piling pattern as
compare_snr_denoising.py). Quiet-period noise is trivially clean -- it's
background only, no residual strike transients -- so pooling it here would
make the Rayleigh/Exponential fit look better than what the SNR calculation
actually has to contend with in practice. This also determines which
detection's window is shown as the representative time-domain example.

Usage:
    python scripts/plot_noise_stage_distributions.py
"""

import tomllib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib import gridspec
from scipy.signal import hilbert
from scipy.stats import expon, kurtosis, norm, skew
from tqdm import tqdm
from tritonoa.data.reader import read_hdf5

from vineyard import readers

# --- Configuration ---
CONFIG_FILE = Path("config/config.toml")
DATA_PATH = Path("data/acoustic/denoised")
TDOA_FILE = Path("data/acoustic/tdoa/localization_raw.csv")
ANNOTATIONS_FILE = Path("data/acoustic/annotations_cleaned.csv")
OUTPUT_FILE = Path("reports/figures/noise_stage_distributions.png")
SENSORS = ["3dvha", "vla1", "vla2"]
# Matches config.toml's [evaluation].time_window_s -- the same tolerance
# evaluate.py uses to associate an automated detection with a manually
# annotated whale call.
ANNOTATION_MATCH_S = 2.0
RAW_CHANNEL = 1  # "Denoised Signal" in {sensor}.h5 / {sensor}_pc.h5
PC_CHANNEL = 5  # "Pulse Compression Denoised Type 2" in {sensor}_pc.h5
TEMPLATE_DURATION_S = 1.2
WINDOW_S = 5.0
FILT_TYPE = "bandpass"
FILT_FREQ = [15.0, 50.0]
N_DETECTIONS = 60  # uniformly sampled across the observation period; None = all
MIN_WINDOW_SAMPLES = 20


def windowed_stage(
    data_path: Path,
    channel: int,
    detection_time: np.datetime64,
    template_duration_s: float,
    window_s: float,
    filt_type: str | None,
    filt_freq: float | list[float] | None,
    envelope: bool,
) -> tuple[np.ndarray, int, int, float] | None:
    """Return (full windowed signal, sig_start, sig_stop, fs) for one stage.

    sig_start:sig_stop marks the excluded signal region; everything else in
    the returned array is noise-only.
    """
    if not data_path.exists():
        return None
    meta = read_hdf5(data_path, start=0, stop=1)
    fs = meta.stats.sampling_rate
    t_file_start = meta.stats.time_init

    dt_s = (detection_time - t_file_start) / np.timedelta64(1, "s")
    peak_sample = round(float(dt_s) * fs)

    half_win = int(window_s * fs)
    start_idx = max(0, peak_sample - half_win)
    stop_idx = peak_sample + half_win

    ds = readers.process_datastream(
        read_hdf5(data_path, start=start_idx, stop=stop_idx),
        filt_type=filt_type,
        filt_freq=filt_freq,
    )
    x = ds.data[channel]
    if envelope:
        x = np.abs(hilbert(x)) ** 2

    peak_local = peak_sample - start_idx
    n = len(x)
    sig_half = int(template_duration_s * fs)
    sig_start = max(0, peak_local - sig_half)
    sig_stop = min(n, peak_local + sig_half)
    return x, sig_start, sig_stop, fs


def noise_only(result: tuple[np.ndarray, int, int, float]) -> np.ndarray:
    x, sig_start, sig_stop, _fs = result
    mask = np.ones(len(x), dtype=bool)
    mask[sig_start:sig_stop] = False
    return x[mask]


def load_piling_ranges(config_file: Path) -> list[tuple[np.datetime64, np.datetime64]]:
    """Read [process].time_ranges from config.toml as (start, end) datetime64 pairs."""
    with config_file.open("rb") as f:
        config = tomllib.load(f)
    return [
        (np.datetime64(start, "us"), np.datetime64(end, "us"))
        for start, end in config["process"]["time_ranges"]
    ]


def _is_piling(
    t: np.datetime64, piling_ranges: list[tuple[np.datetime64, np.datetime64]]
) -> bool:
    return any(start <= t <= end for start, end in piling_ranges)


def load_annotation_times(annotations_file: Path) -> dict[str, np.ndarray]:
    """Per-sensor manually-annotated whale-call times.

    A whale_detections.csv entry (what TDOA_FILE is built from) is the
    denoised-channel matched filter's own output -- it's labeled a whale
    call, but during piling that's not guaranteed: residual pile energy can
    survive denoising and false-trigger the same detector. Cross-checking
    against these manual annotations is how the representative example below
    is confirmed to actually be a whale call, not just called one.
    """
    ann = pl.read_csv(annotations_file, try_parse_dates=True)
    return {
        sensor: ann.filter(pl.col("sensor") == sensor)["time"].to_numpy()
        for sensor in ann["sensor"].unique().to_list()
    }


def _is_annotated(
    sensor: str,
    t: np.datetime64,
    ann_times: dict[str, np.ndarray],
    tol_s: float,
) -> bool:
    times = ann_times.get(sensor)
    if times is None or len(times) == 0:
        return False
    dt_s = np.abs((times - t) / np.timedelta64(1, "s"))
    return bool(np.min(dt_s) <= tol_s)


MAD_TO_STD = 1.4826  # scales MAD to a std-consistent estimator under Normality


def compute_window_scale(noise_samples: np.ndarray, ref: str) -> float | None:
    """Robust per-window scale, derived from the noise-only samples.

    Absolute noise level drifts window to window (ambient conditions change
    over the observation period, and the pulse-compressed channel's raw
    correlation-sum units aren't even a calibrated physical quantity), so
    pooling raw values across windows mixes incompatible scales -- exactly
    the normalization step every other script in this analysis already does.
    Amplitude stages (signed, ~zero-median) are scaled by MAD. The squared
    envelope is scaled by its MEAN -- matching compare_snr_denoising.py's
    normalize_window exactly -- so the pooled result is comparable against a
    fixed Exp(1) null: this is what actually tests whether median(env_sq) =
    mean(env_sq) * ln(2), the assumption behind the "rayleigh" noise
    correction used in production. Normalizing by the median here instead
    would make that relationship true by construction and hide any departure
    from it.

    The same scale is applied to both the noise-only and full (signal+noise)
    windows, so the two pooled distributions stay directly comparable --
    mirroring how the production SNR is itself p_signal / p_noise, both
    referenced to the noise floor.
    """
    if ref == "normal":
        scale = MAD_TO_STD * np.median(np.abs(noise_samples - np.median(noise_samples)))
    else:
        scale = np.mean(noise_samples)
    return float(scale) if scale > 0 else None


STAGES = [
    {
        "key": "original",
        "label": "1. Original noise\n(Denoised Signal, unfiltered)",
        "data_path_fn": lambda sensor: DATA_PATH / f"{sensor}.h5",
        "channel": RAW_CHANNEL,
        "filt_type": None,
        "filt_freq": None,
        "envelope": False,
        "ref": "normal",
    },
    {
        "key": "bandpassed",
        "label": f"2. Bandpassed noise\n({FILT_FREQ[0]:.0f}-{FILT_FREQ[1]:.0f} Hz)",
        "data_path_fn": lambda sensor: DATA_PATH / f"{sensor}.h5",
        "channel": RAW_CHANNEL,
        "filt_type": FILT_TYPE,
        "filt_freq": FILT_FREQ,
        "envelope": False,
        "ref": "normal",
    },
    {
        "key": "pulse_compressed",
        "label": "3. Pulse-compressed noise\n(squared envelope, a²(t))",
        "data_path_fn": lambda sensor: DATA_PATH / f"{sensor}_pc.h5",
        "channel": PC_CHANNEL,
        "filt_type": FILT_TYPE,
        "filt_freq": FILT_FREQ,
        "envelope": True,
        "ref": "exponential",
    },
]


def main() -> None:
    piling_ranges = load_piling_ranges(CONFIG_FILE)
    ann_times = load_annotation_times(ANNOTATIONS_FILE)

    df = pl.read_csv(TDOA_FILE, try_parse_dates=True)
    # Restrict to active pile-driving periods -- see module docstring. Filter
    # before the uniform N_DETECTIONS sample so the sample stays representative
    # of piling conditions rather than being diluted by (usually more numerous)
    # quiet-period rows.
    df = df.filter(
        pl.col("timestamp")
        .map_elements(
            lambda t: _is_piling(np.datetime64(t), piling_ranges),
            return_dtype=pl.Boolean,
        )
    )
    if len(df) == 0:
        print("No piling-condition detections found — check config/config.toml time_ranges.")
        return
    if N_DETECTIONS is not None and N_DETECTIONS < len(df):
        indices = np.round(np.linspace(0, len(df) - 1, N_DETECTIONS)).astype(int)
        df = df[indices]

    print(
        f"Sampling {len(df)} piling-condition detections across {len(SENSORS)} sensors..."
    )

    pooled_noise: dict[str, list[np.ndarray]] = {s["key"]: [] for s in STAGES}
    pooled_full: dict[str, list[np.ndarray]] = {s["key"]: [] for s in STAGES}
    snippet_fallback: dict[str, tuple[np.ndarray, int, int, float]] = {}
    # Every (detection, sensor) pair whose window was extracted successfully
    # at all three stages *and* is within ANNOTATION_MATCH_S of a manual
    # annotation -- candidates for the representative example, so it's a
    # confirmed whale call rather than whichever detection happens to be
    # sampled first.
    annotated_candidates: list[dict[str, tuple[np.ndarray, int, int, float]]] = []

    for row in tqdm(df.iter_rows(named=True), total=len(df), desc="Extracting"):
        ref_time = np.datetime64(row["timestamp"])
        for sensor in SENSORS:
            tdoa_s = row[sensor]
            t_sensor = ref_time + np.timedelta64(int(tdoa_s * 1e6), "us")
            is_annotated = _is_annotated(sensor, t_sensor, ann_times, ANNOTATION_MATCH_S)

            stage_results: dict[str, tuple[np.ndarray, int, int, float]] = {}
            for stage in STAGES:
                data_path = stage["data_path_fn"](sensor)
                result = windowed_stage(
                    data_path,
                    stage["channel"],
                    t_sensor,
                    TEMPLATE_DURATION_S,
                    WINDOW_S,
                    stage["filt_type"],
                    stage["filt_freq"],
                    stage["envelope"],
                )
                if result is None:
                    continue
                x_full, sig_start, sig_stop, _fs = result
                samples = noise_only(result)
                if len(samples) < MIN_WINDOW_SAMPLES:
                    continue
                if stage["envelope"]:
                    samples = samples[samples > 0]
                    x_full = x_full[x_full > 0]
                    if len(samples) < MIN_WINDOW_SAMPLES:
                        continue
                scale = compute_window_scale(samples, stage["ref"])
                if scale is None:
                    continue
                pooled_noise[stage["key"]].append(samples / scale)
                pooled_full[stage["key"]].append(x_full / scale)
                if stage["key"] not in snippet_fallback:
                    snippet_fallback[stage["key"]] = result
                stage_results[stage["key"]] = result

            if is_annotated and len(stage_results) == len(STAGES):
                annotated_candidates.append(stage_results)

    if not all(pooled_noise[s["key"]] and pooled_full[s["key"]] for s in STAGES):
        print("No noise samples extracted for one or more stages — check paths/channels.")
        return

    if annotated_candidates:
        # Skip the first match (same pick a naive "first hit" selection would
        # make) so the example isn't always the same detection run to run.
        rng = np.random.default_rng(7)
        idx = (
            int(rng.integers(1, len(annotated_candidates)))
            if len(annotated_candidates) > 1
            else 0
        )
        snippet = annotated_candidates[idx]
    else:
        print(
            f"Warning: no piling-condition sample matched a manual annotation "
            f"within {ANNOTATION_MATCH_S:.1f}s; falling back to an unverified "
            "example for the representative window(s)."
        )
        snippet = snippet_fallback

    # --- Figure -----------------------------------------------------------
    fig = plt.figure(figsize=(15, 12))
    gs = gridspec.GridSpec(len(STAGES), 3, figure=fig, hspace=0.5, wspace=0.3)

    print("\nStage summary statistics (pooled, per-window-normalized):")
    print(
        f"  {'Stage':<20}{'set':<14}{'N':>12}{'mean':>12}{'std':>12}"
        f"{'skew':>10}{'exkurt':>10}"
    )

    for row_i, stage in enumerate(STAGES):
        x_noise = np.concatenate(pooled_noise[stage["key"]])
        x_full = np.concatenate(pooled_full[stage["key"]])
        for label, arr in [("noise only", x_noise), ("signal + noise", x_full)]:
            mean_, std_ = float(np.mean(arr)), float(np.std(arr))
            skew_, kurt_ = float(skew(arr)), float(kurtosis(arr, fisher=True))
            print(
                f"  {stage['key']:<20}{label:<14}{len(arr):>12,}{mean_:>12.4g}"
                f"{std_:>12.4g}{skew_:>10.2f}{kurt_:>10.2f}"
            )

        ax_wave = fig.add_subplot(gs[row_i, 0])
        ax_hist = fig.add_subplot(gs[row_i, 1])
        ax_qq = fig.add_subplot(gs[row_i, 2])

        # -- Column 1: representative time-domain window, full +/-WINDOW_S
        # extent -- both the "signal + noise" window (the whole trace) and
        # the "noise" window (everything outside the shaded region) are
        # visible together, matching compare_snr_denoising.py's window.
        sig, sig_start, sig_stop, fs = snippet[stage["key"]]
        peak_local = (sig_start + sig_stop) // 2
        t_axis = (np.arange(len(sig)) - peak_local) / fs
        ax_wave.plot(t_axis, sig, color="steelblue", lw=0.5, label="signal + noise")
        shade_lo, shade_hi = (sig_start - peak_local) / fs, (sig_stop - peak_local) / fs
        ax_wave.axvspan(
            shade_lo, shade_hi,
            color="crimson", alpha=0.15, label="excluded (signal window)",
        )
        ax_wave.set_xlabel("Time from detection (s)")
        ax_wave.set_ylabel(stage["label"].split("\n")[0])
        if row_i == 0:
            ax_wave.set_title("Example window (+/-WINDOW_S)")
            ax_wave.legend(fontsize=7, loc="upper right")

        # -- Column 2: histogram, signal+noise vs noise-only, + reference
        # model fit to the noise-only set. Both sets share the same
        # per-window scale (see compute_window_scale), so they're directly
        # comparable; the noise-only set is what's tested against the
        # reference.
        if stage["ref"] == "normal":
            x_clip_lo, x_clip_hi = np.percentile(x_noise, [0.5, 99.5])
            mu, sigma = norm.fit(x_noise)
            x_grid = np.linspace(x_clip_lo, x_clip_hi, 400)
            ax_hist.hist(
                x_full[(x_full >= x_clip_lo) & (x_full <= x_clip_hi)],
                bins=80, density=True, color="steelblue", alpha=0.45,
                label=f"signal + noise (n={len(x_full):,})",
            )
            ax_hist.hist(
                x_noise[(x_noise >= x_clip_lo) & (x_noise <= x_clip_hi)],
                bins=80, density=True, color="0.35", alpha=0.55,
                label=f"noise only (n={len(x_noise):,})",
            )
            ax_hist.plot(
                x_grid, norm.pdf(x_grid, mu, sigma), "r--", lw=1.5,
                label="Normal fit (noise only)",
            )
            ax_hist.set_xlabel("Amplitude / robust scale (MAD)")
        else:
            # Both sets normalized to unit noise-mean (see
            # compute_window_scale), so under the Rayleigh-envelope null the
            # noise-only set should match Exp(scale=1) exactly -- a fixed
            # reference, not a fit to its own mean (same convention as
            # compare_snr_denoising.py's Panels 4/5).
            x_max = np.percentile(x_noise, 99)
            x_grid = np.linspace(1e-6, x_max, 400)
            ax_hist.hist(
                x_full[x_full <= x_max], bins=80, density=True,
                color="steelblue", alpha=0.45, label=f"signal + noise (n={len(x_full):,})",
            )
            ax_hist.hist(
                x_noise[x_noise <= x_max], bins=80, density=True,
                color="0.35", alpha=0.55, label=f"noise only (n={len(x_noise):,})",
            )
            ax_hist.plot(
                x_grid, expon.pdf(x_grid, scale=1.0), "r--", lw=1.5,
                label="Exp(1) [Rayleigh null]",
            )
            ax_hist.set_xlabel("Normalized e² (by noise-window mean)")
            # Log scale: at linear density, both sets are clipped to the same
            # noise-derived x_max and look nearly identical -- the excess
            # signal-region mass is a thin, long tail that's otherwise
            # invisible here (see the Q-Q panel for the same effect at full
            # scale).
            ax_hist.set_yscale("log")
            ax_hist.set_ylim(bottom=1e-4)
        ax_hist.set_ylabel("Density")
        if row_i == 0:
            ax_hist.set_title("Histogram vs. reference model")
        ax_hist.legend(fontsize=6.5)

        # -- Column 3: QQ-plot, signal+noise vs noise-only, against a fixed
        # y=x reference (both sets are already scaled for this comparison,
        # so a fitted regression line would be redundant, same reasoning as
        # the fixed Exp(1) null above).
        dist = norm if stage["ref"] == "normal" else expon
        rng = np.random.default_rng(0)
        theo_lims = []
        for label, arr, color, alpha in [
            ("signal + noise", x_full, "steelblue", 0.25),
            ("noise only", x_noise, "0.35", 0.35),
        ]:
            arr_qq = np.sort(rng.choice(arr, min(5000, len(arr)), replace=False))
            probs = (np.arange(1, len(arr_qq) + 1) - 0.5) / len(arr_qq)
            theo = dist.ppf(probs)
            ax_qq.scatter(theo, arr_qq, s=4, alpha=alpha, color=color, label=label)
            theo_lims.append((float(theo.min()), float(theo.max())))
        lims = [min(lo for lo, _ in theo_lims), max(hi for _, hi in theo_lims)]
        ax_qq.plot(lims, lims, color="crimson", lw=1.2, label="y = x")
        ax_qq.set_xlabel("Theoretical quantiles")
        ax_qq.set_ylabel("Ordered values")
        if row_i == 0:
            ax_qq.set_title(f"Q-Q vs {stage['ref'].capitalize()}")
            ax_qq.legend(fontsize=6.5, loc="upper left")
        else:
            ax_qq.set_title("")

    fig.suptitle(
        "Noise distribution across the processing pipeline, piling periods only "
        f"({len(df)} detections × {len(SENSORS)} sensors)",
        fontsize=13,
    )
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_FILE, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"\nSaved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
