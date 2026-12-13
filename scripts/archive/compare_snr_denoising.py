# TODO: Not convinced of the SNR calculation.
"""Compare per-detection matched-filter SNR between original and denoised
pulse-compressed (PC) data -- the actual quantity the detector uses, not the
raw waveform.

For each detection time (data/acoustic/tdoa/localization_raw.csv), reads
{sensor}_pc.h5, which carries both PC stages at identical sample alignment:
  channel 3 -- "Pulse Compression Original Type 2"
  channel 5 -- "Pulse Compression Denoised Type 2"
(channel 5 is the same channel process.estimate_detection_snr and the
production [tdoa] config use to compute the snr_p_db_<sensor> columns already
in localization_raw.csv; channel 3 is its pre-denoising counterpart -- same PC
algorithm variant, undenoised input.)

SNR definition mirrors process.estimate_detection_snr exactly (same formula,
same default parameters as config.toml's [tdoa] section), computed
independently for each stage:
  env_sq       -- squared Hilbert envelope of the bandpass-filtered PC output
  signal region -- +/- template_duration_s (1.2 s) around the detection peak
  noise region  -- everything else within +/- window_s (5 s) of the peak
  p_noise   = median(env_sq[noise region]) / ln(2)   ("rayleigh" correction)
  p_signal  = max(0, mean(env_sq[signal region]) - p_noise)   (noise-floor
              subtracted, so a non-flat envelope is weighted correctly)
  snr_p     = p_signal / p_noise

This was rewritten after finding the original version used channels 0/1
("Original Signal"/"Denoised Signal") -- the pre-matched-filter pressure
waveform, not the matched-filter output the detector actually thresholds on.
A denoised-channel run of this script should reproduce the existing
snr_p_db_<sensor> columns in localization_raw.csv; that agreement is the
correctness check for this rewrite.

Signal- and noise-region env_sq samples are pooled per stage -- after scaling
each window to unit mean, so windows with different absolute levels are
poolable (same convention as test_noise_distribution.py) -- to check how well
each region still matches the Rayleigh-envelope assumption baked into the
"rayleigh" noise correction above.

Each detection is labeled 'piling' or 'quiet' from the ground-truth active
pile-driving intervals in config/config.toml ([process].time_ranges), via
evaluate.label_condition. All plots are restricted to piling-condition
detections, since that's when the two PC channels can actually differ.

Usage:
    python scripts/compare_snr_denoising.py
"""

import tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib import gridspec
from scipy.signal import hilbert
from scipy.stats import expon, kurtosis
from tqdm import tqdm
from tritonoa.data.reader import read_hdf5

from vineyard import readers
from vineyard.evaluate import label_condition

# --- Configuration ---
# Matches config.toml's [tdoa] section (the parameters that actually produced
# the snr_p_db_<sensor> columns in localization_raw.csv for channel 5).
CONFIG_FILE = Path("config/config.toml")
PC_DATA_PATH = Path("data/acoustic/denoised")
TDOA_FILE = Path("data/acoustic/tdoa/localization_raw.csv")
OUTPUT_CSV = Path("reports/evaluation/snr_raw_vs_denoised.csv")
OUTPUT_FIG = Path("reports/figures/snr_raw_vs_denoised.png")
SENSORS = ["3dvha", "vla1", "vla2"]
TEMPLATE_DURATION_S = 1.2  # signal region: +/- this around the detection peak
WINDOW_S = 5.0  # data loaded (and noise region taken from): +/- this
FILT_TYPE = "bandpass"
FILT_FREQ = [15.0, 50.0]
NOISE_CORRECTION = float(
    np.log(2.0)
)  # "rayleigh": median(env_sq) = mean(env_sq) * ln(2)
N_DETECTIONS = 100  # uniformly sampled across the observation period; None = all
MIN_WINDOW_SAMPLES = 20
# Detections are processed concurrently, one thread per detection; the sensor
# loop within each detection stays serial so concurrent threads never issue
# overlapping reads against the same {sensor}_pc.h5 file (mirrors the division
# of labor in process.estimate_sigma_tdoa / evaluate.estimate_snr_at_annotations).
MAX_WORKERS = 10

STAGES = [
    {"key": "original", "label": "Original", "channel": 3, "color": "0.4"},
    {"key": "denoised", "label": "Denoised", "channel": 5, "color": "steelblue"},
]
SENSOR_COLORS = {"3dvha": "steelblue", "vla1": "darkorange", "vla2": "seagreen"}


def extract_pc_envelope(
    pc_path: Path,
    detection_time: np.datetime64,
    template_duration_s: float = TEMPLATE_DURATION_S,
    window_s: float = WINDOW_S,
    filt_type: str | None = FILT_TYPE,
    filt_freq: float | list[float] | None = FILT_FREQ,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]] | None:
    """Return (signal_env_sq, noise_env_sq) per stage key -- squared Hilbert
    envelope of the pulse-compressed matched-filter output, using the same
    window/region definitions as process.estimate_detection_snr: signal =
    +/- template_duration_s around the detection peak, noise = everything
    else within +/- window_s. Both channels are sliced from a single
    read + filter pass over that window.
    """
    if not pc_path.exists():
        return None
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

    peak_local = peak_sample - start_idx
    sig_half = int(template_duration_s * fs)

    signal_env_sq: dict[str, np.ndarray] = {}
    noise_env_sq: dict[str, np.ndarray] = {}
    for stage in STAGES:
        env_sq = np.abs(hilbert(ds.data[stage["channel"]])) ** 2
        n = len(env_sq)
        sig_start = max(0, peak_local - sig_half)
        sig_stop = min(n, peak_local + sig_half)
        noise_mask = np.ones(n, dtype=bool)
        noise_mask[sig_start:sig_stop] = False
        signal_env_sq[stage["key"]] = env_sq[sig_start:sig_stop]
        noise_env_sq[stage["key"]] = env_sq[noise_mask]
    return signal_env_sq, noise_env_sq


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


def normalize_window(samples: np.ndarray) -> np.ndarray | None:
    """Scale one window's env^2 samples to unit mean, so windows with
    different absolute levels are poolable for shape analysis (same
    convention as test_noise_distribution.py's per-detection normalization).
    """
    scale = np.mean(samples)
    if scale <= 0:
        return None
    return samples / scale


def _process_detection(row: dict) -> list[dict]:
    """Compute matched-filter SNR + raw env^2 samples for one detection, all
    sensors.

    Runs as a single ThreadPoolExecutor task so the per-sensor HDF5 reads
    below happen serially within this thread; only different detections'
    reads (against possibly-the-same file) run concurrently.
    """
    ref_time = np.datetime64(row["timestamp"])
    results: list[dict] = []
    for sensor in SENSORS:
        pc_path = PC_DATA_PATH / f"{sensor}_pc.h5"
        tdoa_s = row[sensor]
        t_sensor = ref_time + np.timedelta64(int(tdoa_s * 1e6), "us")

        result = extract_pc_envelope(pc_path, t_sensor)
        if result is None:
            continue
        signal_env_sq, noise_env_sq = result

        record = {"timestamp": row["timestamp"], "sensor": sensor}
        valid = True
        for stage in STAGES:
            key = stage["key"]
            sig, noise = signal_env_sq[key], noise_env_sq[key]
            if len(sig) < MIN_WINDOW_SAMPLES or len(noise) < MIN_WINDOW_SAMPLES:
                valid = False
                break
            p_noise = float(np.median(noise) / NOISE_CORRECTION)
            if p_noise <= 0:
                valid = False
                break
            p_signal = float(max(0.0, np.mean(sig) - p_noise))
            snr = p_signal / p_noise
            record[f"p_signal_{key}"] = p_signal
            record[f"p_noise_{key}"] = p_noise
            record[f"snr_{key}"] = snr
            record[f"snr_{key}_db"] = (
                10.0 * np.log10(snr) if snr > 0.0 else float("-inf")
            )
        if not valid:
            continue
        record["delta_snr_db"] = record["snr_denoised_db"] - record["snr_original_db"]

        results.append(
            {
                "record": record,
                "signal_env_sq": signal_env_sq,
                "noise_env_sq": noise_env_sq,
            }
        )
    return results


def main() -> None:
    piling_ranges = load_piling_ranges(CONFIG_FILE)

    df = pl.read_csv(TDOA_FILE, try_parse_dates=True)
    if N_DETECTIONS is not None and N_DETECTIONS < len(df):
        indices = np.round(np.linspace(0, len(df) - 1, N_DETECTIONS)).astype(int)
        df = df[indices]

    print(
        f"Sampling {len(df)} detections across {len(SENSORS)} sensors "
        f"({MAX_WORKERS} workers)..."
    )

    rows: list[dict] = []
    # Only piling-condition detections are pooled here -- these feed the
    # signal/noise sample-distribution panels, which (like every other panel)
    # are restricted to what denoising actually did during active piling.
    pooled_signal: dict[str, list[np.ndarray]] = {s["key"]: [] for s in STAGES}
    pooled_noise: dict[str, list[np.ndarray]] = {s["key"]: [] for s in STAGES}

    detection_rows = list(df.iter_rows(named=True))
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(_process_detection, row) for row in detection_rows]
        for future in tqdm(
            as_completed(futures), total=len(futures), desc="Extracting"
        ):
            for item in future.result():
                rows.append(item["record"])
                if not _is_piling(
                    np.datetime64(item["record"]["timestamp"]), piling_ranges
                ):
                    continue
                for stage in STAGES:
                    key = stage["key"]
                    sig_norm = normalize_window(item["signal_env_sq"][key])
                    noise_norm = normalize_window(item["noise_env_sq"][key])
                    if sig_norm is not None:
                        pooled_signal[key].append(sig_norm)
                    if noise_norm is not None:
                        pooled_noise[key].append(noise_norm)

    if not rows:
        print("No valid detections extracted — check PC data path and TDOA offsets.")
        return

    results = label_condition(pl.DataFrame(rows), "timestamp", piling_ranges)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    results.write_csv(OUTPUT_CSV)
    print(f"Saved {len(results)} detection x sensor rows: {OUTPUT_CSV}")

    active_mask = results["condition"] == "piling"
    n_inactive = int((~active_mask).sum())
    active_all = results.filter(active_mask)
    # snr_*_db is -inf when the matched filter found no signal above the
    # noise floor (p_signal == 0); exclude those from dB-based stats/plots,
    # same as figures/snr.py's is_finite() filter.
    active = active_all.filter(
        pl.col("snr_original_db").is_finite() & pl.col("snr_denoised_db").is_finite()
    )
    n_nonfinite = len(active_all) - len(active)
    delta_active = active["delta_snr_db"]
    frac_improved_active = (
        float((delta_active > 0).mean()) if len(delta_active) else float("nan")
    )

    # Cross-check: the config-derived 'piling' label should agree with the
    # empirical fact of whether the two PC channels actually differ. Mismatches
    # would mean the config time_ranges and what the denoiser actually did
    # to this data have drifted apart.
    mismatch = results.filter(
        (pl.col("condition") == "piling") & pl.col("channels_identical")
        | (pl.col("condition") == "quiet") & ~pl.col("channels_identical")
    )
    print(f"\nCondition-vs-channel-content mismatches: {len(mismatch)}/{len(results)}")

    print("\nSNR summary (dB), pooled across sensors:")
    print(f"  {'Stage':<12}{'mean':>10}{'median':>10}{'std':>10}")
    for stage in STAGES:
        col = results.filter(pl.col(f"snr_{stage['key']}_db").is_finite())[
            f"snr_{stage['key']}_db"
        ]
        print(
            f"  {stage['label']:<12}{col.mean():>10.2f}{col.median():>10.2f}{col.std():>10.2f}"
        )
    print(
        f"\n  Quiet periods (no active pile driving): "
        f"{n_inactive}/{len(results)} ({n_inactive / len(results):.1%})"
    )
    print(
        f"  Piling rows with no signal above noise floor (-inf dB, excluded): "
        f"{n_nonfinite}/{len(active_all)}"
    )
    print("  Among piling-condition rows with finite SNR both stages:")
    print(f"    Mean SNR improvement:   {delta_active.mean():.2f} dB")
    print(f"    Median SNR improvement: {delta_active.median():.2f} dB")
    print(f"    Fraction improved:      {frac_improved_active:.1%}")

    # --- Figure -----------------------------------------------------------
    fig = plt.figure(figsize=(14, 9))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.32)

    ax_paired = fig.add_subplot(gs[0, 0])
    ax_delta = fig.add_subplot(gs[0, 1])
    ax_bysensor = fig.add_subplot(gs[0, 2])
    ax_sig_dist = fig.add_subplot(gs[1, 0])
    ax_noise_dist = fig.add_subplot(gs[1, 1])
    ax_summary = fig.add_subplot(gs[1, 2])

    # -- Panel 1: paired SNR, piling-condition detections only --
    orig_db = active["snr_original_db"].to_numpy()
    den_db = active["snr_denoised_db"].to_numpy()
    sensors_arr = active["sensor"].to_numpy()
    lim = [min(orig_db.min(), den_db.min()) - 2, max(orig_db.max(), den_db.max()) + 2]
    for sensor in SENSORS:
        mask = sensors_arr == sensor
        if mask.any():
            ax_paired.scatter(
                orig_db[mask],
                den_db[mask],
                s=10,
                alpha=0.5,
                color=SENSOR_COLORS.get(sensor, "gray"),
                label=sensor,
            )
    ax_paired.plot(lim, lim, "k--", lw=1, label="y = x (no change)")
    ax_paired.set_xlim(lim)
    ax_paired.set_ylim(lim)
    ax_paired.set_xlabel("Matched-filter SNR, original (dB)")
    ax_paired.set_ylabel("Matched-filter SNR, denoised (dB)")
    ax_paired.set_title("Per-detection SNR: before vs after (piling only)")
    ax_paired.legend(fontsize=7)

    # -- Panel 2: distribution of SNR improvement, piling-condition rows only --
    delta_active_arr = delta_active.to_numpy()
    ax_delta.hist(delta_active_arr, bins=40, color="steelblue", alpha=0.75)
    ax_delta.axvline(0, color="k", lw=1, ls=":")
    ax_delta.axvline(
        float(np.mean(delta_active_arr)),
        color="crimson",
        lw=1.5,
        label=f"mean = {np.mean(delta_active_arr):.2f} dB",
    )
    ax_delta.set_xlabel("ΔSNR = SNR_denoised − SNR_original (dB)")
    ax_delta.set_ylabel("Count")
    ax_delta.set_title(f"Denoising gain (piling only, n={len(delta_active_arr)})")
    ax_delta.legend(fontsize=8)

    # -- Panel 3: SNR by sensor and stage, piling-condition detections only --
    box_data, box_labels, box_colors = [], [], []
    for sensor in SENSORS:
        for stage in STAGES:
            vals = active.filter(pl.col("sensor") == sensor)[
                f"snr_{stage['key']}_db"
            ].to_numpy()
            if len(vals) == 0:
                continue
            box_data.append(vals)
            box_labels.append(f"{sensor}\n{stage['label']}")
            box_colors.append(stage["color"])
    bp = ax_bysensor.boxplot(
        box_data, tick_labels=box_labels, patch_artist=True, showfliers=False
    )
    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax_bysensor.set_ylabel("Matched-filter SNR (dB)")
    ax_bysensor.set_title("SNR by sensor and stage (piling only)")
    ax_bysensor.tick_params(axis="x", labelsize=7)

    # -- Panels 4/5: pooled signal / noise env^2 distributions, piling only --
    for ax, pooled, title in [
        (ax_sig_dist, pooled_signal, "Signal-region env² (piling only)"),
        (ax_noise_dist, pooled_noise, "Noise-region env² (piling only)"),
    ]:
        for stage in STAGES:
            x = np.concatenate(pooled[stage["key"]])
            x_max = float(np.percentile(x, 99))
            ax.hist(
                x[x <= x_max],
                bins=80,
                density=True,
                alpha=0.5,
                color=stage["color"],
                label=f"{stage['label']} (n={len(x):,}, median={np.median(x):.3f})",
            )
        xg = np.linspace(1e-6, ax.get_xlim()[1], 300)
        ax.plot(
            xg, expon.pdf(xg, scale=1.0), "k--", lw=1.2, label="Exp(1) [Rayleigh null]"
        )
        ax.set_xlabel("Normalized env² (by window mean)")
        ax.set_ylabel("Density")
        ax.set_title(title)
        ax.legend(fontsize=7)

    # -- Panel 6: summary --
    ax_summary.axis("off")
    lines = ["─── Matched-filter SNR (dB), pooled across sensors ───"]
    for stage in STAGES:
        col = results.filter(pl.col(f"snr_{stage['key']}_db").is_finite())[
            f"snr_{stage['key']}_db"
        ]
        lines.append(
            f"  {stage['label']:<10} mean={col.mean():6.2f}  "
            f"median={col.median():6.2f}  std={col.std():6.2f}"
        )
    lines += [
        "",
        f"  Quiet (no piling): {n_inactive}/{len(results)} ({n_inactive / len(results):.1%})",
        f"  Condition/channel-content mismatches: {len(mismatch)}",
        f"  Piling rows excluded (-inf dB, no signal above floor): {n_nonfinite}",
        "  Among piling rows with finite SNR both stages:",
        f"    Mean improvement:   {delta_active.mean():+.2f} dB",
        f"    Median improvement: {delta_active.median():+.2f} dB",
        f"    Fraction improved:  {frac_improved_active:.1%}",
        "",
        "─── env² shape, Rayleigh check (pooled, mean-normalized) ──",
    ]
    noise_exkurt_max = 0.0
    for label, pooled in [("Signal", pooled_signal), ("Noise", pooled_noise)]:
        for stage in STAGES:
            x = np.concatenate(pooled[stage["key"]])
            exkurt = float(kurtosis(x, fisher=True))
            if label == "Noise":
                noise_exkurt_max = max(noise_exkurt_max, abs(exkurt))
            lines.append(
                f"  {label:<7}{stage['label']:<10} "
                f"median={np.median(x):.3f} (Rayleigh: {NOISE_CORRECTION:.3f})  "
                f"exkurt={exkurt:6.1f}"
            )
    if noise_exkurt_max < 1.0:
        verdict = [
            "  Noise median ≈ ln(2), exkurt≈0: consistent with a",
            "  Rayleigh envelope -- the 'rayleigh' noise_correction",
            "  used above (and in production) is well justified here.",
        ]
    else:
        verdict = [
            f"  Noise excess kurtosis up to {noise_exkurt_max:.0f}: heavy-tailed,",
            "  not pure Rayleigh -- consistent with test_noise_distribution.py's",
            "  finding of residual pile-strike transients in the PC noise floor.",
            "  The production 'rayleigh' correction is still used because it",
            "  matches the robust median-based estimator above, not because",
            "  the full noise distribution is exactly Rayleigh.",
        ]
    lines += ["", *verdict]
    ax_summary.text(
        0.02,
        0.98,
        "\n".join(lines),
        transform=ax_summary.transAxes,
        fontsize=7.3,
        va="top",
        ha="left",
        fontfamily="monospace",
        bbox={"boxstyle": "round", "facecolor": "lightyellow", "alpha": 0.8},
    )

    fig.suptitle(
        "Matched-filter SNR: original vs. denoised PC output, piling periods only "
        f"({len(active)}/{len(results)} detection×sensor pairs; "
        f"{n_inactive} quiet + {n_nonfinite} -inf-dB pairs excluded)",
        fontsize=11,
    )
    OUTPUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_FIG, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"\nSaved: {OUTPUT_FIG}")


if __name__ == "__main__":
    main()
