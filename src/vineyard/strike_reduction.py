"""Reduction of each pile-driving strike by denoising (Q2).

For every detected strike, the single-strike sound exposure level L_E,p,ss is
measured over a fixed window around the detection time on the original and
denoised channels of {sensor}.h5, in the 15-50 Hz denoising band and the
15-30 Hz call band. The reduction is original minus denoised; the residual is
denoised minus the background exposure of strike-length segments before pile
driving.

Zero-phase filtering. The stored channels were already band-passed 15-50 Hz
by the denoiser, but with a causal 4th-order Butterworth whose skirts pass
12-21% of strike energy (about 30% after denoising) outside the band, so each
band is applied again here, zero-phase, with pad_s of data on each side.

Background. Consecutive segments of the strike window's length between the
start of the denoised data and the first piling interval, on the original
channel. Soft-start strikes occur in this period. Their times at the
reference hydrophone come from the construction soundscape strike detector
(soft_start_file) and are shifted to the other hydrophones by the median
strike delay between sites; segments within the strike window of a
soft-start strike, or within the filter padding of either end, are excluded.

Strikes whose window overlaps the call window of an annotated call on the
same hydrophone are flagged (overlaps_call): denoising leaves the call in
place, so their exposure after denoising includes the call.

Outputs:
  output_strikes   per strike (reports/evaluation/strike_levels.csv)
  output_summary   medians and 5th-95th percentiles per sensor and overlap
                   (reports/evaluation/strike_reduction_summary.csv)
"""

import logging
from pathlib import Path

import h5py
import numpy as np
import polars as pl
from pydantic import BaseModel
from scipy.signal import butter, sosfiltfilt
from tqdm import tqdm
from tritonoa.data.reader import read_hdf5_stats

from vineyard.evaluate import load_annotations

logger = logging.getLogger(__name__)

_US = np.timedelta64(1, "us")


class StrikeReductionConfig(BaseModel):
    """Configuration of the strike reduction.

    Attributes:
        data_dir: Directory of the denoised files {sensor}.h5 (synced from
            [process.denoise]).
        sensors: Sensor names (synced from [process.denoise].sensors).
        strike_index: Strike detection times (synced from [process.strike]).
        strike_data: Calibrated 2 s strike windows (synced from [process.strike]).
        annotations_file: Manual call annotations (synced from [evaluation]).
        channels: Channels of {sensor}.h5 holding the original and denoised signals.
        bands_hz: Reduction bands, keyed by the column suffix.
        call_band_hz: Band of the call-band exposure of the raw strike windows.
        highpass_hz: High-pass for the broadband peak level.
        filter_order: Butterworth order (applied forward and backward).
        strike_window_s: Exposure window relative to the strike detection (s).
        call_window_s: Call window relative to the annotation, for the overlap flag (s).
        pad_s: Data read beyond the strike window to absorb filter edge effects (s).
        soft_start_file: Soft-start strike times at the reference hydrophone.
        soft_start_reference: Hydrophone of soft_start_file.
        output_strikes: Per-strike output CSV.
        output_summary: Summary output CSV.
    """

    data_dir: Path | None = None
    sensors: list[str] | None = None
    strike_index: Path | None = None
    strike_data: Path | None = None
    annotations_file: Path | None = None
    channels: dict[str, int] = {"original": 0, "denoised": 1}
    bands_hz: dict[str, tuple[float, float]] = {"": (15.0, 50.0), "_call": (15.0, 30.0)}
    call_band_hz: tuple[float, float] = (15.0, 30.0)
    highpass_hz: float = 10.0
    filter_order: int = 4
    strike_window_s: tuple[float, float] = (-0.6, 0.6)
    call_window_s: tuple[float, float] = (-0.5, 0.5)
    pad_s: float = 3.0
    soft_start_file: Path = Path("data/acoustic/strikes/soft_start_vla1.csv")
    soft_start_reference: str = "vla1"
    output_strikes: Path = Path("reports/evaluation/strike_levels.csv")
    output_summary: Path = Path("reports/evaluation/strike_reduction_summary.csv")


def strike_levels(config: StrikeReductionConfig) -> pl.DataFrame:
    """Peak level and call-band exposure level of every detected strike.

    Lp_pk        L_p,pk, broadband above highpass_hz      dB re 1 uPa
    LEp_ss_band  L_E,p,ss in call_band_hz                 dB re 1 uPa^2 s

    Both are taken over strike_window_s of the calibrated, unfiltered strike
    windows in strike_data. overlaps_call marks strikes whose window overlaps
    the call window of an annotated call on the same hydrophone.
    """
    cfg = config
    index = pl.read_csv(cfg.strike_index, try_parse_dates=True)
    rows = []
    with h5py.File(cfg.strike_data, "r") as f:
        for sensor in cfg.sensors:
            strikes = index.filter(pl.col("sensor") == sensor).select("strike_index", "time")
            for strike, t_detect in tqdm(strikes.iter_rows(), total=len(strikes), desc=f"strike levels {sensor}"):
                g = f[f"{sensor}/{strike:04d}"]
                stats = read_hdf5_stats(g)
                fs = float(stats.sampling_rate)
                x = g["data"][0]
                hp = butter(cfg.filter_order, cfg.highpass_hz, btype="highpass", fs=fs, output="sos")
                bp = butter(cfg.filter_order, cfg.call_band_hz, btype="bandpass", fs=fs, output="sos")
                p, p_band = sosfiltfilt(hp, x), sosfiltfilt(bp, x)
                t0 = (np.datetime64(t_detect) - stats.time_init) / _US * 1e-6
                i0, i1 = (round((t0 + t) * fs) for t in cfg.strike_window_s)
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
    max_gap_us = round(1e6 * (cfg.strike_window_s[1] + cfg.call_window_s[1]))
    calls = (
        load_annotations(cfg.annotations_file)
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


def strike_reduction(
    levels: pl.DataFrame,
    config: StrikeReductionConfig,
    bg_start: np.datetime64,
    bg_stop: np.datetime64,
) -> pl.DataFrame:
    """Add each strike's exposure before and after denoising and its background.

    LEp_ss_orig, LEp_ss_den  L_E,p,ss over strike_window_s, 15-50 Hz, on the
                             original and denoised channels   dB re 1 uPa^2 s
    reduction_db             LEp_ss_orig - LEp_ss_den                    dB
    LEp_bg                   median L_E,p over background segments of the
                             same length in [bg_start, bg_stop)  dB re 1 uPa^2 s
    residual_db              LEp_ss_den - LEp_bg; 0 dB would mean the strike
                             was removed down to the background noise    dB

    The same columns with the suffix _call are computed in the call band
    (bands_hz). Both bands are zero-phase Butterworth filters of order
    filter_order.
    """
    cfg = config
    index = pl.read_csv(cfg.strike_index, try_parse_dates=True)
    by_strike = index.pivot(on="sensor", index="strike_index", values="time")
    soft_start = pl.read_csv(cfg.soft_start_file, try_parse_dates=True)["time"].to_numpy()

    frames = []
    for sensor in cfg.sensors:
        delay = (by_strike[sensor] - by_strike[cfg.soft_start_reference]).median()
        soft = soft_start.astype("datetime64[us]") + np.timedelta64(delay)
        s = levels.filter(pl.col("sensor") == sensor)
        with h5py.File(cfg.data_dir / f"{sensor}.h5", "r") as f:
            stats = read_hdf5_stats(f)
            fs = float(stats.sampling_rate)
            dset = f["data"]

            def sample(t: np.datetime64, t0=stats.time_init, fs=fs) -> int:
                return round((t - t0) / _US * 1e-6 * fs)

            n = round((cfg.strike_window_s[1] - cfg.strike_window_s[0]) * fs)
            i0 = round(cfg.strike_window_s[0] * fs)
            pad = round(cfg.pad_s * fs)
            soses = {
                suffix: butter(cfg.filter_order, band, btype="bandpass", fs=fs, output="sos")
                for suffix, band in cfg.bands_hz.items()
            }
            channels = list(cfg.channels.values())
            # exposures[suffix]: strikes x (original, denoised)
            exposures = {suffix: [] for suffix in soses}
            for t in tqdm(s["time"], desc=f"strike reduction {sensor}"):
                c = sample(np.datetime64(t))
                x = dset[channels, c + i0 - pad : c + i0 + n + pad]
                for suffix, sos in soses.items():
                    xf = sosfiltfilt(sos, x, axis=-1)[:, pad : pad + n]
                    exposures[suffix].append(np.sum(xf**2, axis=-1) / fs)

            x = dset[cfg.channels["original"], sample(bg_start) : sample(bg_stop)]
            k = len(x) // n
            seg_start = bg_start + (np.arange(k) * n / fs * 1e6).astype("timedelta64[us]")
            seg_len = np.timedelta64(round(n / fs * 1e6), "us")
            margin = np.timedelta64(round(-cfg.strike_window_s[0] * 1e6), "us")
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
        for suffix in cfg.bands_hz
        for expr in (
            (pl.col(f"LEp_ss_orig{suffix}") - pl.col(f"LEp_ss_den{suffix}")).alias(
                f"reduction_db{suffix}"
            ),
            (pl.col(f"LEp_ss_den{suffix}") - pl.col(f"LEp_bg{suffix}")).alias(f"residual_db{suffix}"),
        )
    )


def summarize_strikes(strikes: pl.DataFrame, bands: list[str]) -> pl.DataFrame:
    """Medians and 5th-95th percentiles of strike reduction per sensor and call
    overlap, in each band (column suffix)."""

    def stats(col: str) -> list[pl.Expr]:
        return [
            pl.col(col).median().alias(f"{col}_median"),
            pl.col(col).quantile(0.05).alias(f"{col}_p05"),
            pl.col(col).quantile(0.95).alias(f"{col}_p95"),
        ]

    return (
        strikes.with_columns(
            (pl.col(f"LEp_ss_orig{s}") - pl.col(f"LEp_bg{s}")).alias(f"excess_orig_db{s}")
            for s in bands
        )
        .group_by("sensor", "overlaps_call")
        .agg(
            pl.len().alias("n"),
            *(
                expr
                for s in bands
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


def run_strike_reduction(
    config: StrikeReductionConfig,
    start_time: np.datetime64,
    time_ranges: list[tuple[np.datetime64, np.datetime64]],
) -> pl.DataFrame:
    """Measure every strike before and after denoising and write both outputs.

    The background period runs from start_time (the start of the denoised
    data) to the start of the first piling interval.
    """
    bg_start = np.datetime64(start_time, "us")
    bg_stop = np.datetime64(time_ranges[0][0], "us")
    strikes = strike_reduction(strike_levels(config), config, bg_start, bg_stop)
    config.output_strikes.parent.mkdir(parents=True, exist_ok=True)
    strikes.write_csv(config.output_strikes)
    summary = summarize_strikes(strikes, list(config.bands_hz))
    summary.write_csv(config.output_summary)

    headline = summary.filter(~pl.col("overlaps_call")).select(
        "sensor",
        "n",
        "reduction_db_median",
        "reduction_db_p05",
        "reduction_db_p95",
        "residual_db_median",
    )
    with pl.Config(tbl_cols=-1, tbl_width_chars=200, float_precision=1):
        logger.info(f"Strike reduction, strikes not overlapping a call:\n{headline}")
    logger.info(f"Saved {config.output_strikes} and {config.output_summary}")
    return summary
