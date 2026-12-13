"""Detection of fin whale calls before and after strike denoising.

Question: with a detector that does not know when the calls occur, how many of
the calls during pile driving are found on the original and on the denoised
recording, at the same false-alarm rate? Everything is per site (never pooled
across sites).

Detector (identical on both channels, blind to the annotations). Its only
prior information is the expected inter-call interval (ini_s) and the strike
interval (strike_interval_s).
    1. Envelope of the type 2 matched-filter output, band-passed zero-phase in
       band_hz, stored as its maximum in bin_s bins.
    2. Noise level: running median of the envelope over +/- noise_window_s.
       The window spans many strikes and calls, and calls occupy a small
       fraction of it, so the median follows the strike noise and not the
       calls.
    3. Threshold: noise level x 10^(delta_db / 20), one offset for the whole
       record.
    4. Detections: envelope peaks above the threshold; peaks closer than
       merge_fraction x ini_s are merged, keeping the largest (two calls
       cannot be that close).

Scoring (the only use of the annotations). Detections and annotated calls in
the pile-driving time ranges are matched one to one, nearest first, within
match_tolerance_s after correcting the detection time for the matched-filter
lag (the median lag of the pre-piling quiet calls). Matched detections are
hits; unmatched detections are false alarms. P_D = hits / calls; the false-
alarm rate is per hour of pile driving.

The offset delta_db is swept to trace P_D against the false-alarm rate. The
channels are then compared at equal false-alarm rates (fa_rates_per_hour), with
95% moving-block bootstrap intervals for P_D over calls in time order.

Outputs (paths in [detectability] of config/config.toml):
    envelope cache   {envelope_dir}/{sensor}_envelope.npz
    sweep CSV        P_D and false-alarm rate for every offset
    summary CSV      P_D at each target false-alarm rate
    calls CSV        hit or miss of every call at each target false-alarm rate
"""

import logging
from pathlib import Path

import h5py
import numpy as np
import polars as pl
from pydantic import BaseModel
from scipy.signal import sosfiltfilt
from tritonoa.data.reader import read_hdf5_stats

from vineyard import cfar
from vineyard.evaluate import label_condition, load_annotations
from vineyard.self_nulling import bootstrap_interval

logger = logging.getLogger(__name__)

_US = np.timedelta64(1, "us")


class DetectabilityConfig(BaseModel):
    """Configuration of the detection comparison.

    Attributes:
        data_dir: Directory of the matched-filter files {sensor}_pc.h5
            (synced from [process.denoise].denoised_data).
        sensors: Sensor names (synced from [process.denoise].sensors).
        annotations_file: Manual call annotations, used for scoring only
            (synced from [evaluation]).
        channels: Channels of {sensor}_pc.h5 holding the type 2 matched-filter
            output of the original and denoised signals.
        band_hz: Zero-phase band-pass applied before the envelope (Hz).
        filter_order: Butterworth order (applied forward and backward).
        bin_s: Envelope maxima are stored in bins of this length (s).
        chunk_s: Length of each read when computing the envelope (s).
        pad_s: Data read beyond each chunk to absorb filter edge effects (s).
        span_pad_s: The envelope is computed from this long before the first
            to this long after the last pile-driving range (s).
        offset_search_s: Half-width of the search for the quiet-call
            matched-filter lag (s), used for scoring.
        ini_s: Expected inter-call interval (s), prior information.
        strike_interval_s: Expected strike interval (s), prior information.
        noise_window_s: Half-width of the running median (s).
        noise_step_s: Envelope is reduced to maxima over this step before the
            running median (s).
        merge_fraction: Peaks closer than merge_fraction x ini_s are merged.
        match_tolerance_s: Scoring tolerance around each annotated call (s).
        delta_db: Threshold offsets swept, [start, stop, step] (dB).
        fa_rates_per_hour: False-alarm rates at which the channels are
            compared.
        n_boot: Bootstrap resamples.
        block_length: Calls per block in the moving-block bootstrap.
        seed: Random seed for the bootstrap.
        envelope_dir: Directory of the cached envelopes.
        output_sweep: Sweep output CSV.
        output_summary: Summary output CSV.
        output_calls: Per-call output CSV.
        operating_fa_per_hour: False-alarm rate during pile driving that sets
            the operating point (the pipeline detector uses the same offsets).
        output_table: Per-site detection at the operating point, quiet and
            pile driving (Table 2).
    """

    data_dir: Path | None = None
    sensors: list[str] | None = None
    annotations_file: Path | None = None
    channels: dict[str, int] = {"original": 3, "denoised": 5}
    band_hz: tuple[float, float] = (15.0, 50.0)
    filter_order: int = 4
    bin_s: float = 0.01
    chunk_s: float = 60.0
    pad_s: float = 3.0
    span_pad_s: float = 60.0
    offset_search_s: float = 1.5
    ini_s: float = 9.5
    strike_interval_s: float = 1.37
    noise_window_s: float = 30.0
    noise_step_s: float = 0.1
    merge_fraction: float = 0.5
    match_tolerance_s: float = 0.5
    delta_db: tuple[float, float, float] = (0.0, 25.0, 0.25)
    fa_rates_per_hour: list[float] = [30.0, 60.0, 120.0]
    n_boot: int = 2000
    block_length: int = 5
    seed: int = 0
    envelope_dir: Path = Path("data/acoustic/detectability")
    output_sweep: Path = Path("reports/evaluation/detectability_sweep.csv")
    output_summary: Path = Path("reports/evaluation/detectability_summary.csv")
    output_calls: Path = Path("reports/evaluation/detectability_calls.csv")
    operating_fa_per_hour: float = 60.0
    output_table: Path = Path("reports/evaluation/detection_table.csv")


# ---------------------------------------------------------------------------
# Envelope extraction
# ---------------------------------------------------------------------------


def _index(t: np.datetime64, t0: np.datetime64, fs: float) -> int:
    return round((t - t0) / _US * 1e-6 * fs)


def extract_envelope(
    sensor: str,
    config: DetectabilityConfig,
    span: tuple[np.datetime64, np.datetime64],
    quiet_times: np.ndarray,
) -> Path:
    """Binned matched-filter envelope maxima over the span, and the quiet-call lag.

    Reads each channel in chunks, band-passes zero-phase, takes the Hilbert
    envelope and keeps its maximum in each bin_s bin. The lag (for scoring
    only) is the median envelope-peak time of the given quiet calls relative to
    their annotations, on the original channel.
    """
    path = config.data_dir / f"{sensor}_pc.h5"
    with h5py.File(path, "r") as f:
        stats = read_hdf5_stats(f)
        fs, t0, data = float(stats.sampling_rate), stats.time_init, f["data"]
        sos = cfar.bandpass_sos(config.band_hz, config.filter_order, fs)
        pad = round(config.pad_s * fs)

        half = round(config.offset_search_s * fs)
        lags = []
        for t in quiet_times:
            c = _index(t, t0, fs)
            if c - half - pad < 0 or c + half + pad > data.shape[1]:
                continue
            x = data[config.channels["original"], c - half - pad : c + half + pad]
            env = cfar.envelope(sosfiltfilt(sos, x))[pad:-pad]
            lags.append((np.argmax(env) - half) / fs)
        if not lags:
            raise ValueError(f"No quiet calls to measure the lag at {sensor}")
        offset = float(np.median(lags))

        i0 = max(pad, _index(span[0], t0, fs))
        i1 = min(data.shape[1] - pad, _index(span[1], t0, fs))
        binned = {}
        for name, ch in config.channels.items():
            binned[name] = cfar.binned_envelope(
                data, ch, i0, i1, fs, sos, config.bin_s, config.chunk_s, config.pad_s
            )
            logger.info(f"{sensor}: {name} envelope computed")

    t_start = t0 + np.timedelta64(round(i0 / fs * 1e6), "us")
    config.envelope_dir.mkdir(parents=True, exist_ok=True)
    out = config.envelope_dir / f"{sensor}_envelope.npz"
    np.savez(
        out,
        t_start=str(t_start),
        bin_s=config.bin_s,
        offset_s=offset,
        n_quiet=len(lags),
        **binned,
    )
    logger.info(
        f"{sensor}: lag {offset * 1e3:.0f} ms from {len(lags)} quiet calls; saved {out}"
    )
    return out


# ---------------------------------------------------------------------------
# Detector (blind to the annotations)
# ---------------------------------------------------------------------------


def noise_level(
    env: np.ndarray, bin_s: float, config: DetectabilityConfig
) -> np.ndarray:
    """Running median of the envelope over +/- noise_window_s (see cfar.noise_level)."""
    return cfar.noise_level(env, bin_s, config.noise_window_s, config.noise_step_s)


def detect(
    env: np.ndarray,
    level: np.ndarray,
    delta_db: float,
    bin_s: float,
    config: DetectabilityConfig,
) -> np.ndarray:
    """Bin indices of envelope peaks above level x 10^(delta_db/20), merged."""
    return cfar.detect(
        env, level, delta_db, bin_s, config.merge_fraction * config.ini_s
    )


# ---------------------------------------------------------------------------
# Scoring (uses the annotations)
# ---------------------------------------------------------------------------


def match(det_s: np.ndarray, call_s: np.ndarray, tol_s: float) -> np.ndarray:
    """One-to-one matching, nearest pairs first. Returns, per call, the index of
    its matched detection or -1."""
    j = np.searchsorted(det_s, call_s)
    pairs = []
    for i, (c, k) in enumerate(zip(call_s, j)):
        for m in (k - 1, k):
            if 0 <= m < len(det_s) and abs(det_s[m] - c) <= tol_s:
                pairs.append((abs(det_s[m] - c), i, m))
    pairs.sort()
    out = np.full(len(call_s), -1)
    used = set()
    for _, i, m in pairs:
        if out[i] < 0 and m not in used:
            out[i] = m
            used.add(m)
    return out


def _in_ranges(t_s: np.ndarray, ranges_s: list[tuple[float, float]]) -> np.ndarray:
    keep = np.zeros(len(t_s), bool)
    for a, b in ranges_s:
        keep |= (t_s >= a) & (t_s <= b)
    return keep


def sweep_site(
    sensor: str,
    config: DetectabilityConfig,
    annotations: pl.DataFrame,
    ranges: list[tuple[np.datetime64, np.datetime64]],
) -> tuple[pl.DataFrame, dict]:
    """P_D and false-alarm rate over the offsets, both channels, one site."""
    z = np.load(config.envelope_dir / f"{sensor}_envelope.npz")
    t_start = np.datetime64(str(z["t_start"]), "us")
    bin_s, lag = float(z["bin_s"]), float(z["offset_s"])

    def seconds(t) -> np.ndarray:
        return (np.asarray(t, "datetime64[us]") - t_start) / _US * 1e-6

    ranges_s = [(seconds(a), seconds(b)) for a, b in ranges]
    hours = sum(b - a for a, b in ranges_s) / 3600.0
    calls = annotations.filter(
        (pl.col("sensor") == sensor) & (pl.col("condition") == "piling")
    ).sort("time")
    call_s = seconds(calls["time"].to_numpy())

    deltas = np.arange(*config.delta_db)
    rows, hits = [], {}
    for ch in config.channels:
        env = z[ch]
        level = noise_level(env, bin_s, config)
        for d in deltas:
            peaks = detect(env, level, d, bin_s, config)
            det_s = (peaks + 0.5) * bin_s - lag
            det_s = det_s[_in_ranges(det_s, ranges_s)]
            m = match(det_s, call_s, config.match_tolerance_s)
            n_hit = int((m >= 0).sum())
            rows.append(
                {
                    "sensor": sensor,
                    "channel": ch,
                    "delta_db": float(d),
                    "n_calls": len(call_s),
                    "n_detections": len(det_s),
                    "n_hits": n_hit,
                    "n_false_alarms": len(det_s) - n_hit,
                    "pd": n_hit / len(call_s),
                    "fa_per_hour": (len(det_s) - n_hit) / hours,
                }
            )
            hits[(ch, float(d))] = m >= 0
    logger.info(
        f"{sensor}: {len(call_s)} piling calls, {hours:.2f} h of pile driving, lag {lag * 1e3:.0f} ms"
    )
    return pl.DataFrame(rows), {"hits": hits, "calls": calls}


def operating_points(
    sweep: pl.DataFrame, per_site: dict, config: DetectabilityConfig
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """P_D at each target false-alarm rate: the lowest offset whose rate does
    not exceed the target, per site and channel."""
    rng = np.random.default_rng(config.seed)
    summary, call_rows = [], []
    for sensor in config.sensors:
        info = per_site[sensor]
        calls = info["calls"]
        for target in config.fa_rates_per_hour:
            det = {}
            for ch in config.channels:
                s = sweep.filter(
                    (pl.col("sensor") == sensor)
                    & (pl.col("channel") == ch)
                    & (pl.col("fa_per_hour") <= target)
                ).sort("delta_db")
                if s.is_empty():
                    continue
                r = s.row(0, named=True)
                x = info["hits"][(ch, r["delta_db"])]
                det[ch] = x
                lo, hi = bootstrap_interval(
                    x.astype(float), np.mean, config.n_boot, rng, config.block_length
                )
                summary.append(
                    r
                    | {
                        "target_fa_per_hour": target,
                        "pd_lo": lo,
                        "pd_hi": hi,
                    }
                )
            if len(det) == len(config.channels):
                o, d = det["original"], det["denoised"]
                summary_extra = {
                    "n_both": int(np.sum(o & d)),
                    "n_original_only": int(np.sum(o & ~d)),
                    "n_denoised_only": int(np.sum(~o & d)),
                    "n_neither": int(np.sum(~o & ~d)),
                }
                for row in summary[-2:]:
                    row.update(summary_extra)
                call_rows.append(
                    calls.select("sensor", "time").with_columns(
                        pl.lit(target).alias("target_fa_per_hour"),
                        pl.Series("hit_original", o),
                        pl.Series("hit_denoised", d),
                    )
                )
    return pl.DataFrame(summary), pl.concat(call_rows)


def _full_envelope(sensor: str, config: DetectabilityConfig) -> Path:
    """Binned envelope of both channels over the whole record (cached)."""
    out = config.envelope_dir / f"{sensor}_envelope_full.npz"
    if out.exists():
        return out
    with h5py.File(config.data_dir / f"{sensor}_pc.h5", "r") as f:
        stats = read_hdf5_stats(f)
        fs, data = float(stats.sampling_rate), f["data"]
        sos = cfar.bandpass_sos(config.band_hz, config.filter_order, fs)
        i0 = round(config.pad_s * fs)
        i1 = data.shape[1] - i0
        binned = {
            name: cfar.binned_envelope(
                data, ch, i0, i1, fs, sos, config.bin_s, config.chunk_s, config.pad_s
            )
            for name, ch in config.channels.items()
        }
    t_start = stats.time_init + np.timedelta64(round(i0 / fs * 1e6), "us")
    np.savez(out, t_start=str(t_start), bin_s=config.bin_s, **binned)
    logger.info(f"{sensor}: whole-record envelope saved to {out}")
    return out


def operating_table(
    config: DetectabilityConfig,
    annotations: pl.DataFrame,
    ranges: list[tuple[np.datetime64, np.datetime64]],
    summary: pl.DataFrame,
) -> pl.DataFrame:
    """Detection per site at the operating point, in quiet periods and during
    pile driving, on both channels.

    The offsets are those giving operating_fa_per_hour during pile driving
    (from the summary). Pile-driving values are taken from the summary; quiet
    periods (outside the pile-driving ranges) are scored on the whole-record
    envelope with the same offsets, matching and lag.
    """
    target = config.operating_fa_per_hour
    rows = []
    for sensor in config.sensors:
        lag = float(np.load(config.envelope_dir / f"{sensor}_envelope.npz")["offset_s"])
        z = np.load(_full_envelope(sensor, config))
        t_start = np.datetime64(str(z["t_start"]), "us")
        bin_s = float(z["bin_s"])

        def seconds(t) -> np.ndarray:
            return (np.asarray(t, "datetime64[us]") - t_start) / _US * 1e-6

        record_s = len(z["denoised"]) * bin_s
        ranges_s = [(seconds(a), seconds(b)) for a, b in ranges]
        quiet_h = (record_s - sum(min(b, record_s) - max(a, 0) for a, b in ranges_s)) / 3600
        calls = annotations.filter(
            (pl.col("sensor") == sensor) & (pl.col("condition") == "quiet")
        ).sort("time")
        call_s = seconds(calls["time"].to_numpy())
        call_s = call_s[(call_s >= 0) & (call_s <= record_s)]
        for ch in config.channels:
            r = summary.filter(
                (pl.col("sensor") == sensor)
                & (pl.col("channel") == ch)
                & (pl.col("target_fa_per_hour") == target)
            ).row(0, named=True)
            env = z[ch]
            level = noise_level(env, bin_s, config)
            det_s = (detect(env, level, r["delta_db"], bin_s, config) + 0.5) * bin_s - lag
            det_s = det_s[~_in_ranges(det_s, ranges_s)]
            m = match(det_s, call_s, config.match_tolerance_s)
            n_hit = int((m >= 0).sum())
            rows.append(
                {
                    "sensor": sensor,
                    "channel": ch,
                    "delta_db": r["delta_db"],
                    "quiet_calls": len(call_s),
                    "quiet_detected": n_hit,
                    "quiet_fa_per_hour": (len(det_s) - n_hit) / quiet_h,
                    "quiet_hours": quiet_h,
                    "piling_calls": r["n_calls"],
                    "piling_detected": r["n_hits"],
                    "piling_fa_per_hour": r["fa_per_hour"],
                }
            )
    return pl.DataFrame(rows)


def run_detectability(
    config: DetectabilityConfig,
    time_ranges: list[tuple[np.datetime64, np.datetime64]],
    recompute_envelope: bool = False,
) -> pl.DataFrame:
    """Blind detector on both channels, scored against the annotations, per site."""
    ranges = [(np.datetime64(a, "us"), np.datetime64(b, "us")) for a, b in time_ranges]
    annotations = label_condition(
        load_annotations(config.annotations_file), "time", ranges
    )
    pad = np.timedelta64(round(config.span_pad_s * 1e6), "us")
    span = (min(a for a, _ in ranges) - pad, max(b for _, b in ranges) + pad)

    sweeps, per_site = [], {}
    for sensor in config.sensors:
        if (
            recompute_envelope
            or not (config.envelope_dir / f"{sensor}_envelope.npz").exists()
        ):
            quiet = annotations.filter(
                (pl.col("sensor") == sensor) & (pl.col("time") < span[0])
            )["time"].to_numpy()
            extract_envelope(sensor, config, span, quiet)
        s, info = sweep_site(sensor, config, annotations, ranges)
        sweeps.append(s)
        per_site[sensor] = info
    sweep = pl.concat(sweeps)
    summary, calls = operating_points(sweep, per_site, config)

    table = operating_table(config, annotations, ranges, summary)
    for path, df in [
        (config.output_sweep, sweep),
        (config.output_summary, summary),
        (config.output_calls, calls),
        (config.output_table, table),
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.write_csv(path)
    with pl.Config(tbl_cols=-1, tbl_rows=-1, tbl_width_chars=250, float_precision=3):
        logger.info(f"Detection summary:\n{summary}")
        logger.info(f"Operating point ({config.operating_fa_per_hour:g}/h):\n{table}")
    logger.info(
        f"Saved {config.output_sweep}, {config.output_summary} and {config.output_calls}"
    )
    return summary
