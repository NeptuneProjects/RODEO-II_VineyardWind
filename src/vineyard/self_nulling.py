"""Self-nulling of fin whale calls by strike denoising.

Two parts, both per hydrophone (never pooled across sites):

1. Estimator. The fraction of call amplitude removed by denoising, alpha, is
   estimated from the stored original, denoised and rejected channels at the
   manually annotated calls during pile driving. Matched-filter outputs of the
   rejected (y_r) and denoised (y_d) channels give, in a call window W_c and a
   call-free null window W_n of equal length,

       R = <y_r, y_d>,  D = <y_d, y_d>,
       beta = sum(R_c - R_n) / sum(D_c - D_n),  alpha = beta / (1 + beta).

   The derivation and assumptions are in reports/self_nulling_derivation.md.

2. Injection test. Known calls are added to the original recording in a
   stretch of active pile driving with no real calls. The strike templates are
   rebuilt and subtracted exactly as in the denoiser (vineyard.process), with
   and without the injected calls. The difference between the two rejected
   signals is the leaked call energy, which gives the true alpha. The
   estimator is then applied blind, at the injection times, and compared with
   the truth.

Outputs (paths in [self_nulling] of config/config.toml):
    calls CSV            R, D per real call and window
    summary CSV          alpha per site, with bootstrap intervals
    injection calls CSV  truth and estimator moments per injected call
    injection summary    true vs. estimated alpha per site and level
"""

import logging
import multiprocessing
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import polars as pl
from pydantic import BaseModel
from scipy.signal import butter, fftconvolve, resample_poly, sosfiltfilt
from scipy.signal.windows import tukey
from tqdm import tqdm
from tritonoa.data.reader import read_hdf5_stats
from tritonoa.data.stream import DataStream

from vineyard import readers
from vineyard.evaluate import label_condition, load_annotations
from vineyard.process import (
    ProcessConfig,
    _construct_template_signal,
    compute_rolling_template,
    rolling_window_bounds,
)

logger = logging.getLogger(__name__)


class InjectionConfig(BaseModel):
    """Configuration of the injection test.

    Attributes:
        levels_db: Injected call energy relative to the median energy of the
            real piling-period calls at the same site (dB).
        n_realizations: Independent sets of injection times per level.
        ini_s: Mean interval between injected calls (s).
        ini_jitter_s: Half-width of the uniform jitter on the interval (s).
        snippet_window_s: Source-call window relative to its annotation (s).
        snippet_taper: Tukey taper fraction applied to each source snippet.
        n_source_calls: Number of highest-SNR quiet calls used as sources.
        source_after_piling_s: Source calls start this long after the last
            piling interval ends (s).
        edge_guard_s: Minimum distance of an injected call from the real calls
            bounding the gap and from the edges of piling intervals (s).
        context_strikes: Extra strikes on each side of the rebuilt templates
            used when assembling the rejected signal.
        seed: Random seed; each run is seeded by (seed, site, level,
            realization).
        max_workers: Parallel worker processes (about 2.5 GB each).
        output_calls: Per-injected-call output CSV.
        output_summary: Summary output CSV.
    """

    levels_db: list[float] = [-10.0, -5.0, 0.0, 5.0, 10.0]
    n_realizations: int = 2
    ini_s: float = 9.7
    ini_jitter_s: float = 1.5
    snippet_window_s: tuple[float, float] = (-0.5, 2.0)
    snippet_taper: float = 0.2
    n_source_calls: int = 30
    source_after_piling_s: float = 30.0
    edge_guard_s: float = 10.0
    context_strikes: int = 3
    seed: int = 0
    max_workers: int = 8
    output_calls: Path = Path("reports/evaluation/self_nulling_injection_calls.csv")
    output_summary: Path = Path("reports/evaluation/self_nulling_injection_summary.csv")


class SelfNullingConfig(BaseModel):
    """Configuration of the self-nulling estimator.

    Attributes:
        data_dir: Directory of the denoised files {sensor}.h5.
        sensors: Sensor names (synced from [process.denoise].sensors).
        hydrophone_channels: Hydrophone channel used at each sensor (synced
            from [process.denoise].sensors); recorded in the outputs.
        channels: Channels of {sensor}.h5 holding the original, denoised and
            rejected signals.
        whale_template_file: HDF5 file of whale call templates.
        call_type: Call template used as the matched filter.
        annotations_file: Manual call annotations.
        band_hz: Band-pass for the matched filter (Hz).
        filter_order: Butterworth order (applied forward and backward).
        dec_factor: Decimation factor before filtering.
        call_window_s: Call window relative to the annotation (s).
        null_window_s: Null window relative to the annotation (s).
        pad_s: Data read beyond the windows to absorb filter edge effects (s).
        n_boot: Bootstrap resamples.
        block_length: Calls per block in the moving-block bootstrap.
        seed: Random seed for the bootstrap.
        output_calls: Per-call output CSV.
        output_summary: Summary output CSV.
        injection: Injection test configuration.
    """

    data_dir: Path | None = None
    sensors: list[str] | None = None
    hydrophone_channels: dict[str, int] | None = None
    channels: dict[str, int] = {"original": 0, "denoised": 1, "rejected": 2}
    whale_template_file: Path | None = None
    call_type: str = "type2"
    annotations_file: Path | None = None
    band_hz: tuple[float, float] = (15.0, 30.0)
    filter_order: int = 4
    dec_factor: int = 25
    call_window_s: tuple[float, float] = (-1.0, 1.5)
    null_window_s: tuple[float, float] = (-5.5, -3.0)
    pad_s: float = 3.0
    n_boot: int = 2000
    block_length: int = 5
    seed: int = 0
    output_calls: Path = Path("reports/evaluation/self_nulling_calls.csv")
    output_summary: Path = Path("reports/evaluation/self_nulling_summary.csv")
    injection: InjectionConfig | None = None


# ---------------------------------------------------------------------------
# Matched filter and window moments
# ---------------------------------------------------------------------------


class MatchedFilter:
    """Decimate, band-pass (zero-phase) and correlate with a unit-energy template.

    Output sample k of ``__call__`` is the correlation with the template
    starting at decimated input sample k ("valid" correlation), i.e. at
    original sample k * dec_factor of the input segment.
    """

    def __init__(
        self,
        template: np.ndarray,
        fs: float,
        band_hz: Sequence[float],
        filter_order: int,
        dec_factor: int,
    ) -> None:
        self.dec_factor = dec_factor
        self.fs = fs / dec_factor
        self.sos = butter(filter_order, band_hz, btype="bandpass", fs=self.fs, output="sos")
        h = resample_poly(template, 1, dec_factor)
        self.h = h / np.linalg.norm(h)
        self.length_s = len(self.h) / self.fs

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Matched-filter output of each row of x (channels x samples)."""
        xb = sosfiltfilt(self.sos, resample_poly(x, 1, self.dec_factor, axis=-1), axis=-1)
        return fftconvolve(xb, self.h[::-1][None, :], mode="valid", axes=-1)

    def window(self, k0: float, window_s: Sequence[float]) -> slice:
        """Output samples of a window (s) relative to decimated position k0."""
        return slice(round(k0 + window_s[0] * self.fs), round(k0 + window_s[1] * self.fs))


def read_call_template(path: Path, sensor: str, call_type: str) -> tuple[np.ndarray, float]:
    """Whale call template samples and sampling rate."""
    with h5py.File(path, "r") as f:
        g = f[f"{sensor}/{call_type}"]
        return g["data"][()].squeeze(), float(g.attrs["sampling_rate"])


def segment_bounds(
    config: SelfNullingConfig, mf: MatchedFilter, fs: float
) -> tuple[float, float]:
    """Segment start and stop (s) relative to a call, covering both windows."""
    start = min(config.call_window_s[0], config.null_window_s[0]) - config.pad_s
    stop = max(config.call_window_s[1], config.null_window_s[1]) + mf.length_s + config.pad_s
    return start, stop


def window_moments(
    y_r: np.ndarray, y_d: np.ndarray, sl: slice
) -> tuple[float, float]:
    """Cross moment R = <y_r, y_d> and energy D = <y_d, y_d> over a window."""
    return float(np.dot(y_r[sl], y_d[sl])), float(np.dot(y_d[sl], y_d[sl]))


def alpha_from_moments(r_c, r_n, d_c, d_n) -> float:
    """alpha = beta / (1 + beta), beta = sum(R_c - R_n) / sum(D_c - D_n)."""
    beta = np.sum(np.asarray(r_c) - r_n) / np.sum(np.asarray(d_c) - d_n)
    return float(beta / (1 + beta))


def bootstrap_interval(
    values: np.ndarray,
    statistic,
    n_boot: int,
    rng: np.random.Generator,
    block_length: int = 1,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile interval of statistic(values[rows]) over resampled rows.

    Rows are resampled in moving blocks of consecutive rows; block_length = 1
    is the ordinary bootstrap. Rows must be in time order.
    """
    n = len(values)
    b = max(1, min(block_length, n))
    n_blocks = int(np.ceil(n / b))
    stats = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n - b + 1, n_blocks)
        rows = (starts[:, None] + np.arange(b)[None, :]).ravel()[:n]
        stats[i] = statistic(values[rows])
    q = (1 - level) / 2
    return float(np.quantile(stats, q)), float(np.quantile(stats, 1 - q))


def summarize_alpha(
    df: pl.DataFrame, config: SelfNullingConfig, rng: np.random.Generator
) -> dict:
    """alpha, ordinary and block bootstrap intervals, and level change."""
    m = df.sort("time").select("r_c", "r_n", "d_c", "d_n").to_numpy()

    def stat(v: np.ndarray) -> float:
        return alpha_from_moments(v[:, 0], v[:, 1], v[:, 2], v[:, 3])

    alpha = stat(m)
    lo, hi = bootstrap_interval(m, stat, config.n_boot, rng)
    blo, bhi = bootstrap_interval(m, stat, config.n_boot, rng, config.block_length)
    return {
        "n": len(m),
        "alpha": alpha,
        "alpha_lo": lo,
        "alpha_hi": hi,
        "alpha_block_lo": blo,
        "alpha_block_hi": bhi,
        "delta_l_db": 20 * np.log10(1 - alpha),
        "delta_l_worst_db": 20 * np.log10(1 - max(hi, bhi)),
    }


def _sample(t: np.datetime64, time_init: np.datetime64, fs: float) -> int:
    return round((np.datetime64(t, "us") - time_init) / np.timedelta64(1, "us") * 1e-6 * fs)


# ---------------------------------------------------------------------------
# Real calls
# ---------------------------------------------------------------------------


def measure_calls(
    config: SelfNullingConfig, piling_ranges: list[tuple[np.datetime64, np.datetime64]]
) -> pl.DataFrame:
    """Window moments for every annotated call during pile driving.

    Also returns e_call, the call energy (Pa^2 s scale, in the matched-filter
    band) on the denoised channel: (mean square in [-0.5, 0.5) s minus mean
    square in [-5.5, -0.5) s) x 1 s. Its median sets the 0 dB level of the
    injection test.
    """
    ann = label_condition(load_annotations(config.annotations_file), "time", piling_ranges)
    ch = [config.channels[k] for k in ("original", "denoised", "rejected")]
    rows = []
    for sensor in config.sensors:
        calls = ann.filter(pl.col("sensor") == sensor, pl.col("condition") == "piling")
        template, t_fs = read_call_template(config.whale_template_file, sensor, config.call_type)
        with h5py.File(config.data_dir / f"{sensor}.h5", "r") as f:
            stats = read_hdf5_stats(f)
            fs = float(stats.sampling_rate)
            if t_fs != fs:
                raise ValueError(f"{sensor}: template fs {t_fs} != data fs {fs}")
            mf = MatchedFilter(template, fs, config.band_hz, config.filter_order, config.dec_factor)
            s0, s1 = segment_bounds(config, mf, fs)
            dset = f["data"]
            for t in tqdm(calls["time"], desc=f"self-nulling {sensor}"):
                c = _sample(t, stats.time_init, fs)
                a, b = c + round(s0 * fs), c + round(s1 * fs)
                if a < 0 or b > dset.shape[1]:
                    continue
                x = dset[ch, a:b]
                y = mf(x)
                k0 = (c - a) / config.dec_factor
                r_c, d_c = window_moments(y[2], y[1], mf.window(k0, config.call_window_s))
                r_n, d_n = window_moments(y[2], y[1], mf.window(k0, config.null_window_s))
                rows.append(
                    {
                        "sensor": sensor,
                        "time": t,
                        "r_c": r_c,
                        "r_n": r_n,
                        "d_c": d_c,
                        "d_n": d_n,
                        "e_call": _call_energy(x[1], fs, c - a, mf),
                    }
                )
    return pl.DataFrame(rows)


def _call_energy(x: np.ndarray, fs: float, c: int, mf: MatchedFilter) -> float:
    """Call energy in the matched-filter band at sample c of x (see measure_calls)."""
    xb = sosfiltfilt(mf.sos, resample_poly(x, 1, mf.dec_factor))
    k = c / mf.dec_factor
    sig = xb[round(k - 0.5 * mf.fs) : round(k + 0.5 * mf.fs)]
    noise = xb[round(k - 5.5 * mf.fs) : round(k - 0.5 * mf.fs)]
    noise_ms = np.mean(noise**2) if len(noise) else 0.0
    return float(np.mean(sig**2) - noise_ms)


def run_self_nulling(config: SelfNullingConfig, process_config: ProcessConfig) -> pl.DataFrame:
    """Estimate alpha at each site from the real piling-period calls."""
    calls = measure_calls(config, process_config.time_ranges)
    config.output_calls.parent.mkdir(parents=True, exist_ok=True)
    calls.write_csv(config.output_calls)
    rng = np.random.default_rng(config.seed)
    summary = pl.DataFrame(
        [
            {
                "sensor": s,
                "hydrophone_channel": (config.hydrophone_channels or {}).get(s),
                **summarize_alpha(calls.filter(pl.col("sensor") == s), config, rng),
            }
            for s in config.sensors
        ]
    )
    summary.write_csv(config.output_summary)
    with pl.Config(tbl_cols=-1, tbl_width_chars=200, float_precision=4):
        logger.info(f"Self-nulling summary:\n{summary}")
    logger.info(f"Saved {config.output_calls} and {config.output_summary}")
    return summary


# ---------------------------------------------------------------------------
# Injection test
# ---------------------------------------------------------------------------


class _SiteDenoiser:
    """Rebuilds strike templates and the rejected signal for a range of strikes.

    Holds the original channel of {sensor}.h5, which is the filtered,
    calibrated data the denoiser used (same band, buffers and calibration in
    [process.template] and [process.denoise]).
    """

    def __init__(self, sensor: str, config: SelfNullingConfig, process_config: ProcessConfig):
        tc = process_config.template_config
        self.tc = tc
        self.taper_pc = process_config.denoise_config.template_taper_pc
        with h5py.File(config.data_dir / f"{sensor}.h5", "r") as f:
            self.stats = read_hdf5_stats(f)
            self.x = f["data"][config.channels["original"]]
        self.fs = float(self.stats.sampling_rate)
        self.ds = DataStream(stats=self.stats, data=self.x[None, :])
        self.strike_index = (
            readers.read_strike_index(
                process_config.strike_config.strike_index, tc.buffer_start, tc.buffer_end
            )
            .filter(pl.col("sensor") == sensor)
            .drop(["sensor", "channel"])
        )
        if not np.array_equal(
            self.strike_index["strike_index"].to_numpy(), np.arange(len(self.strike_index))
        ):
            raise ValueError(f"{sensor}: strike_index is not 0..N-1 in row order")
        self.corr, _, _ = readers.read_xcorr_data(process_config.strike_config.strike_corr, sensor)
        with h5py.File(tc.template_data, "r") as f:
            g = f[sensor]
            self.templates = g["data"][:]
            self.start = g["start_sample"][:]
            self.end = g["end_sample"][:]
        self.template_length = int((tc.buffer_start + tc.buffer_end) * self.fs)
        self.peak_times = self.strike_index["peak_time"].to_numpy().astype("datetime64[us]")

    def affected_rows(self, t0: np.datetime64, t1: np.datetime64) -> np.ndarray:
        """Strike rows whose template window contains a strike in [t0, t1]."""
        inside = np.flatnonzero((self.peak_times >= t0) & (self.peak_times <= t1))
        n = len(self.strike_index)
        rows = []
        for i in range(n):
            w0, w1 = rolling_window_bounds(i, n, self.tc.window_size)
            if np.any((inside >= w0) & (inside < w1)):
                rows.append(i)
        return np.array(rows)

    def rejected(self, rows: np.ndarray, context: int) -> tuple[np.ndarray, int, int]:
        """Rejected signal with templates of ``rows`` rebuilt from current self.x.

        Returns the signal over [a, b) and the sample bounds a, b, which span
        the rebuilt rows; ``context`` neighbouring strikes on each side keep
        the overlap trimming identical to the full run.
        """
        templates = self.templates.copy()
        start, end = self.start.copy(), self.end.copy()
        for i in rows:
            rt = compute_rolling_template(
                self.ds,
                self.strike_index,
                self.corr,
                int(i),
                self.tc.buffer_start,
                self.tc.buffer_end,
                self.tc.window_size,
                self.template_length,
            )
            templates[i], start[i], end[i] = rt.padded_template, rt.start_sample, rt.end_sample
        lo = max(0, rows.min() - context)
        hi = min(len(self.strike_index), rows.max() + context + 1)
        # Assemble only the span of these strikes: placements are shifted by
        # `off`, which leaves the overlap trimming unchanged.
        off = int(start[lo:hi].min())
        span = int(end[lo:hi].max()) - off
        r = _construct_template_signal(
            np.empty(span),
            list(range(lo, hi)),
            templates,
            start[lo:hi] - off,
            end[lo:hi] - off,
            taper_pc=self.taper_pc,
        )
        a, b = int(start[rows.min()]), int(end[rows.max()])
        return r[a - off : b - off].copy(), a, b


def _call_free_gap(
    ann: pl.DataFrame, sensor: str, piling_ranges
) -> tuple[np.datetime64, np.datetime64]:
    """Longest interval between consecutive calls at a sensor that overlaps piling."""
    t = np.sort(ann.filter(pl.col("sensor") == sensor)["time"].to_numpy().astype("datetime64[us]"))
    best = None
    for a, b in zip(t[:-1], t[1:]):
        if any(a < e and b > s for s, e in piling_ranges) and (best is None or b - a > best[1] - best[0]):
            best = (a, b)
    return best


def _injection_times(
    gap: tuple[np.datetime64, np.datetime64],
    piling_ranges,
    inj: InjectionConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Random call times in the gap, inside piling intervals shrunk by the guard."""
    guard = np.timedelta64(round(inj.edge_guard_s * 1e6), "us")
    lo, hi = gap[0] + guard, gap[1] - guard
    t = lo + np.timedelta64(round(rng.uniform(0, inj.ini_s) * 1e6), "us")
    times = []
    while t < hi:
        if any(s + guard <= t <= e - guard for s, e in piling_ranges):
            times.append(t)
        step = inj.ini_s + rng.uniform(-inj.ini_jitter_s, inj.ini_jitter_s)
        t = t + np.timedelta64(round(step * 1e6), "us")
    return np.array(times, dtype="datetime64[us]")


def _source_snippets(
    site: _SiteDenoiser,
    ann: pl.DataFrame,
    sensor: str,
    after: np.datetime64,
    config: SelfNullingConfig,
    mf: MatchedFilter,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Highest-SNR quiet calls after piling, tapered, with their call energies.

    The snippet's annotation is at sample round(-snippet_window_s[0] * fs).
    """
    inj = config.injection
    fs = site.fs
    t = ann.filter(pl.col("sensor") == sensor, pl.col("time") > pl.lit(after))["time"]
    w0, w1 = round(inj.snippet_window_s[0] * fs), round(inj.snippet_window_s[1] * fs)
    taper = tukey(w1 - w0, inj.snippet_taper)
    cand = []
    for ti in t:
        c = _sample(ti, site.stats.time_init, fs)
        if c + round(-6.0 * fs) < 0 or c + w1 > len(site.x):
            continue
        seg = site.x[c + round(-6.0 * fs) : c + w1]
        xb = sosfiltfilt(mf.sos, resample_poly(seg, 1, mf.dec_factor))
        k = 6.0 * mf.fs
        sig = np.mean(xb[round(k - 0.5 * mf.fs) : round(k + 0.5 * mf.fs)] ** 2)
        noise = np.mean(xb[round(k - 5.5 * mf.fs) : round(k - 0.5 * mf.fs)] ** 2)
        cand.append((sig / noise, c))
    cand.sort(reverse=True)
    snippets, energies = [], []
    for _, c in cand[: inj.n_source_calls]:
        s = site.x[c + w0 : c + w1] * taper
        snippets.append(s)
        energies.append(_call_energy(np.concatenate([np.zeros(round(6.0 * fs)), s]), fs, round(6.0 * fs) - w0, mf))
    return snippets, np.array(energies)


# Worker-process cache: one site's data at a time.
_SITE_CACHE: dict = {}


def _get_site(sensor: str, config: SelfNullingConfig, process_config: ProcessConfig) -> "_SiteDenoiser":
    if _SITE_CACHE.get("sensor") != sensor:
        _SITE_CACHE.clear()
        _SITE_CACHE["site"] = _SiteDenoiser(sensor, config, process_config)
        _SITE_CACHE["sensor"] = sensor
    return _SITE_CACHE["site"]


def _prepare_site(
    sensor: str,
    config: SelfNullingConfig,
    process_config: ProcessConfig,
    e_ref: float,
    cache_dir: Path,
) -> dict:
    """Baseline for one site (worker task).

    Finds the call-free gap, the source calls and the strikes whose templates
    can see an injected call; rebuilds those templates without injection;
    checks the result against the stored rejected signal; and saves the
    baseline rejected signal and the source snippets to cache_dir.
    """
    inj = config.injection
    site = _get_site(sensor, config, process_config)
    piling = list(process_config.time_ranges)
    ann = load_annotations(config.annotations_file)
    template, _ = read_call_template(config.whale_template_file, sensor, config.call_type)
    mf = MatchedFilter(template, site.fs, config.band_hz, config.filter_order, config.dec_factor)

    gap = _call_free_gap(ann, sensor, piling)
    after = max(e for _, e in piling) + np.timedelta64(round(inj.source_after_piling_s * 1e6), "us")
    snippets, energies = _source_snippets(site, ann, sensor, after, config, mf)

    # Rows whose templates can see an injected call: injected snippets lie
    # in the gap shrunk by the guard, and a strike trace (peak - 0.8 s to
    # peak + 1.0 s, plus alignment shift) overlaps a snippet only if its
    # peak is within 3 s of the snippet's span.
    reach = np.timedelta64(round((inj.edge_guard_s - 3.0) * 1e6), "us")
    rows_aff = site.affected_rows(gap[0] + reach, gap[1] - reach)
    r_base, a, b = site.rejected(rows_aff, inj.context_strikes)

    with h5py.File(config.data_dir / f"{sensor}.h5", "r") as f:
        r_stored = f["data"][config.channels["rejected"], a:b]
    err = float(np.max(np.abs(r_base - r_stored)) / np.max(np.abs(r_stored)))

    np.save(cache_dir / f"{sensor}_r_base.npy", r_base)
    np.save(cache_dir / f"{sensor}_snippets.npy", np.array(snippets))
    return {
        "sensor": sensor,
        "gap": gap,
        "rows_aff": rows_aff,
        "a": a,
        "b": b,
        "energies": energies,
        "e_ref": e_ref,
        "baseline_max_rel_err": err,
        "n_rebuilt": len(rows_aff),
    }


def _run_injection(
    prep: dict,
    level: float,
    level_i: int,
    real_i: int,
    sensor_i: int,
    config: SelfNullingConfig,
    process_config: ProcessConfig,
    cache_dir: Path,
) -> list[dict]:
    """One injection run at one site, level and realization (worker task)."""
    inj = config.injection
    sensor, a, b = prep["sensor"], prep["a"], prep["b"]
    site = _get_site(sensor, config, process_config)
    fs = site.fs
    piling = list(process_config.time_ranges)
    template, _ = read_call_template(config.whale_template_file, sensor, config.call_type)
    mf = MatchedFilter(template, fs, config.band_hz, config.filter_order, config.dec_factor)
    s0, s1 = segment_bounds(config, mf, fs)
    r_base = np.load(cache_dir / f"{sensor}_r_base.npy", mmap_mode="r")
    snippets = np.load(cache_dir / f"{sensor}_snippets.npy", mmap_mode="r")
    w0 = round(inj.snippet_window_s[0] * fs)

    # Seeded by (seed, site, level, realization): independent of scheduling.
    rng = np.random.default_rng([inj.seed, sensor_i, level_i, real_i])
    times = _injection_times(prep["gap"], piling, inj, rng)
    which = rng.integers(0, len(snippets), len(times))
    c_inj = np.zeros(b - a)
    centers = []
    for t, k in zip(times, which):
        c = _sample(t, site.stats.time_init, fs) - a
        sn = snippets[k] * np.sqrt(prep["e_ref"] * 10 ** (level / 10) / prep["energies"][k])
        c_inj[c + w0 : c + w0 + len(sn)] += sn
        centers.append(c)

    x_region = site.x[a:b].copy()
    site.x[a:b] = x_region + c_inj
    try:
        r_inj, _, _ = site.rejected(prep["rows_aff"], inj.context_strikes)
    finally:
        site.x[a:b] = x_region
    d_inj = x_region + c_inj - r_inj
    leak = r_inj - r_base

    rows = []
    for t, k, c in zip(times, which, centers):
        sa, sb = c + round(s0 * fs), c + round(s1 * fs)
        y = mf(np.vstack([r_inj[sa:sb], d_inj[sa:sb], leak[sa:sb], c_inj[sa:sb]]))
        k0 = (c - sa) / config.dec_factor
        wc = mf.window(k0, config.call_window_s)
        wn = mf.window(k0, config.null_window_s)
        r_c, d_c = window_moments(y[0], y[1], wc)
        r_n, d_n = window_moments(y[0], y[1], wn)
        dt = np.min(np.abs((site.peak_times - t) / np.timedelta64(1, "ms"))) / 1e3
        rows.append(
            {
                "sensor": sensor,
                "level_db": level,
                "realization": real_i,
                "time": t.item(),  # datetime.datetime, not np.datetime64
                "source": int(k),
                "dt_strike_s": dt,
                "r_c": r_c,
                "r_n": r_n,
                "d_c": d_c,
                "d_n": d_n,
                "leak_z": float(np.dot(y[2][wc], y[3][wc])),
                "z_z": float(np.dot(y[3][wc], y[3][wc])),
                "leak_leak": float(np.dot(y[2][wc], y[2][wc])),
            }
        )
    return rows


def run_injection_test(config: SelfNullingConfig, process_config: ProcessConfig) -> pl.DataFrame:
    """Inject known calls into a call-free piling stretch and test the estimator.

    Runs in parallel processes: first one baseline per site, then one task per
    site, level and realization. Each worker holds one site's original channel
    (about 1 GB) plus the gap-length arrays of one run.
    """
    inj = config.injection
    if inj is None:
        raise ValueError("[self_nulling.injection] is not configured")
    if config.output_calls.exists():
        real = pl.read_csv(config.output_calls)
    else:
        real = measure_calls(config, list(process_config.time_ranges))
    e_ref = {
        s: float(real.filter(pl.col("sensor") == s)["e_call"].median()) for s in config.sensors
    }
    t_start = time.perf_counter()
    ctx = multiprocessing.get_context("spawn")
    with (
        tempfile.TemporaryDirectory() as tmp,
        ProcessPoolExecutor(max_workers=inj.max_workers, mp_context=ctx) as pool,
    ):
        cache_dir = Path(tmp)
        preps = {}
        futures = [
            pool.submit(_prepare_site, s, config, process_config, e_ref[s], cache_dir)
            for s in config.sensors
        ]
        for fut in as_completed(futures):
            p = fut.result()
            preps[p["sensor"]] = p
            logger.info(
                f"{p['sensor']}: gap {p['gap'][0]} to {p['gap'][1]}, "
                f"{p['n_rebuilt']} templates rebuilt, baseline vs stored rejected "
                f"signal max relative error {p['baseline_max_rel_err']:.2e}"
            )
        bad = {s: p["baseline_max_rel_err"] for s, p in preps.items() if p["baseline_max_rel_err"] > 1e-6}
        if bad:
            raise RuntimeError(f"Rebuilt rejected signal does not match stored: {bad}")
        logger.info(f"Baselines done in {time.perf_counter() - t_start:.0f} s")

        tasks = [
            (preps[s], level, li, ri, si)
            for si, s in enumerate(config.sensors)
            for li, level in enumerate(inj.levels_db)
            for ri in range(inj.n_realizations)
        ]
        futures = {
            pool.submit(_run_injection, *t, config, process_config, cache_dir): t for t in tasks
        }
        rows = []
        for n_done, fut in enumerate(as_completed(futures), 1):
            prep, level, _, ri, _ = futures[fut]
            r = fut.result()
            rows.extend(r)
            logger.info(
                f"[{n_done}/{len(tasks)}] {prep['sensor']}: level {level:+.0f} dB, "
                f"realization {ri}: {len(r)} calls"
            )
            # Checkpoint so a late failure loses nothing already computed.
            inj.output_calls.parent.mkdir(parents=True, exist_ok=True)
            pl.DataFrame(rows).write_csv(inj.output_calls)
    logger.info(f"Injection test done in {time.perf_counter() - t_start:.0f} s")

    calls = pl.DataFrame(rows).sort("sensor", "level_db", "realization", "time")
    calls.write_csv(inj.output_calls)
    summary = summarize_injection(calls, config)
    summary.write_csv(inj.output_summary)
    with pl.Config(tbl_cols=-1, tbl_width_chars=250, float_precision=4):
        logger.info(f"Injection summary:\n{summary}")
    logger.info(f"Saved {inj.output_calls} and {inj.output_summary}")
    return summary


def summarize_injection(calls: pl.DataFrame, config: SelfNullingConfig) -> pl.DataFrame:
    """True vs. estimated alpha per sensor and level (realizations pooled).

    alpha_true = sum <h*l, z> / sum ||z||^2 over the call windows, the same
    energy weighting as the estimator. gamma2 = sum ||h*l||^2 / sum ||z||^2 is
    the total leaked energy fraction, and xi2 its part not proportional to the
    call, which predicts an estimator bias of about -xi2.
    """
    rng = np.random.default_rng(config.seed)
    out = []
    for (sensor, level), g in calls.group_by(["sensor", "level_db"], maintain_order=True):
        alpha_true = g["leak_z"].sum() / g["z_z"].sum()
        xi = (g["leak_leak"] - g["leak_z"] ** 2 / g["z_z"]).sum() / g["z_z"].sum()
        est = summarize_alpha(g, config, rng)
        out.append(
            {
                "sensor": sensor,
                "level_db": level,
                "n": est["n"],
                "alpha_true": alpha_true,
                "alpha_hat": est["alpha"],
                "error": est["alpha"] - alpha_true,
                "alpha_lo": est["alpha_lo"],
                "alpha_hi": est["alpha_hi"],
                "alpha_block_lo": est["alpha_block_lo"],
                "alpha_block_hi": est["alpha_block_hi"],
                "covered": est["alpha_lo"] <= alpha_true <= est["alpha_hi"],
                "gamma2": g["leak_leak"].sum() / g["z_z"].sum(),
                "xi2": xi,
            }
        )
    return pl.DataFrame(out).sort("sensor", "level_db")
