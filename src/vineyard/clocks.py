"""Relative clock timing of the recorders, measured with pile-driving strikes.

A pile is a source at a known position. The difference between the arrival
times of one strike at two sensors depends only on the difference in range
from the pile and on the mean horizontal propagation speed between the
sensors; the unknown time of the hammer blow cancels. Two reference recorders
whose clocks are trusted (the GPS-disciplined SHRUs on VLA1 and VLA2) give
the propagation speed. That speed gives the arrival-time difference expected
between every other sensor and each reference, and the expected minus the
measured difference is that sensor's clock offset.

Arrival-time differences. The strike detector picks (strike_index.csv) give a
first estimate. The band_hz envelopes of the stored strike waveforms
(strike_data.h5) are then cross-correlated within +/- max_lag_s of the pick
difference, which compares the whole strike rather than one peak of its
multipath structure. Strikes whose envelope correlation is below
min_correlation on any pair are not used.

Sign conventions:
    offset_s      recorder time minus true time (negative: recorder early)
    correction_s  -offset_s, added to recorder time to give true time

Where the correction is applied. The clock table (one row per sensor) holds
the correction applied at ingest. vineyard.etl sets the inventory timestamp to
the tritonoa timestamp plus correction_s and records it in the inventory
column clock_correction_s (apply_inventory_correction), and brings the
annotations to the same time base (sync_annotations). Every product made from
the inventory is then in true time. save_strikes records the correction its
strikes were cut with (strike_data.h5, attribute clock_correction_s of each
sensor group), so this check measures the residual offset left after that
correction, and the correction the data call for is the applied correction
minus the residual offset. Once a correction has been applied and the strikes
re-processed, the residual should be within tolerance_s of zero (closure).

Outputs (report_dir):
    strike_tdoa.csv   per-strike arrival-time differences for every pair
    summary.md        geometry, propagation speed, offsets, stability, closure
    clock_check.png   diagnostic figure
"""

import json
import logging
import shutil
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from pydantic import BaseModel
from pyproj import Geod
from scipy.signal import butter, correlate, correlation_lags, hilbert, sosfiltfilt

logger = logging.getLogger(__name__)

TIME_FORMAT = "%Y-%m-%dT%H:%M:%S%.6f"
CORRECTION_COLUMN = "clock_correction_s"
_US = np.timedelta64(1, "us")


class ClockConfig(BaseModel):
    """Configuration for the strike-based clock check.

    Paths left as None are synced from the other config sections in
    vineyard.workflow.
    """

    strike_index: Path | None = None
    strike_data: Path | None = None
    inventory_dir: Path | None = None
    sensor_data: Path | None = None
    turbine_data: Path | None = None
    source_pile: str | None = None
    moorings: dict[str, str] = {"3dvha": "3DVHA", "vla1": "VLA1", "vla2": "VLA2"}
    references: list[str] = ["vla1", "vla2"]
    band_hz: tuple[float, float] = (100.0, 300.0)
    fs_env: float = 4000.0
    env_smooth_s: float = 0.01
    max_lag_s: float = 0.25
    min_correlation: float = 0.5
    max_pick_outlier_fraction: float = 0.01
    tolerance_s: float = 0.001
    clock_table: Path = Path("data/acoustic/clock_corrections.csv")
    report_dir: Path = Path("reports/clock")


# --------------------------------------------------------------------------
# Clock table, inventories and annotations
# --------------------------------------------------------------------------


def _line_terminator(path: Path) -> str:
    """The line ending a text file uses, so it can be written back the same way."""
    with open(path, "rb") as f:
        return "\r\n" if f.readline().endswith(b"\r\n") else "\n"


def _write_csv_like(df: pl.DataFrame, path: Path, terminator: str) -> None:
    df.write_csv(path, line_terminator=terminator)


def _unique_backup_path(backup_dir: Path, source: Path) -> Path:
    """A backup path that never overwrites an earlier backup."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = backup_dir / f"{source.stem}_{stamp}{source.suffix}"
    n = 1
    while path.exists():
        path = backup_dir / f"{source.stem}_{stamp}_{n}{source.suffix}"
        n += 1
    return path


def read_clock_table(path: Path) -> dict[str, float]:
    """Correction (s) to add to each sensor's recorder time; {} if no table."""
    path = Path(path)
    if not path.exists():
        return {}
    df = pl.read_csv(path)
    return dict(zip(df["sensor"].to_list(), df["correction_s"].to_list()))


def inventory_clock_correction(inventory_csv: Path) -> float:
    """The clock correction an inventory's timestamps include (0 if none)."""
    df = pl.read_csv(inventory_csv, infer_schema=False)
    if CORRECTION_COLUMN not in df.columns:
        return 0.0
    values = df[CORRECTION_COLUMN].cast(pl.Float64).unique().to_list()
    if len(values) != 1:
        raise ValueError(f"{inventory_csv}: more than one clock correction: {values}")
    return float(values[0])


def apply_inventory_correction(inventory_csv: Path, correction_s: float) -> float:
    """Set an inventory's timestamps to its tritonoa timestamps + correction_s.

    Idempotent: a correction already in the file (column clock_correction_s)
    is removed before the new one is added, so the file can be corrected
    again without rebuilding it from the raw data. All other columns are
    written back unchanged.

    Returns:
        The change in the timestamps (s), new minus old correction.
    """
    inventory_csv = Path(inventory_csv)
    terminator = _line_terminator(inventory_csv)
    df = pl.read_csv(inventory_csv, infer_schema=False)
    old = 0.0
    if CORRECTION_COLUMN in df.columns:
        old = inventory_clock_correction(inventory_csv)
        df = df.drop(CORRECTION_COLUMN)
    shift_us = int(round((correction_s - old) * 1e6))
    df = df.with_columns(
        (
            pl.col("timestamp").str.to_datetime(time_unit="us")
            + pl.duration(microseconds=shift_us, time_unit="us")
        )
        .dt.to_string(TIME_FORMAT)
        .alias("timestamp"),
        pl.lit(f"{correction_s:.6f}").alias(CORRECTION_COLUMN),
    )
    _write_csv_like(df, inventory_csv, terminator)
    return shift_us / 1e6


def sync_annotations(
    annotations_file: Path,
    clock_table: dict[str, float],
    log_file: Path,
    backup_dir: Path,
) -> dict[str, float]:
    """Bring the annotation times of each sensor to the clock table's time base.

    The annotations are picked in the time base of the inventory the
    annotator read. log_file records the correction their times currently
    include for each sensor (0 when the sensor is absent: picked in recorder
    time). For each sensor, the difference between the clock table and the
    log is added to the `time` column (only `time`: `segment_start` is the
    annotator's view page, not a measurement). The file is backed up first,
    and the shift is written to the log, so a second call changes nothing.
    The file keeps its columns and row order.

    Returns:
        Shift applied to each sensor's rows (s); empty if nothing changed.
    """
    annotations_file, log_file = Path(annotations_file), Path(log_file)
    log = (
        json.loads(log_file.read_text())
        if log_file.exists()
        else {"annotations_file": str(annotations_file), "sensors": {}, "history": []}
    )
    terminator = _line_terminator(annotations_file)
    df = pl.read_csv(annotations_file, infer_schema=False)
    shifts = {}
    for sensor in sorted(set(df["sensor"].to_list())):
        target = clock_table.get(sensor, 0.0)
        current = log["sensors"].get(sensor, {}).get("correction_s", 0.0)
        shift_us = int(round((target - current) * 1e6))
        if shift_us != 0:
            shifts[sensor] = shift_us / 1e6
    if not shifts:
        return {}

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    backup_dir = Path(backup_dir)
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup = _unique_backup_path(backup_dir, annotations_file)
    shutil.copy2(annotations_file, backup)

    time = pl.col("time").str.to_datetime(time_unit="us")
    for sensor, shift_s in shifts.items():
        shift = pl.duration(microseconds=int(round(shift_s * 1e6)), time_unit="us")
        df = df.with_columns(
            pl.when(pl.col("sensor") == sensor)
            .then((time + shift).dt.to_string(TIME_FORMAT))
            .otherwise(pl.col("time"))
            .alias("time")
        )
        n_rows = int((df["sensor"] == sensor).sum())
        log["sensors"][sensor] = {"correction_s": clock_table.get(sensor, 0.0)}
        log["history"].append(
            {
                "date_utc": stamp,
                "sensor": sensor,
                "shift_s": shift_s,
                "rows": n_rows,
                "backup": str(backup),
            }
        )
        logger.info(f"Annotations: {n_rows} {sensor} times shifted by {shift_s:+.6f} s")
    _write_csv_like(df, annotations_file, terminator)
    log_file.write_text(json.dumps(log, indent=2) + "\n")
    logger.info(f"Annotation backup: {backup}; log: {log_file}")
    return shifts


# --------------------------------------------------------------------------
# Strike arrival-time differences
# --------------------------------------------------------------------------


def load_geometry(config: ClockConfig) -> pl.DataFrame:
    """Geodesic range and azimuth from the pile, and position of each sensor."""
    sensors = pl.read_csv(config.sensor_data).unique("mooring_name", keep="first")
    turbines = pl.read_csv(config.turbine_data).filter(
        pl.col("Turbine") == config.source_pile
    )
    if turbines.height != 1:
        raise ValueError(f"Pile {config.source_pile} not found in {config.turbine_data}")
    lat0, lon0 = turbines["lat"][0], turbines["lon"][0]
    geod = Geod(ellps="WGS84")
    rows = []
    for sensor, mooring in config.moorings.items():
        s = sensors.filter(pl.col("mooring_name") == mooring)
        az, _, r = geod.inv(lon0, lat0, s["longitude"][0], s["latitude"][0])
        rows.append(
            dict(
                sensor=sensor,
                mooring=mooring,
                latitude=s["latitude"][0],
                longitude=s["longitude"][0],
                range_m=r,
                azimuth_deg=az % 360.0,
            )
        )
    return pl.DataFrame(rows)


def _separation_m(geo: pl.DataFrame, a: str, b: str) -> float:
    pa = geo.filter(pl.col("sensor") == a)
    pb = geo.filter(pl.col("sensor") == b)
    return Geod(ellps="WGS84").inv(
        pa["longitude"][0], pa["latitude"][0], pb["longitude"][0], pb["latitude"][0]
    )[2]


def strike_envelope(x: np.ndarray, fs: float, config: ClockConfig) -> np.ndarray:
    """Smoothed band_hz envelope of one strike, resampled to fs_env."""
    sos = butter(4, config.band_hz, btype="bandpass", fs=fs, output="sos")
    env = np.abs(hilbert(sosfiltfilt(sos, x - x.mean())))
    n = max(1, int(round(config.env_smooth_s * fs)))
    env = np.convolve(env, np.ones(n) / n, mode="same")
    t = np.arange(x.size) / fs
    return np.interp(np.arange(0.0, t[-1], 1.0 / config.fs_env), t, env)


def envelope_lag(a: np.ndarray, b: np.ndarray, config: ClockConfig) -> tuple[float, float]:
    """Lag (s) of envelope b relative to a, and the normalized correlation."""
    a = (a - a.mean()) / (a.std() * a.size)
    b = (b - b.mean()) / b.std()
    n = min(a.size, b.size)
    xc = correlate(b[:n], a[:n], mode="full")
    lags = correlation_lags(n, n, mode="full") / config.fs_env
    keep = np.abs(lags) <= config.max_lag_s
    i = np.argmax(xc[keep])
    return float(lags[keep][i]), float(xc[keep][i])


def _pairs(sensors: list[str]) -> list[tuple[str, str]]:
    return list(combinations(sensors, 2))


def _check_strike_pairing(index: pl.DataFrame, sensors: list[str]) -> None:
    """Strike indices are numbered per sensor in time order; they pair up
    across sensors only if every sensor has the same strikes."""
    counts = index.group_by("sensor").len().sort("sensor")
    n = dict(zip(counts["sensor"].to_list(), counts["len"].to_list()))
    missing = [s for s in sensors if s not in n]
    if missing:
        raise ValueError(f"No strikes for {missing} in the strike index")
    if len({n[s] for s in sensors}) != 1:
        raise ValueError(
            f"Strike counts differ between sensors ({n}); strike indices cannot be "
            "paired across sensors. Check the time ranges in [process]."
        )


def measure_strike_tdoa(config: ClockConfig) -> pl.DataFrame:
    """Per-strike arrival-time differences t_b - t_a for every sensor pair.

    Columns: strike, time_<sensor> (detector picks), and for each pair (a, b):
    pick_<a>_<b> (pick difference), dt_<a>_<b> (refined by envelope
    correlation) and rho_<a>_<b> (envelope correlation).
    """
    sensors = list(config.moorings)
    index = pl.read_csv(config.strike_index).filter(pl.col("sensor").is_in(sensors))
    _check_strike_pairing(index, sensors)
    picks = index.with_columns(
        pl.col("time").str.to_datetime(time_unit="us")
    ).pivot(on="sensor", index="strike_index", values="time").sort("strike_index")

    rows = []
    with h5py.File(config.strike_data, "r") as f:
        for k, *times in picks.select(["strike_index", *sensors]).iter_rows():
            t = dict(zip(sensors, times))
            env = {}
            for s in sensors:
                g = f[s][f"{k:04d}"]
                x = g["data"][()].squeeze()
                env[s] = strike_envelope(x, float(g.attrs["sampling_rate"]), config)
            row = {"strike": k, **{f"time_{s}": t[s] for s in sensors}}
            for a, b in _pairs(sensors):
                pick_dt = (t[b] - t[a]).total_seconds()
                lag, rho = envelope_lag(env[a], env[b], config)
                row[f"pick_{a}_{b}"] = pick_dt
                row[f"dt_{a}_{b}"] = pick_dt + lag
                row[f"rho_{a}_{b}"] = rho
            rows.append(row)
    tdoa = pl.DataFrame(rows)

    # Mispaired strikes would show as pick differences off by a strike interval
    for a, b in _pairs(sensors):
        d = tdoa[f"pick_{a}_{b}"]
        frac = float(((d - d.median()).abs() > 0.5).mean())
        if frac > config.max_pick_outlier_fraction:
            raise ValueError(
                f"{100 * frac:.1f}% of {a}-{b} pick differences are more than 0.5 s "
                "from their median; the strikes may be mispaired across sensors."
            )
    return tdoa


def _dt(tdoa: pl.DataFrame, a: str, b: str) -> pl.Series:
    """Arrival-time difference t_b - t_a, whichever way the pair is stored."""
    if f"dt_{a}_{b}" in tdoa.columns:
        return tdoa[f"dt_{a}_{b}"]
    return -tdoa[f"dt_{b}_{a}"]


def _applied_corrections(config: ClockConfig) -> dict[str, float]:
    """The corrections included in the strike times (strike_data.h5 attrs)."""
    with h5py.File(config.strike_data, "r") as f:
        return {
            s: float(f[s].attrs.get(CORRECTION_COLUMN, 0.0)) for s in config.moorings
        }


def _pct(x, p=(5, 50, 95)) -> tuple[float, float, float]:
    return tuple(float(v) for v in np.percentile(np.asarray(x), p))


def estimate_offsets(
    tdoa: pl.DataFrame, geo: pl.DataFrame, config: ClockConfig
) -> tuple[pl.DataFrame, dict]:
    """Residual clock offset of each non-reference sensor, per strike.

    Returns:
        The strikes used, with columns c_m_s and offset_<sensor>_s (offset via
        the first reference) and offset_<sensor>_via_<ref2>_s, and a dict of
        summary statistics.
    """
    r1, r2 = config.references
    sensors = list(config.moorings)
    targets = [s for s in sensors if s not in config.references]
    rng = dict(zip(geo["sensor"].to_list(), geo["range_m"].to_list()))

    rho_cols = [c for c in tdoa.columns if c.startswith("rho_")]
    good = tdoa.filter(pl.all_horizontal(pl.col(rho_cols) > config.min_correlation))
    c = (rng[r2] - rng[r1]) / _dt(good, r1, r2)
    good = good.with_columns(c.alias("c_m_s"))
    stats = {
        "n_strikes": tdoa.height,
        "n_used": good.height,
        "c_m_s": _pct(c),
        "targets": {},
    }
    for s in targets:
        off1 = (rng[r1] - rng[s]) / c - _dt(good, s, r1)
        off2 = (rng[r2] - rng[s]) / c - _dt(good, s, r2)
        good = good.with_columns(
            off1.alias(f"offset_{s}_s"), off2.alias(f"offset_{s}_via_{r2}_s")
        )
        c_med = float(np.median(c))
        sep = _separation_m(geo, s, r1)
        stats["targets"][s] = {
            "offset_s": _pct(off1),
            "offset_via_ref2_s": _pct(off2),
            "apparent_c_m_s": _pct((rng[r1] - rng[s]) / _dt(good, s, r1)),
            "max_possible_dt_s": sep / c_med,
            "measured_dt_s": _pct(_dt(good, s, r1)),
            "expected_dt_s": (rng[r1] - rng[s]) / c_med,
            "ms_per_m_s": abs(rng[r1] - rng[s]) / c_med**2 * 1e3,
        }
    return good, stats


def _time_in_file(times: pl.Series, inventory_csv: Path) -> np.ndarray:
    """Seconds since the start of the file that holds each time."""
    starts = np.sort(
        pl.read_csv(inventory_csv, infer_schema=False)["timestamp"]
        .str.to_datetime(time_unit="us")
        .to_numpy()
    )
    t = times.to_numpy().astype("datetime64[us]")
    i = np.clip(np.searchsorted(starts, t, side="right") - 1, 0, None)
    return (t - starts[i]) / np.timedelta64(1, "s")


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------


def _fmt(p, nd=4) -> str:
    lo, med, hi = p
    return f"{med:.{nd}f} ({lo:.{nd}f} to {hi:.{nd}f})"


def _closure(applied, table, residual, config) -> dict[str, dict]:
    """Applied, implied and tabulated correction of every sensor."""
    out = {}
    for s in config.moorings:
        if s in config.references:
            out[s] = dict(applied=applied[s], implied=table.get(s, 0.0), residual=None)
            continue
        implied = applied[s] - residual[s]
        out[s] = dict(applied=applied[s], implied=implied, residual=residual[s])
    return out


def write_report(
    good: pl.DataFrame,
    geo: pl.DataFrame,
    stats: dict,
    closure: dict,
    config: ClockConfig,
) -> str:
    r1, r2 = config.references
    M = config.moorings
    rng = dict(zip(geo["sensor"].to_list(), geo["range_m"].to_list()))
    lines = [
        f"# Clock check: pile {config.source_pile} strikes",
        "",
        f"Strikes: {stats['n_strikes']}; used (envelope correlation > "
        f"{config.min_correlation} on all pairs): {stats['n_used']}. Reference "
        f"clocks: {M[r1]}, {M[r2]}. Offset = recorder time minus true time; "
        "correction = -offset, added to recorder time.",
        "",
        f"## Geometry (WGS84 geodesic from {config.source_pile})",
        "",
        "| Sensor | Range (m) | Azimuth from pile (deg) |",
        "|---|---|---|",
    ]
    for row in geo.iter_rows(named=True):
        lines.append(
            f"| {row['mooring']} | {row['range_m']:.1f} | {row['azimuth_deg']:.2f} |"
        )
    lines += [
        "",
        "## Arrival-time differences (s), median (5th to 95th percentile)",
        "",
        "| Pair | Detector picks | Envelope correlation |",
        "|---|---|---|",
    ]
    for a, b in _pairs(list(M)):
        lines.append(
            f"| {M[b]} - {M[a]} | {_fmt(_pct(good[f'pick_{a}_{b}']))} | "
            f"{_fmt(_pct(good[f'dt_{a}_{b}']))} |"
        )
    lines += [
        "",
        f"Propagation speed from {M[r2]} - {M[r1]}: {_fmt(stats['c_m_s'], 1)} m/s.",
        "",
        "## Residual offsets (s), in the time base of the strike data",
        "",
    ]
    tt = (good["time_" + r1] - good["time_" + r1][0]).dt.total_seconds().to_numpy()
    for s, st in stats["targets"].items():
        off = good[f"offset_{s}_s"].to_numpy()
        lines += [
            f"### {M[s]}",
            "",
            f"- Offset via {M[r1]}: {_fmt(st['offset_s'])} s; via {M[r2]}: "
            f"{_fmt(st['offset_via_ref2_s'])} s.",
            f"- Measured {M[r1]} - {M[s]}: {_fmt(st['measured_dt_s'])} s; expected "
            f"{st['expected_dt_s']:.4f} s; largest possible for any source position "
            f"{st['max_possible_dt_s']:.3f} s.",
            f"- Speed implied with no clock offset: {_fmt(st['apparent_c_m_s'], 1)} m/s.",
            f"- Sensitivity to the speed: {st['ms_per_m_s']:.2f} ms per m/s.",
            f"- Trend over the event: {np.polyfit(tt, off, 1)[0] * 3600e3:.2f} ms/h.",
        ]
        if config.inventory_dir is not None:
            inv = Path(config.inventory_dir) / f"inventory_{s}.csv"
            if inv.exists():
                tif = _time_in_file(good["time_" + s], inv)
                slope = np.polyfit(tif, off, 1)[0]
                lines.append(
                    f"- Trend with time since the start of each file: "
                    f"{slope * 60e3:.2f} ms per 60 s."
                )
        blk = (
            good.with_columns(pl.col("time_" + r1).dt.truncate("10m").alias("block"))
            .group_by("block")
            .agg(pl.col(f"offset_{s}_s").median())
            .sort("block")
        )
        lines += ["", f"| 10 min block ({M[r1]} time) | Median offset (s) |", "|---|---|"]
        lines += [f"| {b:%H:%M} | {v:.4f} |" for b, v in blk.iter_rows()]
        lines.append("")
    lines += [
        "## Closure",
        "",
        "| Sensor | Correction in strike data (s) | Residual offset (s) | "
        "Correction implied (s) | Clock table (s) |",
        "|---|---|---|---|---|",
    ]
    table = read_clock_table(config.clock_table)
    for s, cl in closure.items():
        res = "reference" if cl["residual"] is None else f"{cl['residual']:+.4f}"
        tab = f"{table[s]:+.4f}" if s in table else "none"
        lines.append(
            f"| {M[s]} | {cl['applied']:+.4f} | {res} | {cl['implied']:+.4f} | {tab} |"
        )
    text = "\n".join(lines) + "\n"
    (config.report_dir / "summary.md").write_text(text)
    return text


def plot_clock_check(good: pl.DataFrame, geo: pl.DataFrame, stats: dict, config: ClockConfig):
    r1, r2 = config.references
    M = config.moorings
    rng = dict(zip(geo["sensor"].to_list(), geo["range_m"].to_list()))
    c = float(stats["c_m_s"][1])
    targets = list(stats["targets"])
    t1 = good["time_" + r1].to_numpy()
    fig, ax = plt.subplots(3, 1, figsize=(7, 8), constrained_layout=True)
    fig.suptitle(f"Pile {config.source_pile}: {good.height} strikes", fontsize=10)
    for i, (a, b) in enumerate([(s, r1) for s in targets] + [(r1, r2)]):
        col = f"C{i}"
        ax[0].plot(t1, _dt(good, a, b), ".", ms=2, color=col, label=f"{M[b]} - {M[a]}")
        ax[0].axhline((rng[b] - rng[a]) / c, color=col, ls="--", lw=1)
    ax[0].set_ylabel("Arrival-time difference (s)")
    ax[0].set_title(f"(a) measured; dashed: range difference / {c:.0f} m/s", loc="left")
    ax[0].legend(fontsize=7)
    for s in targets:
        ax[1].plot(t1, good[f"offset_{s}_s"], ".", ms=2, label=M[s])
    ax[1].set_ylabel("Residual clock offset (s)")
    ax[1].set_title(f"(b) offset re {M[r1]}, per strike", loc="left")
    ax[1].legend(fontsize=7)
    if config.inventory_dir is not None:
        for s in targets:
            inv = Path(config.inventory_dir) / f"inventory_{s}.csv"
            if inv.exists():
                ax[2].plot(_time_in_file(good["time_" + s], inv), good[f"offset_{s}_s"],
                           ".", ms=2, label=M[s])
    ax[2].set_xlabel("Time since start of the recorder file (s)")
    ax[2].set_ylabel("Residual clock offset (s)")
    ax[2].set_title("(c) offset within files", loc="left")
    for a in ax[:2]:
        a.set_xlabel(f"Time ({M[r1]} clock)")
    fig.savefig(config.report_dir / "clock_check.png", dpi=200, facecolor="white")
    plt.close(fig)


def write_clock_table(path: Path, closure: dict, stats: dict, config: ClockConfig) -> None:
    """Write the implied corrections (references keep their table values)."""
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = []
    for s, cl in closure.items():
        st = stats["targets"].get(s)
        rows.append(
            dict(
                sensor=s,
                correction_s=round(cl["implied"], 6),
                residual_p05_s=None if st is None else round(st["offset_s"][0], 6),
                residual_p95_s=None if st is None else round(st["offset_s"][2], 6),
                role="reference" if st is None else "estimated",
                n_strikes=stats["n_used"],
                source_pile=config.source_pile,
                estimated_utc=stamp,
            )
        )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(path)


def run_clock_check(config: ClockConfig, update: bool = False) -> dict:
    """Measure the clock offsets from the strikes, report, optionally update.

    Args:
        config: Clock-check configuration.
        update: Write the implied corrections to the clock table.

    Returns:
        Closure per sensor: applied, implied and residual (s).
    """
    config.report_dir.mkdir(parents=True, exist_ok=True)
    geo = load_geometry(config)
    tdoa = measure_strike_tdoa(config)
    tdoa.write_csv(config.report_dir / "strike_tdoa.csv")
    good, stats = estimate_offsets(tdoa, geo, config)
    applied = _applied_corrections(config)
    residual = {s: st["offset_s"][1] for s, st in stats["targets"].items()}
    table = read_clock_table(config.clock_table)
    closure = _closure(applied, table, residual, config)
    print(write_report(good, geo, stats, closure, config))
    plot_clock_check(good, geo, stats, config)

    stale = {
        s: cl for s, cl in closure.items()
        if abs(cl["implied"] - table.get(s, 0.0)) > config.tolerance_s
    }
    open_residual = {
        s: cl for s, cl in closure.items()
        if cl["residual"] is not None and abs(cl["residual"]) > config.tolerance_s
    }
    for s, cl in {**open_residual, **stale}.items():
        logger.warning(
            f"{s}: correction in strike data {cl['applied']:+.4f} s, implied "
            f"{cl['implied']:+.4f} s, clock table {table.get(s, 0.0):+.4f} s."
        )
    if not open_residual and not stale:
        logger.info("Clock closure: residual offsets within tolerance; table is current.")
    elif not stale:
        logger.warning(
            "The clock table already holds the implied corrections, but the strike "
            "data were made without them. Run `workflow inventory`, rerun the "
            "processing, then `workflow clock` to confirm closure."
        )
    else:
        if update:
            write_clock_table(config.clock_table, closure, stats, config)
            logger.warning(
                f"Clock table updated: {config.clock_table}. Next: `workflow inventory` "
                "(applies it to the inventories and annotations), then rerun the "
                "processing from strike detection, and `workflow clock` again to "
                "confirm closure."
            )
        else:
            logger.warning("Run `workflow clock --update` to write the implied corrections.")
    return closure
