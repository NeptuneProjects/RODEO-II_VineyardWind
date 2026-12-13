"""Check the relative clock timing of the 3DVHA, VLA1 and VLA2 with AN36 strikes.

Pile AN36 is a source at a known position, so the difference between the
arrival times of one strike at two sensors depends only on the difference in
range and on the mean horizontal propagation speed between the sensors. The
unknown time of each strike cancels in the difference.

Each strike's relative arrival time is measured by cross-correlating the
100-300 Hz envelopes of the stored strike waveforms (data/acoustic/strikes/
strike_data.h5), starting from the detector picks in strike_index.csv.

Assuming the VLA1 and VLA2 clocks agree (both SHRU recorders), the VLA1-VLA2
arrival-time difference gives the propagation speed c. The 3DVHA-VLA1
difference then gives the 3DVHA clock offset relative to the SHRU recorders.
The script also computes the mean propagation speed that each path would need
if no clock offset existed, to test whether horizontal variation of the sound
speed could explain the 3DVHA-VLA1 difference.

Outputs go to reports/clock_check/.

Usage:
    uv run python scripts/clock_check.py
"""

from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyproj import Geod
from scipy.signal import butter, correlate, correlation_lags, hilbert, sosfiltfilt

STRIKE_INDEX = Path("data/acoustic/strikes/strike_index.csv")
STRIKE_DATA = Path("data/acoustic/strikes/strike_data.h5")
SENSORS = Path("data/sensors.csv")
TURBINES = Path("data/turbines.csv")
PILE = "AN36"
OUT_DIR = Path("reports/clock_check")

SITES = ["3dvha", "vla1", "vla2"]
MOORING = {"3dvha": "3DVHA", "vla1": "VLA1", "vla2": "VLA2"}
BAND_HZ = (100.0, 300.0)  # the strike detector band
FS_ENV = 4000.0  # common sampling rate of the envelopes, Hz
MAX_LAG_S = 0.25  # search range around the detector-pick difference
PICK_OFFSET_S = 1.1  # each stored window starts 1.1 s before the pick
ENV_SMOOTH_S = 0.01
FILE_START_SECOND = 2  # 3DVHA files start at hh:mm:02


def load_geometry() -> pd.DataFrame:
    """Geodesic range and azimuth from the pile to each mooring."""
    sensors = pd.read_csv(SENSORS).drop_duplicates("mooring_name")
    turbines = pd.read_csv(TURBINES).set_index("Turbine")
    lat0, lon0 = turbines.loc[PILE, ["lat", "lon"]]
    geod = Geod(ellps="WGS84")
    rows = []
    for site in SITES:
        s = sensors[sensors.mooring_name == MOORING[site]].iloc[0]
        az, _, r = geod.inv(lon0, lat0, s.longitude, s.latitude)
        rows.append(
            dict(site=site, latitude=s.latitude, longitude=s.longitude,
                 range_m=r, azimuth_deg=az % 360.0)
        )
    geo = pd.DataFrame(rows).set_index("site")
    # Separation between moorings
    for a in SITES:
        for b in SITES:
            _, _, d = geod.inv(geo.loc[a, "longitude"], geo.loc[a, "latitude"],
                               geo.loc[b, "longitude"], geo.loc[b, "latitude"])
            geo.loc[a, f"sep_{b}_m"] = d
    return geo


def envelope(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed 100-300 Hz envelope resampled to FS_ENV; time re the pick."""
    sos = butter(4, BAND_HZ, btype="bandpass", fs=fs, output="sos")
    env = np.abs(hilbert(sosfiltfilt(sos, x - x.mean())))
    n = max(1, int(round(ENV_SMOOTH_S * fs)))
    env = np.convolve(env, np.ones(n) / n, mode="same")
    t = np.arange(x.size) / fs - PICK_OFFSET_S
    t_new = np.arange(t[0], t[-1], 1.0 / FS_ENV)
    return t_new, np.interp(t_new, t, env)


def refine_lag(env_a: np.ndarray, env_b: np.ndarray) -> tuple[float, float]:
    """Lag (s) of b re a that maximizes the normalized envelope correlation."""
    a = (env_a - env_a.mean()) / (env_a.std() * env_a.size)
    b = (env_b - env_b.mean()) / env_b.std()
    n = min(a.size, b.size)
    xc = correlate(b[:n], a[:n], mode="full")
    lags = correlation_lags(n, n, mode="full") / FS_ENV
    keep = np.abs(lags) <= MAX_LAG_S
    i = np.argmax(xc[keep])
    return lags[keep][i], xc[keep][i]


def measure_tdoa(index: pd.DataFrame) -> pd.DataFrame:
    """Per-strike arrival-time differences for each sensor pair."""
    picks = index.pivot(index="strike_index", columns="sensor", values="time")
    rows = []
    with h5py.File(STRIKE_DATA, "r") as f:
        for k in picks.index:
            env = {}
            for site in SITES:
                g = f[site][f"{k:04d}"]
                x = g["data"][()].squeeze()
                env[site] = envelope(x, float(g.attrs["sampling_rate"]))[1]
            row = dict(strike=k, time_vla1=picks.loc[k, "vla1"])
            for a, b in [("3dvha", "vla1"), ("vla1", "vla2"), ("3dvha", "vla2")]:
                pick_dt = (picks.loc[k, b] - picks.loc[k, a]).total_seconds()
                lag, rho = refine_lag(env[a], env[b])
                row[f"pick_{a}_{b}"] = pick_dt
                row[f"dt_{a}_{b}"] = pick_dt + lag
                row[f"rho_{a}_{b}"] = rho
            row["time_3dvha"] = picks.loc[k, "3dvha"]
            rows.append(row)
    return pd.DataFrame(rows)


def q(x: pd.Series) -> str:
    p5, p50, p95 = np.percentile(x, [5, 50, 95])
    return f"{p50:.4f} ({p5:.4f} to {p95:.4f})"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    geo = load_geometry()
    index = pd.read_csv(STRIKE_INDEX, parse_dates=["time"])
    tdoa = measure_tdoa(index)
    tdoa.to_csv(OUT_DIR / "strike_tdoa.csv", index=False)

    r = geo["range_m"]
    dr_1a = r["vla1"] - r["3dvha"]
    dr_21 = r["vla2"] - r["vla1"]
    dr_2a = r["vla2"] - r["3dvha"]

    good = (tdoa[[c for c in tdoa if c.startswith("rho_")]] > 0.5).all(axis=1)
    t = tdoa[good]

    # Speed from the two SHRU recorders (assumed mutually synchronized)
    c_21 = dr_21 / t["dt_vla1_vla2"]
    c = float(np.median(c_21))
    # 3DVHA clock offset: observed 3DVHA time minus true time (s)
    offset_a = dr_1a / c_21 - t["dt_3dvha_vla1"]
    offset_a_via2 = dr_2a / c_21 - t["dt_3dvha_vla2"]

    # Speeds needed with no clock offset
    c_1a_apparent = dr_1a / t["dt_3dvha_vla1"]
    t_vla1 = r["vla1"] / c
    c_path_3dvha = r["3dvha"] / (t_vla1 - t["dt_3dvha_vla1"])
    max_tdoa_1a = geo.loc["3dvha", "sep_vla1_m"] / c

    # Offset vs time, and vs time since the 3DVHA file start
    t["offset_3dvha_s"] = offset_a
    secs = t["time_3dvha"].dt.second + t["time_3dvha"].dt.microsecond / 1e6
    t["time_in_file_s"] = (secs - FILE_START_SECOND) % 60.0

    lines = [
        "# Clock timing check: AN36 strikes on the 3DVHA, VLA1 and VLA2",
        "",
        f"Strikes: {len(tdoa)}; used (envelope correlation > 0.5 on all pairs): {good.sum()}.",
        "",
        "## Geometry (WGS84 geodesic from the AN36 position in data/turbines.csv)",
        "",
        "| Sensor | Range (m) | Azimuth from pile (deg) |",
        "|---|---|---|",
    ]
    for s in SITES:
        lines.append(f"| {MOORING[s]} | {r[s]:.1f} | {geo.loc[s, 'azimuth_deg']:.2f} |")
    lines += [
        "",
        f"Range differences: VLA1-3DVHA {dr_1a:.1f} m, VLA2-VLA1 {dr_21:.1f} m, VLA2-3DVHA {dr_2a:.1f} m.",
        f"Mooring separations: 3DVHA-VLA1 {geo.loc['3dvha', 'sep_vla1_m']:.1f} m, "
        f"VLA1-VLA2 {geo.loc['vla1', 'sep_vla2_m']:.1f} m.",
        "",
        "## Arrival-time differences (s), median (5th to 95th percentile)",
        "",
        "| Pair | Detector picks | Envelope correlation |",
        "|---|---|---|",
    ]
    for a, b in [("3dvha", "vla1"), ("vla1", "vla2"), ("3dvha", "vla2")]:
        lines.append(
            f"| {MOORING[b]} - {MOORING[a]} | {q(t[f'pick_{a}_{b}'])} | {q(t[f'dt_{a}_{b}'])} |"
        )
    lines += [
        "",
        "## Derived quantities",
        "",
        f"- Propagation speed from VLA2-VLA1 (SHRU clocks assumed in agreement): {q(c_21)} m/s.",
        f"- 3DVHA clock offset (3DVHA time minus SHRU time), from the VLA1 pair: {q(offset_a)} s.",
        f"- Same offset, from the VLA2 pair: {q(offset_a_via2)} s.",
        f"- Speed implied by VLA1-3DVHA with no clock offset: {q(c_1a_apparent)} m/s.",
        f"- Largest physically possible |VLA1-3DVHA| for any source position at c = {c:.0f} m/s: "
        f"{max_tdoa_1a:.3f} s.",
        f"- Mean speed along the pile-3DVHA path needed with no clock offset, "
        f"if the pile-VLA1 path averages {c:.0f} m/s: {q(c_path_3dvha)} m/s.",
        "",
        "## Stability of the 3DVHA offset",
        "",
    ]
    # Linear trend over the event and over each 60 s file
    tt = (t["time_vla1"] - t["time_vla1"].iloc[0]).dt.total_seconds()
    slope_event = np.polyfit(tt, t["offset_3dvha_s"], 1)[0]
    slope_file = np.polyfit(t["time_in_file_s"], t["offset_3dvha_s"], 1)[0]
    span_min = tt.iloc[-1] / 60
    lines += [
        f"- Trend over the {span_min:.0f} min of piling: {slope_event * 3600 * 1e3:.2f} ms/h.",
        f"- Trend with time since the start of each 60 s 3DVHA file: {slope_file * 60 * 1e3:.2f} ms per file.",
    ]
    # Offset per 10 min block
    blk = t.groupby(t["time_vla1"].dt.floor("10min"))["offset_3dvha_s"].median()
    lines += ["", "| 10 min block (VLA1 time) | Median 3DVHA offset (s) |", "|---|---|"]
    lines += [f"| {k:%H:%M} | {v:.4f} |" for k, v in blk.items()]
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # Figure
    plt.style.use("config/scirep_fig_style.mplstyle")
    fig, ax = plt.subplots(4, 1, figsize=(7, 10.5), constrained_layout=True)
    fig.suptitle(f"Pile {PILE}, 2023-12-01: {len(t)} strikes", fontsize=10)
    tm = t["time_vla1"]
    expected = {"3dvha_vla1": dr_1a / c, "vla1_vla2": dr_21 / c, "3dvha_vla2": dr_2a / c}
    for (a, b), color in zip([("3dvha", "vla1"), ("vla1", "vla2")], ["C0", "C1"]):
        ax[0].plot(tm, t[f"dt_{a}_{b}"], ".", ms=2, color=color,
                   label=f"{MOORING[b]} - {MOORING[a]} (measured)")
        ax[0].axhline(expected[f"{a}_{b}"], color=color, ls="--", lw=1,
                      label=f"{MOORING[b]} - {MOORING[a]} (range difference / {c:.0f} m/s)")
    ax[0].set_ylabel("Arrival-time difference (s)")
    ax[0].set_xlabel("Time on 2023-12-01 (VLA1 clock)")
    ax[0].legend(fontsize=7, loc="center right")
    ax[0].set_title("(a)", loc="left")

    # Measured minus expected for each pair, at the median VLA1-VLA2 speed
    pairs = [("3dvha", "vla1"), ("vla1", "vla2"), ("3dvha", "vla2")]
    jitter = np.random.default_rng(0).uniform(-0.15, 0.15, len(t))
    for i, (a, b) in enumerate(pairs):
        resid = t[f"dt_{a}_{b}"] - expected[f"{a}_{b}"]
        ax[1].plot(i + jitter, resid, ".", ms=1, color="0.6")
        ax[1].plot(i, np.median(resid), "o", color="k", ms=5)
        ax[1].text(i + 0.2, np.median(resid), f"median {np.median(resid):+.3f} s",
                   va="center", fontsize=8)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xlim(-0.4, len(pairs) - 0.1)
    ax[1].set_xticks(range(len(pairs)), [f"{MOORING[b]} - {MOORING[a]}" for a, b in pairs])
    ax[1].set_ylabel("Measured minus expected (s)")
    ax[1].set_title(f"(b) expected at {c:.0f} m/s", loc="left")

    ax[2].plot(tm, t["offset_3dvha_s"], ".", ms=2, color="k")
    ax[2].set_ylabel("3DVHA clock offset (s)")
    ax[2].set_xlabel("Time on 2023-12-01 (VLA1 clock)")
    ax[2].set_title("(c)", loc="left")

    ax[3].plot(t["time_in_file_s"], t["offset_3dvha_s"], ".", ms=2, color="k")
    ax[3].set_xlabel("Time since start of 3DVHA file (s)")
    ax[3].set_ylabel("3DVHA clock offset (s)")
    ax[3].set_title("(d)", loc="left")
    fig.savefig(OUT_DIR / "clock_check.png", dpi=200, facecolor="white")


if __name__ == "__main__":
    main()
