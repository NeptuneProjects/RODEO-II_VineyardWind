"""Directions of arrival that depend on denoising.

Each localized call is matched, at every site, to an annotated call scored by
the detectability analysis ([detectability] output_calls). The match uses the
same one-to-one rule and tolerance as the detectability scoring, after
removing each site's matched-filter lag (stored with the detectability
envelopes) from the localization arrival time.

A DOA estimate outside the pile-driving intervals is not classified: with no
pile-driving noise there is nothing for denoising to remove. During pile
driving, an estimate is scored if its call matches an annotated call at every
site. A scored estimate is recovered without denoising if the detector on the
original channel detects the call at every site at the operating false-alarm
rate; otherwise it is recovered only by denoising.

Output (reports/evaluation/doa_recovery.csv): one row per localized call with
its time, DOA, the matched annotation and original/denoised hits per site, and
status, one of "outside_piling", "unmatched" (during pile driving, but not
matched to an annotated call at every site), "original" or "denoised_only".
"""

import logging
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import BaseModel

from vineyard.detectability import match

logger = logging.getLogger(__name__)

_US = np.timedelta64(1, "us")


class DOARecoveryConfig(BaseModel):
    """Configuration of the DOA recovery analysis.

    Attributes:
        localization_file: Localized calls (synced from [tdoa]).
        calls_file: Per-call detectability hits (synced from [detectability]).
        envelope_dir: Detectability envelope cache holding each site's
            matched-filter lag (synced from [detectability]).
        sensors: Sites (synced from [process.denoise].sensors).
        fa_rate_per_hour: Operating false-alarm rate (synced from
            [detectability].operating_fa_per_hour).
        match_tolerance_s: Matching tolerance (synced from [detectability]).
        output_file: Per-call output CSV.
    """

    localization_file: Path | None = None
    calls_file: Path | None = None
    envelope_dir: Path | None = None
    sensors: list[str] | None = None
    fa_rate_per_hour: float | None = None
    match_tolerance_s: float | None = None
    output_file: Path = Path("reports/evaluation/doa_recovery.csv")


def _seconds(t: np.ndarray) -> np.ndarray:
    return np.asarray(t, "datetime64[us]").astype(np.int64) * 1e-6


def doa_recovery(
    config: DOARecoveryConfig,
    time_ranges: list[tuple[np.datetime64, np.datetime64]],
) -> pl.DataFrame:
    """Classify every localized call by whether it needs denoising."""
    loc = pl.read_csv(config.localization_file, try_parse_dates=True).sort("timestamp")
    calls = pl.read_csv(config.calls_file, try_parse_dates=True).filter(
        pl.col("target_fa_per_hour") == config.fa_rate_per_hour
    )
    if calls.is_empty():
        raise ValueError(
            f"No calls at {config.fa_rate_per_hour} false alarms/h in {config.calls_file}"
        )

    t_loc = _seconds(loc["timestamp"].to_numpy())
    out = loc.select("timestamp", "doa_brg")
    scored = np.ones(len(loc), bool)
    original = np.ones(len(loc), bool)
    for s in config.sensors:
        lag = float(np.load(config.envelope_dir / f"{s}_envelope.npz")["offset_s"])
        cs = calls.filter(pl.col("sensor") == s).sort("time")
        arrival = t_loc + loc[s].to_numpy() - lag
        # match() pairs each annotated call with at most one localization and
        # needs the localizations in time order
        order = np.argsort(arrival)
        m = match(arrival[order], _seconds(cs["time"].to_numpy()), config.match_tolerance_s)
        k = np.full(len(loc), -1)
        k[order[m[m >= 0]]] = np.flatnonzero(m >= 0)
        hit_o = np.zeros(len(loc), bool)
        hit_d = np.zeros(len(loc), bool)
        ok = k >= 0
        hit_o[ok] = cs["hit_original"].to_numpy()[k[ok]]
        hit_d[ok] = cs["hit_denoised"].to_numpy()[k[ok]]
        call_t = np.full(len(loc), np.datetime64("NaT"), "datetime64[us]")
        call_t[ok] = cs["time"].to_numpy()[k[ok]]
        out = out.with_columns(
            pl.Series(f"call_time_{s}", call_t),
            pl.Series(f"hit_original_{s}", hit_o),
            pl.Series(f"hit_denoised_{s}", hit_d),
        )
        scored &= ok
        original &= hit_o

    t = loc["timestamp"].to_numpy()
    piling = np.zeros(len(loc), bool)
    for start, end in time_ranges:
        piling |= (t >= start) & (t <= end)
    status = np.select(
        [~piling, ~scored, original],
        ["outside_piling", "unmatched", "original"],
        default="denoised_only",
    )
    return out.with_columns(pl.Series("status", status))


def run_doa_recovery(
    config: DOARecoveryConfig,
    time_ranges: list[tuple[np.datetime64, np.datetime64]],
) -> pl.DataFrame:
    """Classify the localized calls, write the CSV and log the counts."""
    df = doa_recovery(config, time_ranges)
    config.output_file.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(config.output_file)

    n = df["status"].value_counts()
    counts = dict(zip(n["status"], n["count"]))
    n_scored = counts.get("original", 0) + counts.get("denoised_only", 0)
    logger.info(
        f"DOA recovery at {config.fa_rate_per_hour:g} false alarms/h: "
        f"{len(df)} localized, {n_scored} scored, "
        f"{counts.get('denoised_only', 0)} recovered only by denoising, "
        f"{counts.get('outside_piling', 0)} outside pile driving, "
        f"{counts.get('unmatched', 0)} unmatched during pile driving"
    )
    scored = df.filter(pl.col("status").is_in(["original", "denoised_only"]))
    for s in config.sensors:
        logger.info(f"  missed on original at {s}: {(~scored[f'hit_original_{s}']).sum()}")
    logger.info(f"Saved {config.output_file}")
    return df
