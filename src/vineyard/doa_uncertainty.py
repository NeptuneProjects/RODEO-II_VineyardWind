"""Reduction of DOA uncertainty by denoising.

Only the timing part of the DOA uncertainty depends on denoising: sound speed,
sensor positions and array geometry are common to the original and denoised
data. For every localized call, the timing uncertainty sigma_t at each site is
estimated on both matched-filter channels of {sensor}_pc.h5 with the
estimator used by the localization (process.compute_sigma_tdoa_per_detection:
ISO 18406 mean-square SNR, Cramer-Rao bound), at the arrival times of the
localized call. Both are propagated to the bearing with the same geometry,

    sigma_theta = sqrt(var_tdoa * k),    k = doa_brg_unc**2 / var_tdoa,

where k = 1 / (|s_n|^2 ||g||^2) is taken from the localization, so the two
channels differ only in var_tdoa. The denoised values are recomputed and
checked against the localization.

On the original channel the peak is searched in the same window about the
arrival time. A strike in that window raises the original-channel peak and so
lowers its sigma_t; the reduction by denoising is then understated, not
overstated.

Outputs:
  output_calls    per localized call: status (from [doa_recovery]), condition
                  (quiet outside pile driving; piling for the scored calls;
                  empty for the unmatched call), SNR and
                  sigma_t per site and channel, sigma_theta per channel
                  (reports/evaluation/doa_uncertainty.csv)
  output_summary  medians and quartiles per site and condition
                  (reports/evaluation/doa_uncertainty_summary.csv)
"""

import logging
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import BaseModel

from vineyard.process import compute_sigma_tdoa_per_detection

logger = logging.getLogger(__name__)

_SITES = {"3dvha": "Site A", "vla1": "Site B", "vla2": "Site C"}


class DOAUncertaintyConfig(BaseModel):
    """Configuration of the DOA uncertainty comparison.

    Attributes:
        localization_file: Localized calls (synced from [tdoa]).
        recovery_file: DOA recovery table (synced from [doa_recovery]).
        pc_data_path: Directory of {sensor}_pc.h5 (synced from [tdoa]).
        channels: Matched-filter channels of {sensor}_pc.h5; the denoised
            channel is the one used by the localization.
        template_duration_s, f_low_hz, f_high_hz, filt_type, filt_freq,
            snr_window_s: Estimator settings (synced from [tdoa]).
        rtol: Tolerance of the check of the recomputed denoised var_tdoa.
        output_calls: Per-call output CSV.
        output_summary: Summary output CSV.
    """

    localization_file: Path | None = None
    recovery_file: Path | None = None
    pc_data_path: Path | None = None
    channels: dict[str, int] = {"original": 3, "denoised": 5}
    template_duration_s: float | None = None
    f_low_hz: float | None = None
    f_high_hz: float | None = None
    filt_type: str | None = None
    filt_freq: list[float] | float | None = None
    snr_window_s: float | None = None
    rtol: float = 1e-6
    output_calls: Path = Path("reports/evaluation/doa_uncertainty.csv")
    output_summary: Path = Path("reports/evaluation/doa_uncertainty_summary.csv")


def doa_uncertainty(config: DOAUncertaintyConfig) -> pl.DataFrame:
    """sigma_t and sigma_theta of every localized call on both channels."""
    loc = pl.read_csv(config.localization_file, try_parse_dates=True)
    status = pl.read_csv(config.recovery_file, try_parse_dates=True).select(
        "timestamp", "status"
    )
    # Geometry factor of each call, common to both channels (deg^2 / s^2)
    k = (loc["doa_brg_unc"] ** 2 / loc["var_tdoa"]).to_numpy()

    out = loc.select("timestamp", "doa_brg")
    for ch, idx in config.channels.items():
        logger.info(f"Estimating sigma_t on the {ch} channel ({idx})")
        sig = compute_sigma_tdoa_per_detection(
            loc.select("timestamp", *_SITES),
            config.pc_data_path,
            idx,
            config.template_duration_s,
            config.f_low_hz,
            config.f_high_hz,
            filt_type=config.filt_type,
            filt_freq=config.filt_freq,
            window_s=config.snr_window_s,
        )
        if ch == "denoised":
            ref = loc["var_tdoa"].to_numpy()
            ok = np.isfinite(ref)
            if not np.allclose(sig["var_tdoa"].to_numpy()[ok], ref[ok], rtol=config.rtol):
                raise ValueError(
                    "Recomputed denoised var_tdoa does not match the localization; "
                    "rerun 'localize' or check the [tdoa] settings."
                )
        out = out.with_columns(
            *[sig[f"snr_p_db_{s}"].alias(f"snr_db_{s}_{ch}") for s in _SITES],
            *[(sig[f"sigma_t_{s}"] * 1e3).alias(f"sigma_t_ms_{s}_{ch}") for s in _SITES],
            pl.Series(f"sigma_theta_deg_{ch}", np.sqrt(sig["var_tdoa"].to_numpy() * k)),
        )

    return (
        out.join(status, on="timestamp", how="left")
        .with_columns(pl.col("status").fill_null("unmatched"))
        .with_columns(
            pl.when(pl.col("status") == "outside_piling")
            .then(pl.lit("quiet"))
            .when(pl.col("status").is_in(["original", "denoised_only"]))
            .then(pl.lit("piling"))
            .otherwise(pl.lit(None))
            .alias("condition")
        )
    )


def summarize_uncertainty(df: pl.DataFrame, channels: list[str]) -> pl.DataFrame:
    """Medians and quartiles of sigma_t per site and of sigma_theta, per condition."""
    rows = []
    quantities = {name: f"sigma_t_ms_{s}" for s, name in _SITES.items()}
    quantities["DOA"] = "sigma_theta_deg"
    for condition in ("quiet", "piling"):
        sub = df.filter(pl.col("condition") == condition)
        for site, stem in quantities.items():
            row = {"condition": condition, "quantity": site, "n": len(sub)}
            vals = {}
            for ch in channels:
                v = sub[f"{stem}_{ch}"].drop_nans().drop_nulls().to_numpy()
                vals[ch] = v
                q1, med, q3 = np.percentile(v, [25, 50, 75])
                row |= {f"{ch}_median": med, f"{ch}_q1": q1, f"{ch}_q3": q3}
            ratio = sub[f"{stem}_{channels[0]}"] / sub[f"{stem}_{channels[1]}"]
            row["ratio_median"] = float(ratio.drop_nans().drop_nulls().median())
            rows.append(row)
    return pl.DataFrame(rows)


def run_doa_uncertainty(config: DOAUncertaintyConfig) -> pl.DataFrame:
    """Compare the DOA uncertainty on both channels and write both outputs."""
    df = doa_uncertainty(config)
    config.output_calls.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(config.output_calls)
    summary = summarize_uncertainty(df, list(config.channels))
    summary.write_csv(config.output_summary)
    with pl.Config(tbl_cols=-1, tbl_width_chars=200, float_precision=4):
        logger.info(f"DOA uncertainty, original / denoised:\n{summary}")
    logger.info(f"Saved {config.output_calls} and {config.output_summary}")
    return summary
