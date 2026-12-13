"""SNR and timing uncertainty of the annotated calls, and shared annotation helpers.

Detection performance is evaluated by vineyard.detectability (blind CFAR
detector, Table 2).
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import reduce
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import BaseModel
from tqdm import tqdm

from vineyard.process import estimate_detection_snr

# Matched-filter output peak search window (s) about an annotated call time;
# the output peak lags the annotation by about 0.2-0.3 s.
ANNOTATION_PEAK_WINDOW_S = (-0.5, 1.0)


class EvaluationConfig(BaseModel):
    annotations_file: Path
    report_dir: Path | None = None
    # SNR at annotated call times (denoised channel only)
    pc_data_dir: Path | None = None
    compute_snr: bool = True
    denoised_pc_channel: int = 5
    template_duration_s: float = 1.0
    f_low_hz: float = 19.0
    f_high_hz: float = 24.0
    snr_max_workers: int = 10


def load_annotations(path: Path) -> pl.DataFrame:
    """Load the manual annotation CSV and parse the 'time' column as datetime."""
    return pl.read_csv(path).with_columns(
        pl.col("time").str.to_datetime(time_unit="us")
    )


def label_condition(
    df: pl.DataFrame,
    time_col: str,
    piling_ranges: list[tuple[np.datetime64, np.datetime64]],
) -> pl.DataFrame:
    """Add a 'condition' column indicating the noise environment.

    Args:
        df: DataFrame containing a datetime column.
        time_col: Name of the datetime column to test.
        piling_ranges: Active pile-driving intervals as (start, end) pairs of
            np.datetime64, e.g. from ProcessConfig.time_ranges.

    Returns:
        df with an additional string column 'condition': 'piling' or 'quiet'.
    """
    exprs = [
        (pl.col(time_col) >= pl.lit(start)) & (pl.col(time_col) <= pl.lit(end))
        for start, end in piling_ranges
    ]
    is_piling = reduce(lambda a, b: a | b, exprs)
    return df.with_columns(
        pl.when(is_piling)
        .then(pl.lit("piling"))
        .otherwise(pl.lit("quiet"))
        .alias("condition")
    )


def _snr_for_row(
    row: dict,
    pc_data_dir: Path,
    channel: int,
    template_duration_s: float,
    f_low_hz: float,
    f_high_hz: float,
    annotation_time_col: str,
) -> dict | None:
    sensor = row["sensor"]
    pc_path = pc_data_dir / f"{sensor}_pc.h5"
    if not pc_path.exists():
        logging.warning("PC file not found: %s — skipping", pc_path)
        return None

    t = np.datetime64(row[annotation_time_col])
    try:
        result = estimate_detection_snr(
            pc_path=pc_path,
            channel=channel,
            detection_time=t,
            template_duration_s=template_duration_s,
            f_low_hz=f_low_hz,
            f_high_hz=f_high_hz,
            peak_window_s=ANNOTATION_PEAK_WINDOW_S,
        )
        snr_db = 10 * np.log10(result["snr_p"]) if result["snr_p"] > 0 else float("nan")
        sigma_t_ms = (
            result["sigma_t_s"] * 1e3
            if np.isfinite(result["sigma_t_s"])
            else float("nan")
        )
        var_t_ms2 = sigma_t_ms**2 if np.isfinite(sigma_t_ms) else float("nan")
    except Exception:
        logging.warning(
            "SNR estimation failed for %s at %s (channel %d)",
            sensor,
            t,
            channel,
            exc_info=True,
        )
        snr_db = float("nan")
        sigma_t_ms = float("nan")
        var_t_ms2 = float("nan")

    return {
        "sensor": sensor,
        "time": row[annotation_time_col],
        "condition": row["condition"],
        "snr_db": snr_db,
        "sigma_t_ms": sigma_t_ms,
        "var_t_ms2": var_t_ms2,
    }


def estimate_snr_at_annotations(
    annotations: pl.DataFrame,
    pc_data_dir: Path,
    channel: int,
    template_duration_s: float,
    f_low_hz: float,
    f_high_hz: float,
    max_workers: int = 4,
    annotation_time_col: str = "time",
) -> pl.DataFrame:
    """Estimate SNR on the denoised PC channel at each annotated whale call.

    Returns:
        DataFrame with one row per annotation: sensor, time, condition,
        snr_db, sigma_t_ms, var_t_ms2, unix_time_us.
    """
    rows = list(annotations.iter_rows(named=True))
    records: list[dict] = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                _snr_for_row,
                row,
                pc_data_dir,
                channel,
                template_duration_s,
                f_low_hz,
                f_high_hz,
                annotation_time_col,
            ): row
            for row in rows
        }
        for future in tqdm(
            as_completed(futures), total=len(rows), desc="Estimating SNR"
        ):
            result = future.result()
            if result is not None:
                records.append(result)

    return pl.DataFrame(records).with_columns(
        pl.col("time").dt.epoch(time_unit="us").alias("unix_time_us")
    )


def run_evaluation(
    config: EvaluationConfig,
    piling_ranges: list[tuple[np.datetime64, np.datetime64]],
) -> None:
    """SNR and CRLB timing uncertainty at the annotated calls (Table 1)."""
    logging.info("Loading annotations from %s", config.annotations_file)
    ann = load_annotations(config.annotations_file)
    ann = label_condition(ann, "time", piling_ranges)

    snr_df: pl.DataFrame | None = None
    if config.pc_data_dir is not None and config.compute_snr:
        logging.info(
            "Estimating SNR at annotated call times from %s", config.pc_data_dir
        )
        snr_df = estimate_snr_at_annotations(
            ann,
            config.pc_data_dir,
            config.denoised_pc_channel,
            config.template_duration_s,
            config.f_low_hz,
            config.f_high_hz,
            config.snr_max_workers,
        )
        # Calls whose SNR windows extend past the ends of the file have no SNR.
        snr_summary = (
            snr_df.filter(pl.col("var_t_ms2").is_not_nan())
            .group_by("sensor", "condition")
            .agg(
                pl.col("snr_db").mean().alias("mean_snr_db"),
                pl.col("snr_db").std().alias("std_snr_db"),
                pl.col("snr_db").median().alias("median_snr_db"),
                pl.col("var_t_ms2").mean().alias("mean_var_t_ms2"),
                pl.col("var_t_ms2").std().alias("std_var_t_ms2"),
                pl.col("var_t_ms2").median().alias("median_var_t_ms2"),
                pl.col("var_t_ms2").quantile(0.25).alias("q1_var_t_ms2"),
                pl.col("var_t_ms2").quantile(0.75).alias("q3_var_t_ms2"),
                pl.len().alias("n"),
            )
            .sort("sensor", "condition")
        )
        print("\n=== SNR at annotated call times (denoised channel) ===")
        print(snr_summary)

    if config.report_dir is not None:
        config.report_dir.mkdir(parents=True, exist_ok=True)
        if snr_df is not None:
            snr_df.write_csv(config.report_dir / "snr_comparison.csv")
            snr_summary.write_csv(config.report_dir / "snr_summary.csv")
        logging.info("Evaluation report saved to %s", config.report_dir)
