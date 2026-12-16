#! /usr/bin/env python3
"""Run workflows with a given configuration."""

import tomllib
from argparse import ArgumentParser
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from vineyard.clocks import ClockConfig, run_clock_check
from vineyard.detectability import DetectabilityConfig, run_detectability
from vineyard.doa_recovery import DOARecoveryConfig, run_doa_recovery
from vineyard.doa_uncertainty import DOAUncertaintyConfig, run_doa_uncertainty
from vineyard.etl import ETLConfig, run_etl, run_inventory
from vineyard.evaluate import EvaluationConfig, run_evaluation
from vineyard.figures import PlottingConfig, make_figures
from vineyard.process import ProcessConfig, detect_whale_calls, process_data
from vineyard.doa import localize_farfield
from vineyard.self_nulling import (
    SelfNullingConfig,
    run_injection_test,
    run_self_nulling,
)
from vineyard.strike_reduction import StrikeReductionConfig, run_strike_reduction
from vineyard.tdoa import LocalizationConfig


class MetadataConfig(BaseModel):
    """Configuration for sensor metadata."""

    sensor_data: Path = "data/sensors.csv"
    turbine_data: Path = "data/turbines.csv"
    source_pile: str = "AN36"
    calibration_dir: Path = "data/acoustic/calibration/"


class Config(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    metadata_config: MetadataConfig = Field(alias="metadata")
    etl_config: ETLConfig = Field(alias="etl")
    process_config: ProcessConfig = Field(alias="process")
    tdoa_config: LocalizationConfig = Field(alias="tdoa")
    plotting_config: PlottingConfig = Field(alias="plotting")
    evaluation_config: EvaluationConfig | None = Field(default=None, alias="evaluation")
    self_nulling_config: SelfNullingConfig | None = Field(default=None, alias="self_nulling")
    detectability_config: DetectabilityConfig | None = Field(
        default=None, alias="detectability"
    )
    clock_config: ClockConfig = Field(default_factory=ClockConfig, alias="clock")
    strike_reduction_config: StrikeReductionConfig | None = Field(
        default=None, alias="strike_reduction"
    )
    doa_recovery_config: DOARecoveryConfig | None = Field(
        default=None, alias="doa_recovery"
    )
    doa_uncertainty_config: DOAUncertaintyConfig | None = Field(
        default=None, alias="doa_uncertainty"
    )

    @model_validator(mode="after")
    def sync_attributes(self) -> "Config":
        """Ensure that attributes across different config sections are consistent."""
        # ETL sync
        if self.etl_config.sensor_data is None:
            self.etl_config.sensor_data = self.metadata_config.sensor_data
        if self.etl_config.turbine_data is None:
            self.etl_config.turbine_data = self.metadata_config.turbine_data
        if self.etl_config.source_pile is None:
            self.etl_config.source_pile = self.metadata_config.source_pile

        # Clock check sync: strikes, geometry and the table applied at ingest
        ck = self.clock_config
        if ck.strike_index is None:
            ck.strike_index = self.process_config.strike_config.strike_index
        if ck.strike_data is None:
            ck.strike_data = self.process_config.strike_config.strike_data
        if ck.inventory_dir is None:
            ck.inventory_dir = self.etl_config.inventory_dir
        if ck.sensor_data is None:
            ck.sensor_data = self.metadata_config.sensor_data
        if ck.turbine_data is None:
            ck.turbine_data = self.metadata_config.turbine_data
        if ck.source_pile is None:
            ck.source_pile = self.metadata_config.source_pile
        ck.clock_table = self.etl_config.clock_table

        # Processing sync
        if self.process_config.inventory_path is None:
            self.process_config.inventory_path = self.etl_config.inventory_dir
        if self.process_config.calibration_dir is None:
            self.process_config.calibration_dir = self.metadata_config.calibration_dir

        # Plotting sync
        if self.plotting_config.calibration_dir is None:
            self.plotting_config.calibration_dir = self.metadata_config.calibration_dir

        if self.plotting_config.experiment is not None:
            if self.plotting_config.experiment.bathy_data is None:
                self.plotting_config.experiment.bathy_data = (
                    self.etl_config.bathymetry.output_path
                )
            if self.plotting_config.experiment.sensor_data is None:
                self.plotting_config.experiment.sensor_data = (
                    self.metadata_config.sensor_data
                )
            if self.plotting_config.experiment.turbine_data is None:
                self.plotting_config.experiment.turbine_data = (
                    self.metadata_config.turbine_data
                )
            if self.plotting_config.experiment.active_turbine_name is None:
                self.plotting_config.experiment.active_turbine_name = (
                    self.metadata_config.source_pile
                )

        if self.plotting_config.whale_tracking is not None:
            if self.plotting_config.whale_tracking.whale_data is None:
                self.plotting_config.whale_tracking.whale_data = (
                    self.tdoa_config.localization_file
                )
            if self.plotting_config.whale_tracking.time_ranges is None:
                self.plotting_config.whale_tracking.time_ranges = (
                    self.process_config.time_ranges
                )

        if self.plotting_config.snr_timeline is not None:
            if self.plotting_config.snr_timeline.time_ranges is None:
                self.plotting_config.snr_timeline.time_ranges = (
                    self.process_config.time_ranges
                )

        if self.plotting_config.strike_reduction is not None:
            if self.plotting_config.strike_reduction.time_ranges is None:
                self.plotting_config.strike_reduction.time_ranges = (
                    self.process_config.time_ranges
                )

        if self.plotting_config.signal_template is not None:
            if self.plotting_config.signal_template.inventory_dir is None:
                self.plotting_config.signal_template.inventory_dir = (
                    self.etl_config.inventory_dir
                )

        if self.plotting_config.template_construction is not None:
            tc = self.plotting_config.template_construction
            # Sync paths
            if tc.strike_index_path is None:
                tc.strike_index_path = self.process_config.strike_config.strike_index
            if tc.strike_corr_path is None:
                tc.strike_corr_path = self.process_config.strike_config.strike_corr
            if tc.inventory_path is None:
                tc.inventory_path = (
                    self.process_config.inventory_path
                    / f"inventory_{tc.sensor_name}.csv"
                )
            # Sync timing parameters
            if tc.start_time is None:
                tc.start_time = self.process_config.start_time
            if tc.end_time is None:
                tc.end_time = self.process_config.end_time
            # Sync template parameters from process.template config
            if tc.buffer_start is None:
                tc.buffer_start = self.process_config.template_config.buffer_start
            if tc.buffer_end is None:
                tc.buffer_end = self.process_config.template_config.buffer_end
            if tc.window_size is None:
                tc.window_size = self.process_config.template_config.window_size
            if tc.taper_pc is None:
                tc.taper_pc = self.process_config.template_config.taper_pc
            if tc.dec_factor is None:
                tc.dec_factor = self.process_config.template_config.dec_factor
            if tc.filt_type is None:
                tc.filt_type = self.process_config.template_config.filt_type
            if tc.filt_freq is None:
                tc.filt_freq = self.process_config.template_config.filt_freq
            # Sync sensor-specific parameters (channel, ylim)
            for sensor in self.process_config.template_config.sensors:
                if sensor["name"] == tc.sensor_name:
                    if tc.channel is None:
                        tc.channel = sensor["channel"]
                    if tc.ylim is None:
                        tc.ylim = sensor.get("ylim")
                    break

        if self.plotting_config.denoising is not None:
            dn = self.plotting_config.denoising
            if dn.data_dir is None:
                dn.data_dir = self.process_config.denoise_config.denoised_data
            if dn.template_data is None:
                dn.template_data = (
                    self.process_config.whale_template_config.template_data
                )

        if self.plotting_config.correlation is not None:
            corr = self.plotting_config.correlation
            if corr.strike_window_size is None:
                corr.strike_window_size = (
                    self.process_config.template_config.window_size
                )

        if self.self_nulling_config is not None:
            sn = self.self_nulling_config
            dn = self.process_config.denoise_config
            if sn.data_dir is None:
                sn.data_dir = dn.denoised_data
            if sn.sensors is None:
                sn.sensors = [s["name"] for s in dn.sensors]
            if sn.hydrophone_channels is None:
                sn.hydrophone_channels = {s["name"]: s["channel"] for s in dn.sensors}
            if sn.whale_template_file is None:
                sn.whale_template_file = (
                    self.process_config.whale_template_config.template_data
                )
            if sn.annotations_file is None and self.evaluation_config is not None:
                sn.annotations_file = self.evaluation_config.annotations_file

        if self.strike_reduction_config is not None:
            sr = self.strike_reduction_config
            dn = self.process_config.denoise_config
            if sr.data_dir is None:
                sr.data_dir = dn.denoised_data
            if sr.sensors is None:
                sr.sensors = [s["name"] for s in dn.sensors]
            if sr.strike_index is None:
                sr.strike_index = self.process_config.strike_config.strike_index
            if sr.strike_data is None:
                sr.strike_data = self.process_config.strike_config.strike_data
            if sr.annotations_file is None and self.evaluation_config is not None:
                sr.annotations_file = self.evaluation_config.annotations_file
            # The strike-reduction figure reads this command's output
            if self.plotting_config.strike_reduction is not None:
                self.plotting_config.strike_reduction.strikes_file = sr.output_strikes
            # The whale-tracking figure shows the strike levels at one site
            if self.plotting_config.whale_tracking is not None:
                self.plotting_config.whale_tracking.strikes_file = sr.output_strikes

        if self.detectability_config is not None:
            dc = self.detectability_config
            dn = self.process_config.denoise_config
            if dc.data_dir is None:
                dc.data_dir = dn.denoised_data
            if dc.sensors is None:
                dc.sensors = [s["name"] for s in dn.sensors]
            if dc.annotations_file is None and self.evaluation_config is not None:
                dc.annotations_file = self.evaluation_config.annotations_file

            # The pipeline detector is the same blind CFAR detector as Q1
            wd = self.process_config.whale_detection_config
            if wd is not None:
                for key in (
                    "band_hz",
                    "filter_order",
                    "bin_s",
                    "chunk_s",
                    "pad_s",
                    "noise_window_s",
                    "noise_step_s",
                    "ini_s",
                    "merge_fraction",
                ):
                    if getattr(wd, key) is None:
                        setattr(wd, key, getattr(dc, key))

        if self.doa_recovery_config is not None:
            dr = self.doa_recovery_config
            if dr.localization_file is None:
                dr.localization_file = self.tdoa_config.localization_file
            if dr.sensors is None:
                dr.sensors = [
                    s["name"] for s in self.process_config.denoise_config.sensors
                ]
            if self.detectability_config is not None:
                dc = self.detectability_config
                if dr.calls_file is None:
                    dr.calls_file = dc.output_calls
                if dr.envelope_dir is None:
                    dr.envelope_dir = dc.envelope_dir
                if dr.fa_rate_per_hour is None:
                    dr.fa_rate_per_hour = dc.operating_fa_per_hour
                if dr.match_tolerance_s is None:
                    dr.match_tolerance_s = dc.match_tolerance_s
            # The whale-tracking figure reads this command's output
            if self.plotting_config.whale_tracking is not None:
                self.plotting_config.whale_tracking.recovery_data = dr.output_file

        if self.doa_uncertainty_config is not None:
            du = self.doa_uncertainty_config
            tc = self.tdoa_config
            if du.localization_file is None:
                du.localization_file = tc.localization_file
            if du.recovery_file is None and self.doa_recovery_config is not None:
                du.recovery_file = self.doa_recovery_config.output_file
            for key, src in (
                ("pc_data_path", "pc_data_path"),
                ("template_duration_s", "template_duration_s"),
                ("f_low_hz", "f_low_hz"),
                ("f_high_hz", "f_high_hz"),
                ("filt_type", "filt_type"),
                ("filt_freq", "filt_freq"),
                ("snr_window_s", "snr_window_s"),
            ):
                if getattr(du, key) is None:
                    setattr(du, key, getattr(tc, src))
            if du.channels.get("denoised") != tc.channel:
                raise ValueError(
                    "[doa_uncertainty].channels.denoised must equal [tdoa].channel"
                )
            if self.plotting_config.doa_uncertainty is not None:
                self.plotting_config.doa_uncertainty.calls_file = du.output_calls

        return self


def run_workflow(
    command: Literal[
        "run",
        "etl",
        "inventory",
        "process",
        "localize",
        "plot",
        "detect",
        "evaluate",
        "selfnull",
        "detectability",
        "clock",
        "reduction",
        "recovery",
        "uncertainty",
    ],
    config_path: Path,
    show: bool = False,
    inject: bool = False,
    update: bool = False,
    apply_only: bool = False,
) -> Config:
    """Run the ETL workflow with the given config file.

    Args:
        command: The workflow command to execute. 'run' executes both ETL and
            processing steps, 'etl' executes only the ETL step, 'process'
            executes only the processing step, 'localize' executes only
            the TDOA estimation step, 'plot' generates the figures, 'detect'
            runs only the whale call detection step, 'evaluate' estimates
            the SNR and timing uncertainty of the annotated calls, 'selfnull' estimates
            self-nulling of the whale calls by denoising, and 'detectability'
            compares detection probability before and after denoising at a
            fixed false-alarm probability. 'inventory' rebuilds the raw-data
            inventories, applies the clock table and brings the annotations
            to the same time base; 'clock' measures the recorders' clock
            offsets from the pile-driving strikes; 'reduction' measures the
            reduction of each pile-driving strike by denoising; 'recovery'
            marks the localized calls whose DOA depends on denoising;
            'uncertainty' compares the DOA uncertainty of the localized calls
            on the original and denoised channels.
        config_path: Path to the TOML configuration file.
        show: Display generated figures.
        inject: With 'selfnull', also run the injection test.
        update: With 'clock', write the implied corrections to the clock table.
        apply_only: With 'inventory', apply the clock table to the existing
            inventories instead of rebuilding them from the raw data.

    Returns:
        The loaded ConfigModel instance.
    """

    COMMAND_REGISTRY = {
        "run": lambda config: (
            run_etl(config.etl_config),
            process_data(config.process_config),
            localize_farfield(config.tdoa_config),
        ),
        "etl": lambda config: run_etl(config.etl_config),
        "inventory": lambda config: run_inventory(
            config.etl_config, build=not apply_only
        ),
        "clock": lambda config: run_clock_check(config.clock_config, update=update),
        "reduction": lambda config: run_strike_reduction(
            config.strike_reduction_config,
            config.process_config.start_time,
            config.process_config.time_ranges,
        ),
        "uncertainty": lambda config: run_doa_uncertainty(
            config.doa_uncertainty_config
        ),
        "recovery": lambda config: run_doa_recovery(
            config.doa_recovery_config, config.process_config.time_ranges
        ),
        "process": lambda config: process_data(config.process_config),
        "localize": lambda config: localize_farfield(config.tdoa_config),
        "plot": lambda config: make_figures(config.plotting_config, show=show),
        "detect": lambda config: detect_whale_calls(
            config.process_config.whale_detection_config,
            config.process_config.denoise_config.denoised_data,
        ),
        "evaluate": lambda config: run_evaluation(
            config.evaluation_config,
            config.process_config.time_ranges,
        ),
        "selfnull": lambda config: run_self_nulling(
            config.self_nulling_config, config.process_config
        ),
        "detectability": lambda config: run_detectability(
            config.detectability_config, config.process_config.time_ranges
        ),
    }

    with open(config_path, "rb") as f:
        config = Config(**tomllib.load(f))

    if command not in COMMAND_REGISTRY:
        raise ValueError(f"Invalid command: {command}")

    if command == "selfnull" and config.self_nulling_config is None:
        raise ValueError("'selfnull' requires [self_nulling] in config.toml")
    if command == "detectability" and config.detectability_config is None:
        raise ValueError("'detectability' requires [detectability] in config.toml")
    if command == "reduction" and config.strike_reduction_config is None:
        raise ValueError("'reduction' requires [strike_reduction] in config.toml")
    if command == "recovery" and config.doa_recovery_config is None:
        raise ValueError("'recovery' requires [doa_recovery] in config.toml")
    if command == "uncertainty" and config.doa_uncertainty_config is None:
        raise ValueError("'uncertainty' requires [doa_uncertainty] in config.toml")
    if inject and command != "selfnull":
        raise ValueError("--inject is only valid with the 'selfnull' command")
    if update and command != "clock":
        raise ValueError("--update is only valid with the 'clock' command")
    if apply_only and command != "inventory":
        raise ValueError("--apply-only is only valid with the 'inventory' command")

    COMMAND_REGISTRY[command](config)

    if inject:
        run_injection_test(config.self_nulling_config, config.process_config)

    return config


def main() -> None:
    """Entry point for the workflow command-line tool."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=[
            "run",
            "etl",
            "inventory",
            "process",
            "localize",
            "plot",
            "detect",
            "evaluate",
            "selfnull",
            "detectability",
            "clock",
            "reduction",
            "recovery",
            "uncertainty",
        ],
        help=(
            "The workflow command to execute. 'run' executes both ETL and "
            "processing steps, 'etl' executes only the ETL step, 'process' "
            "executes only the processing step, 'localize' executes only "
            "the TDOA estimation step, 'plot' generates the figures, "
            "'detect' runs the blind whale call detector on the denoised "
            "channel, 'evaluate' estimates the SNR and "
            "timing uncertainty of the annotated calls, 'selfnull' estimates "
            "self-nulling, "
            "'detectability' compares detection before and after denoising, "
            "'inventory' rebuilds the inventories and applies the clock table "
            "to them and to the annotations, 'clock' measures the "
            "recorders' clock offsets from the pile-driving strikes, "
            "'reduction' measures the reduction of each pile-driving strike "
            "by denoising, 'recovery' marks the localized calls whose DOA "
            "depends on denoising, and 'uncertainty' compares their DOA "
            "uncertainty on the original and denoised channels."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path.cwd() / "config" / "config.toml",
        help=(
            "Path to the configuration file (TOML format). Default is "
            "'./config/config.toml'."
        ),
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Whether to display the generated figures after saving.",
    )
    parser.add_argument(
        "--inject",
        action="store_true",
        help=(
            "When used with 'selfnull', also run the injection test configured "
            "in [self_nulling.injection]."
        ),
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="With 'clock', write the implied corrections to the clock table.",
    )
    parser.add_argument(
        "--apply-only",
        action="store_true",
        help=(
            "With 'inventory', apply the clock table to the existing "
            "inventories instead of rebuilding them from the raw data."
        ),
    )
    args = parser.parse_args()
    run_workflow(
        args.command,
        args.config,
        show=args.show,
        inject=args.inject,
        update=args.update,
        apply_only=args.apply_only,
    )


if __name__ == "__main__":
    main()
