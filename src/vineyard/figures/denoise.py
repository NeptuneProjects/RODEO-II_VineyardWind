"""Plot denoising results for acoustic signals."""

from collections.abc import Sequence
from pathlib import Path

import h5py
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.signal import ShortTimeFFT, get_window, hilbert
from tritonoa.data.reader import read_hdf5, read_hdf5_group
from tritonoa.data.stream import DataStream

from vineyard.figures import add_panel_label
from vineyard.figures.common import DENOISED_COLOR, ORIGINAL_COLOR, THRESHOLD_COLOR


def load_plotting_data(
    data_dir: Path,
    sensor: str,
    template_data: Path,
    time_start: np.datetime64,
    time_end: np.datetime64,
    filt_type: str | None = None,
    filt_freq: Sequence[float] | float | None = None,
) -> tuple[DataStream, DataStream]:
    with h5py.File(template_data, "r") as f:
        whale_ds = read_hdf5_group(f[sensor]["type2"])

    ds = (
        read_hdf5(data_dir / f"{sensor}_pc.h5")
        .trim(time_start, time_end)
        .filter(filt_type, filt_freq)
        if filt_type and filt_freq
        else read_hdf5(data_dir / f"{sensor}_pc.h5").trim(time_start, time_end)
    )
    return ds, whale_ds


def plot_denoising(
    data_dir: Path,
    sensor: str,
    template_data: Path,
    time_start: np.datetime64,
    time_end: np.datetime64,
    freq_time_start: np.datetime64,
    freq_time_end: np.datetime64,
    filt_type: str | None = None,
    filt_freq: Sequence[float] | float | None = None,
    window: str = "hann",
    nperseg: int = 16384,
    hop: int = 8192,
    flim: list[float] | None = None,
    detector_summary_file: Path | None = None,
    detector_config_file: Path | None = None,
    fa_rate_per_hour: float = 20.0,
) -> plt.Figure:

    if not flim:
        flim = [15, 50]

    ds, whale_ds = load_plotting_data(
        data_dir,
        sensor,
        template_data,
        time_start,
        time_end,
        filt_type=filt_type,
        filt_freq=filt_freq,
    )

    detector = None
    if detector_summary_file is not None and detector_config_file is not None:
        template = whale_ds.data[0]
        detector = _cfar_overlay(
            sensor,
            detector_summary_file,
            detector_config_file,
            fa_rate_per_hour,
            float(np.sum(np.abs(template) ** 2)),
            time_start,
            time_end,
        )

    # Create main figure with two subfigures side-by-side
    fig = plt.figure(figsize=(10, 6))
    subfigs = fig.subfigures(nrows=1, ncols=2, wspace=-0.12)

    # Plot into each subfigure
    plot_denoising_time(
        ds,
        whale_ds,
        subfig=subfigs[0],
        freq_time_start=freq_time_start,
        freq_time_end=freq_time_end,
        detector=detector,
    )
    plot_denoising_freq(
        ds.trim(freq_time_start, freq_time_end),
        window=window,
        nperseg=nperseg,
        hop=hop,
        flim=flim,
        subfig=subfigs[1],
    )

    return fig


def _cfar_overlay(
    sensor: str,
    summary_file: Path,
    config_file: Path,
    fa_rate_per_hour: float,
    template_energy: float,
    time_start: np.datetime64,
    time_end: np.datetime64,
) -> dict[str, dict]:
    """Blind CFAR detector on both matched-filter channels over a time window.

    Uses the whole-record envelope cached by the detectability analysis (so the
    running-median noise level has its full context at the window edges) and
    the offsets that give fa_rate_per_hour during pile driving. Envelope and
    threshold are divided by the template energy, as in the plotted panels.
    """
    # imported here: vineyard.detectability imports vineyard.process, which
    # imports this package
    from vineyard.detectability import detect, noise_level
    from vineyard.figures.detectability import _detector_config

    cfg = _detector_config(config_file)
    z = np.load(cfg.envelope_dir / f"{sensor}_envelope_full.npz")
    t0 = np.datetime64(str(z["t_start"]), "us")
    bin_s = float(z["bin_s"])
    summary = pl.read_csv(summary_file).filter(
        (pl.col("sensor") == sensor) & (pl.col("target_fa_per_hour") == fa_rate_per_hour)
    )
    n = len(z["denoised"])
    t = t0 + (np.arange(n) * bin_s * 1e6).astype(np.int64).astype("timedelta64[us]")
    win = (t >= np.datetime64(time_start, "us")) & (t <= np.datetime64(time_end, "us"))
    out = {}
    for ch in ("original", "denoised"):
        delta = summary.filter(pl.col("channel") == ch)["delta_db"][0]
        env = z[ch]
        level = noise_level(env, bin_s, cfg)
        peaks = detect(env, level, delta, bin_s, cfg)
        peaks = peaks[win[peaks]]
        out[ch] = {
            "time": t[win],
            "envelope": env[win] / template_energy,
            "threshold": level[win] * 10 ** (delta / 20) / template_energy,
            "det_time": t[peaks],
            "det_value": env[peaks] / template_energy,
            "delta_db": delta,
            "fa_rate_per_hour": fa_rate_per_hour,
        }
    return out


def plot_denoising_freq(
    ds: DataStream,
    window: str = "hann",
    nperseg: int = 16384,
    hop: int = 8192,
    flim: list[float] | None = None,
    subfig: plt.Figure | None = None,
) -> plt.Figure:
    if not flim:
        flim = [15, 50]

    fs = ds.stats.sampling_rate
    STFT = ShortTimeFFT(
        fs=fs, hop=hop, mfft=nperseg, win=get_window(window, nperseg), scale_to="psd"
    )
    freq = STFT.f
    df = freq[1] - freq[0]

    Zxx_orig = STFT.spectrogram(ds.data[0])
    Zxx_orig[Zxx_orig == 0] = 1e-12
    Zxx_orig_db = 10 * np.log10(Zxx_orig)

    Zxx_filt = STFT.spectrogram(ds.data[1])
    Zxx_filt[Zxx_filt == 0] = 1e-12

    Zxx_filt_db = 10 * np.log10(Zxx_filt)
    Zxx_diff_db = Zxx_filt_db - Zxx_orig_db

    if flim is not None:
        fmin, fmax = flim
        Zxx_orig_db = Zxx_orig_db[(freq >= fmin - df) & (freq <= fmax + df), :]
        Zxx_filt_db = Zxx_filt_db[(freq >= fmin - df) & (freq <= fmax + df), :]
        Zxx_diff_db = Zxx_diff_db[(freq >= fmin - df) & (freq <= fmax + df), :]
        freq = freq[(freq >= fmin - df) & (freq <= fmax + df)]

    time = STFT.t(ds.num_samples)
    time_string = ds.stats.time_init + time.astype("timedelta64[s]")
    time_mpl = mdates.date2num(time_string.astype("datetime64[ms]").astype(object))

    plotting_data = [
        {
            "data": Zxx_orig_db,
            "title": "Original signal",
            "vmin": 60,
            "vmax": 120,
            "cmap": "inferno",
            "cblabel": "PSD (dB re 1 μPa²/Hz)",
        },
        {
            "data": Zxx_filt_db,
            "title": "Denoised signal",
            "vmin": 60,
            "vmax": 120,
            "cmap": "inferno",
            "cblabel": "PSD (dB re 1 μPa²/Hz)",
        },
        {
            "data": Zxx_diff_db,
            "title": "Difference (Denoised - Original)",
            "vmin": -30,
            "vmax": 30,
            "cmap": "bwr",
            "cblabel": "PSD Difference (dB re 1 μPa²/Hz)",
        },
    ]

    # Create subplots within subfigure if provided, otherwise create new figure
    if subfig is not None:
        axes = subfig.subplots(nrows=3)
        fig = subfig.figure
    else:
        fig, axes = plt.subplots(nrows=3, figsize=(8, 8))

    last_row = len(plotting_data) - 1
    extent = [time_mpl[0], time_mpl[-1], freq[0], freq[-1]]

    for i, (ax, plot_data) in enumerate(zip(axes, plotting_data)):
        im = ax.imshow(
            plot_data["data"],
            aspect="auto",
            origin="lower",
            extent=extent,
            vmin=plot_data["vmin"],
            vmax=plot_data["vmax"],
            cmap=plot_data["cmap"],
            interpolation="none",
        )
        locator = mdates.AutoDateLocator()
        formatter = mdates.ConciseDateFormatter(
            locator, offset_formats=["%Y-%b-%d"] * 6
        )
        ax.xaxis.set_major_formatter(formatter)
        ax.xaxis.set_major_locator(locator)
        ax.set_ylim(flim)
        ax.set_title(plot_data["title"])

        if i != last_row:
            ax.set_xticklabels([])

        if i == last_row:
            ax.set_xlabel("Time (UTC)")
            ax.set_ylabel("Frequency (Hz)")

        add_panel_label(ax, label=chr(101 + i))

        # Add colorbar to the right of each subplot
        if subfig is not None:
            # For subfigures, use subfig.colorbar with axes positioning
            cax = subfig.add_axes(
                [0.92, ax.get_position().y0, 0.02, ax.get_position().height]
            )
            cbar = subfig.colorbar(im, cax=cax)
        else:
            # For standalone figures
            cax = fig.add_axes(
                [0.92, ax.get_position().y0, 0.02, ax.get_position().height]
            )
            cbar = fig.colorbar(im, cax=cax)
        cbar.set_label(plot_data["cblabel"], rotation=270, labelpad=10)

    return fig


def plot_denoising_time(
    signal_ds: DataStream,
    template_ds: DataStream,
    subfig: plt.Figure | None = None,
    freq_time_start: np.datetime64 | None = None,
    freq_time_end: np.datetime64 | None = None,
    detector: dict[str, dict] | None = None,
) -> plt.Figure:
    """Waveforms (a, b) and matched-filter envelopes (c, d) with the blind CFAR
    detector's threshold and detections."""
    time = signal_ds.time_vector
    template = template_ds.data[0]
    template_energy = np.sum(np.abs(template) ** 2)

    plotting_data = [
        {
            "data": signal_ds.data[0],
            "ylabel": "Amplitude (μPa)",
            "ylim": (-5e7, 5e7),
            "title": "Original signal",
            "color": ORIGINAL_COLOR,
        },
        {
            "data": signal_ds.data[1],
            "ylabel": "Amplitude (μPa)",
            "ylim": (-5e7, 5e7),
            "title": "Denoised signal",
            "color": DENOISED_COLOR,
        },
        {
            "data": np.abs(hilbert(signal_ds.data[3] / template_energy)),
            "ylabel": "Normalized correlation",
            "ylim": (0, 2.1),
            "title": "Matched filter output with original signal",
            "color": ORIGINAL_COLOR,
            "channel": "original",
        },
        {
            "data": np.abs(hilbert(signal_ds.data[5] / template_energy)),
            "ylabel": "Normalized correlation",
            "ylim": (0, 2.1),
            "title": "Matched filter output with denoised signal",
            "color": DENOISED_COLOR,
            "channel": "denoised",
        },
    ]

    # Create subplots within subfigure if provided, otherwise create new figure
    if subfig is not None:
        axes = subfig.subplots(nrows=4, gridspec_kw={"hspace": 0.25})
        fig = subfig.figure
    else:
        fig, axes = plt.subplots(nrows=4, figsize=(8, 8))

    last_row = len(plotting_data) - 1

    for i, (ax, plot_data) in enumerate(zip(axes, plotting_data)):
        if detector is not None and "channel" in plot_data:
            d = detector[plot_data["channel"]]
            ax.plot(d["time"], d["envelope"], color=plot_data["color"], lw=0.6)
        else:
            ax.plot(time, plot_data["data"], color=plot_data["color"])
        if freq_time_start and freq_time_end:
            ax.axvspan(
                freq_time_start.astype("datetime64[ms]").astype(object),
                freq_time_end.astype("datetime64[ms]").astype(object),
                facecolor="gray",
                edgecolor="none",
                alpha=0.25,
            )
        ax.set_xlim(time[0], time[-1])
        ax.set_ylabel(plot_data.get("ylabel", None))
        ax.set_ylim(plot_data.get("ylim", None))
        ax.set_title(plot_data.get("title", None), y=0.97)
        ax.grid()

        # Use ConciseDateFormatter for automatic date/time display
        locator = mdates.AutoDateLocator()
        formatter = mdates.ConciseDateFormatter(
            locator, offset_formats=["%Y-%b-%d"] * 6
        )
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)

        if i != last_row:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Time (UTC)")

        if detector is not None and "channel" in plot_data:
            d = detector[plot_data["channel"]]
            ax.plot(
                d["time"],
                d["threshold"],
                color=THRESHOLD_COLOR,
                linestyle="--",
                label=f"Detection threshold ({d['fa_rate_per_hour']:g} false alarms/h)",
            )
            ax.plot(
                d["det_time"],
                d["det_value"],
                "x",
                color=THRESHOLD_COLOR,
                label="Detections",
            )
            top = 1.08 * max(d["threshold"].max(), d["envelope"].max())
            ax.set_ylim(0, max(top, plot_data["ylim"][1]))
            if i == last_row:
                ax.legend(
                    loc="upper left",
                    bbox_to_anchor=(0.06, 1.0),
                    framealpha=1.0,
                    borderpad=0.2,
                )

        add_panel_label(ax, label=chr(97 + i))

    return fig
