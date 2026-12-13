"""Blind CFAR detector of fin whale calls in the matched-filter output.

Shared by the processing pipeline (process.detect_whale_calls) and the
detectability comparison (detectability.py). The detector knows nothing about
when calls occur; its only prior information is the expected inter-call
interval, which sets the minimum separation of detections.

    1. Envelope: the matched-filter output is band-passed zero-phase and its
       Hilbert envelope is reduced to its maximum in bins of bin_s.
    2. Noise level: running median of the envelope over +/- noise_window_s,
       after reducing the envelope to its maximum over noise_step_s. The window
       spans many strikes and calls, and calls fill a small part of it, so the
       median follows the strike noise and not the calls.
    3. Threshold: noise level x 10^(delta_db / 20), one offset per site.
    4. Detections: envelope peaks above the threshold that are at least
       min_separation_s apart (the larger is kept).

This module imports nothing else from vineyard, so any module can use it.
"""

import h5py
import numpy as np
import pandas as pd
from scipy.fft import next_fast_len
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt


def envelope(x: np.ndarray) -> np.ndarray:
    """Hilbert envelope along the last axis."""
    n = x.shape[-1]
    return np.abs(hilbert(x, N=next_fast_len(n), axis=-1)[..., :n])


def bandpass_sos(band_hz: tuple[float, float], order: int, fs: float) -> np.ndarray:
    """Butterworth band-pass in second-order sections (applied zero-phase)."""
    return butter(order, band_hz, btype="bandpass", fs=fs, output="sos")


def binned_envelope(
    data: h5py.Dataset,
    channel: int,
    i0: int,
    i1: int,
    fs: float,
    sos: np.ndarray,
    bin_s: float,
    chunk_s: float,
    pad_s: float,
) -> np.ndarray:
    """Maximum of the zero-phase band-passed envelope in bins of bin_s.

    Reads samples [i0, i1) of one channel in chunks of chunk_s, each with
    pad_s of extra data on both sides to absorb the filter's edge effects. The
    caller must leave pad_s of data before i0 and after i1.
    """
    pad = round(pad_s * fs)
    n_bins = int((i1 - i0) / fs / bin_s)
    edges = np.round(np.arange(n_bins) * bin_s * fs).astype(int)
    step = round(chunk_s * fs)
    env = np.empty(i1 - i0)
    for a in range(i0, i1, step):
        b = min(a + step, i1)
        x = data[channel, a - pad : b + pad]
        env[a - i0 : b - i0] = envelope(sosfiltfilt(sos, x))[pad : pad + b - a]
    return np.maximum.reduceat(env, edges)


def noise_level(
    env: np.ndarray, bin_s: float, noise_window_s: float, noise_step_s: float
) -> np.ndarray:
    """Running median of the binned envelope over +/- noise_window_s.

    The envelope is first reduced to its maximum over noise_step_s, so the
    median is of short-window peaks (strikes, calls and ambient noise). The
    result is on the bin grid of env.
    """
    k = max(1, round(noise_step_s / bin_s))
    n = len(env) // k * k
    coarse = env[:n].reshape(-1, k).max(axis=1)
    width = 2 * round(noise_window_s / noise_step_s) + 1
    med = (
        pd.Series(coarse)
        .rolling(width, center=True, min_periods=width // 4)
        .median()
        .bfill()
        .ffill()
        .to_numpy()
    )
    level = np.repeat(med, k)
    return np.concatenate([level, np.full(len(env) - n, level[-1])])


def detect(
    env: np.ndarray,
    level: np.ndarray,
    delta_db: float,
    bin_s: float,
    min_separation_s: float,
) -> np.ndarray:
    """Bin indices of envelope peaks above level x 10^(delta_db/20).

    Peaks closer than min_separation_s are merged, keeping the largest.
    """
    distance = max(1, round(min_separation_s / bin_s))
    return find_peaks(env, height=level * 10 ** (delta_db / 20), distance=distance)[0]
