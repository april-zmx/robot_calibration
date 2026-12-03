"""Numerical differentiation utilities."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def central_difference(time: ArrayLike, signal: ArrayLike) -> NDArray[np.float64]:
    """Estimate time derivative using central differences."""

    t = np.asarray(time, dtype=float)
    y = np.asarray(signal, dtype=float)
    if t.ndim != 1:
        raise ValueError("time must be a 1D array")
    if y.ndim == 1:
        y = y[:, None]
    if y.ndim != 2:
        raise ValueError("signal must be a 1D or 2D array")
    if y.shape[0] != t.shape[0]:
        raise ValueError("signal must have one row per timestamp")
    if t.shape[0] < 3:
        raise ValueError("at least three samples are required")
    if not np.all(np.diff(t) > 0.0):
        raise ValueError("time must be strictly increasing")

    derivative = np.empty_like(y)
    derivative[1:-1] = (y[2:] - y[:-2]) / (t[2:, None] - t[:-2, None])
    derivative[0] = (y[1] - y[0]) / (t[1] - t[0])
    derivative[-1] = (y[-1] - y[-2]) / (t[-1] - t[-2])
    return derivative


def fourier_frequency_derivative(
    time: ArrayLike,
    signal: ArrayLike,
    *,
    max_freq_hz: float | None = None,
) -> NDArray[np.float64]:
    """Estimate smooth time derivative via zero-phase spectral differentiation.

    Best suited for uniform or nearly uniform periodic signals; removes trend
    linearly before differentiation and adds constant slope back afterward to
    reduce boundary wrap-around ringing.
    """

    t = np.asarray(time, dtype=float)
    y = np.asarray(signal, dtype=float)
    if t.ndim != 1:
        raise ValueError("time must be a 1D array")
    if y.ndim == 1:
        y = y[:, None]
    if y.ndim != 2 or y.shape[0] != t.shape[0]:
        raise ValueError("signal must have one row per timestamp")
    if t.shape[0] < 4:
        raise ValueError("at least four samples are required")
    dt = float(np.median(np.diff(t)))
    if dt <= 0.0:
        raise ValueError("time must be strictly increasing")
    if max_freq_hz is not None and max_freq_hz <= 0.0:
        raise ValueError("max_freq_hz must be positive")

    n = t.shape[0]
    span = float(t[-1] - t[0])
    slope = (y[-1:] - y[:1]) / span
    t_rel = (t - t[0])[:, None]
    y_detrend = y - (y[:1] + slope * t_rel)
    # Odd reflection across both endpoints guarantees C^1 continuity at boundaries
    # even for arbitrary non-periodic finite excitation crops.
    y_ext = np.concatenate([y_detrend, -y_detrend[-2:0:-1]], axis=0)

    freqs = np.fft.rfftfreq(y_ext.shape[0], d=dt)
    spectrum = np.fft.rfft(y_ext, axis=0)
    multiplier = 1j * 2.0 * np.pi * freqs[:, None]
    if max_freq_hz is not None:
        multiplier = np.where(freqs[:, None] <= float(max_freq_hz), multiplier, 0.0)
    deriv_ext = np.fft.irfft(spectrum * multiplier, n=y_ext.shape[0], axis=0)
    return deriv_ext[:n] + slope
