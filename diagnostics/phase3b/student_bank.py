"""Complementary, odd-length, Hamming-window FIR coefficients."""

import numpy as np

def _windowed_lowpass(length: int, cutoff_hz: float, sample_rate_hz: float) -> np.ndarray:
    nyquist_hz = 0.5 * sample_rate_hz
    if not (0.0 < cutoff_hz < nyquist_hz):
        raise ValueError(
            f"cutoff_hz ({cutoff_hz}) must be strictly between 0 and Nyquist ({nyquist_hz})."
        )

    center = (length - 1) // 2
    k = np.arange(length, dtype=np.float64) - center

    norm_cutoff = 2.0 * cutoff_hz / sample_rate_hz
    ideal_lp = norm_cutoff * np.sinc(norm_cutoff * k)

    window = np.hamming(length)
    prototype = ideal_lp * window

    dc_gain = np.sum(prototype)
    if np.isclose(dc_gain, 0.0):
        raise ValueError("Prototype DC gain is zero; cannot normalize.")
    return prototype / dc_gain


def design(length, sample_rate_hz, low_boundary_hz, high_boundary_hz):
    """Return aligned causal low-, band-, and high-pass tap arrays."""
    if not isinstance(length, (int, np.integer)) or isinstance(length, bool):
        raise TypeError("length must be an integer.")
    if length < 1 or length % 2 == 0:
        raise ValueError("length must be a positive odd integer.")
    if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be finite and positive.")
    if not (0.0 < low_boundary_hz < high_boundary_hz < 0.5 * sample_rate_hz):
        raise ValueError(
            "Require 0 < low_boundary_hz < high_boundary_hz < sample_rate_hz / 2."
        )

    lp_low = _windowed_lowpass(length, low_boundary_hz, sample_rate_hz)
    lp_high = _windowed_lowpass(length, high_boundary_hz, sample_rate_hz)

    center = (length - 1) // 2
    impulse = np.zeros(length, dtype=np.float64)
    impulse[center] = 1.0

    low = lp_low
    mid = lp_high - lp_low
    high = impulse - lp_high

    return low, mid, high
