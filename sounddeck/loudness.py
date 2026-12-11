"""Bounded-memory, gated weighted RMS for matching clip playback levels.

This deliberately reports dBFS weighted RMS, not standardized LUFS. A second
order 80 Hz high-pass and a +4 dB shelf above 1.5 kHz approximate the relative
importance of voice frequencies. Four overlapping 100 ms energy blocks form
400 ms windows; absolute and relative gates keep pauses out of the estimate.
The same gain is applied to every channel and sample: stereo balance and the
clip's dynamics are preserved.
"""

from __future__ import annotations

from functools import lru_cache
import math

import numpy as np
from scipy.signal import butter, sosfilt


TARGET_DB = -20.0
MAX_BOOST_DB = 12.0
SILENCE_GATE_DB = -50.0
PEAK_CEILING = 0.98


@lru_cache(maxsize=32)
def _weighting_filter(sample_rate: int) -> np.ndarray:
    # A smooth shelf boosts the upper speech band without the steep roll-offs
    # of a voice-only band-pass. Coefficients are the normalized biquad form.
    amplitude = 10.0 ** (4.0 / 40.0)
    angle = 2.0 * np.pi * 1_500.0 / sample_rate
    cosine, sine = np.cos(angle), np.sin(angle)
    beta = sine * math.sqrt(2.0 * amplitude)
    numerator = amplitude * np.array([
        amplitude + 1.0 + (amplitude - 1.0) * cosine + beta,
        -2.0 * (amplitude - 1.0 + (amplitude + 1.0) * cosine),
        amplitude + 1.0 + (amplitude - 1.0) * cosine - beta,
    ])
    denominator = np.array([
        amplitude + 1.0 - (amplitude - 1.0) * cosine + beta,
        2.0 * (amplitude - 1.0 - (amplitude + 1.0) * cosine),
        amplitude + 1.0 - (amplitude - 1.0) * cosine - beta,
    ])
    shelf = np.concatenate((numerator / denominator[0], denominator / denominator[0]))
    highpass = butter(2, 80.0, btype="highpass", fs=sample_rate, output="sos")
    return np.vstack((highpass, shelf))


def _window_powers(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, float, float]:
    """Return overlapping window powers, whole-clip power and absolute peak.

    Filtering and squaring use chunks of at most 1.6 seconds. At 192 kHz stereo,
    each float64 working array occupies less than 5 MiB. The small hop-energy
    arrays retain no audio samples. Channel energy is averaged instead of
    summing waveforms, so opposite-phase stereo channels cannot cancel.
    """
    hop = max(1, round(sample_rate * 0.1))
    chunk_frames = hop * 16
    coefficients = _weighting_filter(sample_rate)
    state = np.zeros((len(coefficients), 2, audio.shape[1]), dtype=np.float64)
    energies: list[float] = []
    counts: list[int] = []
    peak = 0.0
    for start in range(0, len(audio), chunk_frames):
        chunk = audio[start:start + chunk_frames]
        peak = max(peak, float(np.max(np.abs(chunk))))
        weighted, state = sosfilt(coefficients, chunk, axis=0, zi=state)
        np.square(weighted, out=weighted)
        # Mean channel energy links the channels without changing their gains.
        frame_power = weighted.mean(axis=1)
        full_hops = len(frame_power) // hop
        if full_hops:
            energies.extend(frame_power[:full_hops * hop].reshape(full_hops, hop).sum(axis=1))
            counts.extend([hop] * full_hops)
        if full_hops * hop < len(frame_power):
            tail = frame_power[full_hops * hop:]
            energies.append(float(tail.sum()))
            counts.append(len(tail))
    energy = np.asarray(energies, dtype=np.float64)
    count = np.asarray(counts, dtype=np.float64)
    whole_power = float(energy.sum() / count.sum())
    if len(audio) < hop * 4:
        # A short sound cannot fill a 400 ms window. Analyze its actual length,
        # with no zero padding or division by an assumed longer duration.
        return np.array([whole_power]), whole_power, peak
    weights = np.ones(4, dtype=np.float64)
    powers = np.convolve(energy, weights, mode="valid") / np.convolve(count, weights, mode="valid")
    return powers, whole_power, peak


def _gated_power(powers: np.ndarray) -> float:
    absolute = powers[powers >= 10.0 ** (SILENCE_GATE_DB / 10.0)]
    if not len(absolute):
        return 0.0
    preliminary = float(absolute.mean())
    gated = absolute[absolute >= preliminary * 0.1]
    return float(gated.mean()) if len(gated) else 0.0


def estimate_loudness_db(audio: np.ndarray, sample_rate: int) -> float:
    """Estimate gated weighted RMS in dBFS, or -inf below the silence gate.

    The caller supplies a finite, nonempty frame-major mono/stereo buffer and a
    valid sample rate, as already enforced by ``process_audio``.
    """
    powers, _, _ = _window_powers(audio, sample_rate)
    power = _gated_power(powers)
    return 10.0 * math.log10(power) if power > 0.0 else -math.inf


def normalization_gain_db(audio: np.ndarray, sample_rate: int) -> float:
    """Choose a fixed gain, with a 12 dB boost cap and 0.98 peak ceiling.

    Below-gate content receives no boost. A high transient may keep a clip
    quieter than the target; preserving that transient takes priority over
    flattening dynamics. Manual gain is applied afterwards by the effect
    renderer, which retains its existing final peak protection.
    """
    powers, _, peak = _window_powers(audio, sample_rate)
    power = _gated_power(powers)
    if power <= 0.0 or peak <= 0.0:
        return 0.0
    measured_db = 10.0 * math.log10(power)
    correction = min(MAX_BOOST_DB, TARGET_DB - measured_db)
    peak_correction = 20.0 * math.log10(PEAK_CEILING / peak)
    return min(correction, peak_correction)
