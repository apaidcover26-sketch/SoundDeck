"""Hard chromatic pitch correction for one voice, using bounded TD-PSOLA.

An FFT normalized autocorrelation estimates fundamental frequency every 8 ms.
Voiced periods are copied onto pitch marks at the nearest equal-tempered note,
with no glide between notes. Pitch-synchronous overlap/add keeps duration and
the voice's spectral envelope; the same marks process both stereo channels.
Unvoiced consonants and silence pass through. This is a monophonic processor:
chords, overlapping voices and very noisy speech cannot be corrected reliably.

Only a two-second working block is allocated even for long offline clips. The
realtime flag shares the same algorithm so live and exported notes agree.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.ndimage import median_filter
from scipy.signal import resample_poly


_MIN_HZ = 55.0
_MAX_HZ = 1_100.0
_HOP_SECONDS = 0.008
_WINDOW_SECONDS = 0.048
_BLOCK_SECONDS = 2.0
_CONTEXT_SECONDS = 0.08
_MAX_AUDIO_BYTES = 256 * 1024 * 1024


def _pitch_track(signal: np.ndarray, rate: float) -> tuple[np.ndarray, np.ndarray]:
    """Return analysis centers and Hz, with zero Hz for unvoiced frames."""
    size = min(len(signal), max(32, round(rate * _WINDOW_SECONDS)))
    hop = max(1, round(rate * _HOP_SECONDS))
    centers = np.arange(0, len(signal), hop, dtype=np.int64)
    pitches = np.zeros(len(centers), dtype=np.float64)
    # Include one neighboring lag on each side for parabolic peak fitting.
    min_lag = max(2, int(rate / _MAX_HZ) - 1)
    max_lag = min(size // 2, math.ceil(rate / _MIN_HZ) + 1)
    if max_lag <= min_lag:
        return centers, pitches
    fft_size = next_fast_len(size * 2 - 1)
    lags = np.arange(min_lag, max_lag + 1)
    for index, center in enumerate(centers):
        start = int(np.clip(center - size // 2, 0, len(signal) - size))
        frame = signal[start:start + size].astype(np.float64)
        frame -= frame.mean()
        energy = np.cumsum(frame * frame)
        if energy[-1] < size * 1e-8:
            continue
        spectrum = rfft(frame, fft_size)
        correlation = irfft(spectrum * spectrum.conj(), fft_size)[:size]
        # This denominator removes autocorrelation's triangular lag bias.
        denominator = energy[size - lags - 1] + energy[-1] - energy[lags - 1]
        nsdf = 2 * correlation[lags] / np.maximum(denominator, 1e-20)
        peaks = np.flatnonzero((nsdf[1:-1] > nsdf[:-2]) &
                               (nsdf[1:-1] >= nsdf[2:])) + 1
        if not len(peaks):
            continue
        best = float(np.max(nsdf[peaks]))
        if best < 0.85:
            continue
        # The first sufficiently strong peak is the fundamental, avoiding
        # octave-down errors from equally good second and third periods.
        candidates = peaks[nsdf[peaks] >= max(0.85, best * 0.92)]
        peak = int(candidates[0])
        left, middle, right = nsdf[peak - 1:peak + 2]
        curvature = left - 2 * middle + right
        adjustment = 0.5 * (left - right) / curvature if abs(curvature) > 1e-12 else 0
        frequency = rate / (min_lag + peak + float(np.clip(adjustment, -0.5, 0.5)))
        if _MIN_HZ <= frequency <= _MAX_HZ:
            pitches[index] = frequency
    return centers, pitches


def _voiced_runs(pitches: np.ndarray) -> list[tuple[int, int]]:
    voiced = pitches > 0
    transitions = np.diff(np.r_[False, voiced, False].astype(np.int8))
    return list(zip(np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)))


def _correct_block(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    result = audio.copy()
    # Track the louder channel. Averaging opposite-phase stereo can erase the
    # voice and produce incorrect pitch marks even though both channels sound.
    channel = int(np.argmax(np.sum(audio.astype(np.float64) ** 2, axis=0)))
    divisor = max(1, math.ceil(sample_rate / 8_000))
    signal = resample_poly(audio[:, channel], 1, divisor) if divisor > 1 else audio[:, channel]
    track_rate = sample_rate / divisor
    centers, pitches = _pitch_track(signal, track_rate)
    if not np.any(pitches):
        return result
    hop = max(1, round(track_rate * _HOP_SECONDS))
    # Allocation is limited to the current block, including OLA weights.
    wet = np.zeros_like(audio)
    weights = np.zeros(len(audio), dtype=np.float32)
    for first, last in _voiced_runs(pitches):
        if last - first < 2:
            continue
        frequencies = pitches[first:last].copy()
        if len(frequencies) >= 3:
            frequencies = median_filter(frequencies, size=3, mode="nearest")
        times = centers[first:last]
        midi = np.floor(69 + 12 * np.log2(frequencies / 440) + 0.5)
        targets = 440 * np.exp2((midi - 69) / 12)
        start = max(0, int(times[0] - hop // 2))
        end = min(len(signal), int(times[-1] + hop // 2 + 1))
        if end - start < track_rate / frequencies[0] * 2:
            continue
        # Actual waveform maxima anchor each source period, so analysis lag
        # errors cannot accumulate into a phase slip during a held note.
        initial_period = track_rate / frequencies[0]
        search_end = min(end, start + max(2, round(initial_period)))
        mark = start + int(np.argmax(signal[start:search_end]))
        marks = [mark]
        while mark < end:
            period = track_rate / np.interp(mark, times, frequencies)
            expected = mark + period
            radius = max(1, round(period * 0.22))
            low = max(mark + 1, round(expected) - radius)
            high = min(len(signal), round(expected) + radius + 1)
            if low >= high:
                break
            mark = low + int(np.argmax(signal[low:high]))
            marks.append(mark)
        source_marks = np.asarray(marks, dtype=np.int64)
        destination = float(source_marks[0])
        sample_start = start * divisor
        sample_end = min(len(audio), end * divisor)
        while destination < end:
            insertion = int(np.searchsorted(source_marks, destination))
            if insertion == len(source_marks):
                source = int(source_marks[-1])
            elif insertion == 0:
                source = int(source_marks[0])
            else:
                before, after = source_marks[insertion - 1:insertion + 1]
                source = int(before if destination - before <= after - destination else after)
            period = sample_rate / np.interp(source, times, frequencies)
            radius = max(2, round(period))
            output_center = round(destination * divisor)
            input_center = source * divisor
            low = max(-radius, -input_center, sample_start - output_center)
            high = min(radius + 1, len(audio) - input_center, sample_end - output_center)
            if high > low:
                offsets = np.arange(low, high)
                window = (0.5 + 0.5 * np.cos(np.pi * offsets / radius)).astype(np.float32)
                output_slice = slice(output_center + low, output_center + high)
                input_slice = slice(input_center + low, input_center + high)
                wet[output_slice] += audio[input_slice] * window[:, None]
                weights[output_slice] += window
            # Select notes in discrete steps. Interpolating target Hz would
            # soften the characteristic immediate electronic note transitions.
            note_index = int(np.clip(np.searchsorted(times, destination + hop / 2) - 1,
                                     0, len(targets) - 1))
            destination += track_rate / targets[note_index]
        valid = weights[sample_start:sample_end] > 1e-5
        if not np.any(valid):
            continue
        segment = result[sample_start:sample_end]
        corrected = wet[sample_start:sample_end]
        corrected[valid] /= weights[sample_start:sample_end][valid, None]
        # A short crossfade retains consonant attacks and avoids clicks where
        # the tracker switches between voiced and unvoiced material.
        mix = np.ones(len(segment), dtype=np.float32)
        fade = min(round(sample_rate * 0.004), len(segment) // 2)
        if fade:
            mix[:fade] = np.linspace(0, 1, fade, dtype=np.float32)
            mix[-fade:] = np.linspace(1, 0, fade, dtype=np.float32)
        mix[~valid] = 0
        segment *= 1 - mix[:, None]
        segment += corrected * mix[:, None]
    return result


def apply_autotune(audio: np.ndarray, sample_rate: int, *, realtime: bool = False) -> np.ndarray:
    """Snap a single voice to chromatic notes, returning frame-major float32.

    Input is never modified. Duration and stereo balance are retained. Clips
    shorter than 25 ms pass through because they contain insufficient pitch
    information. The practical vocal tracking range is 55--1100 Hz. Live callers
    should supply their existing history window rather than a tiny device block.
    """
    if isinstance(sample_rate, (bool, np.bool_)):
        raise ValueError("采样率必须在 8000 到 192000 Hz 之间。")
    try:
        rate = float(sample_rate)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("采样率无效。") from exc
    if not math.isfinite(rate) or not rate.is_integer() or not 8_000 <= rate <= 192_000:
        raise ValueError("采样率必须在 8000 到 192000 Hz 之间。")
    sample_rate = int(rate)
    array = np.asarray(audio)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or array.shape[1] not in (1, 2):
        raise ValueError("音频应为单声道或双声道的帧 × 声道数组。")
    if len(array) > sample_rate * 30 * 60 or array.size * 4 > _MAX_AUDIO_BYTES:
        raise ValueError("音频超过 30 分钟或 256 MB 内存上限。")
    if not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
        raise ValueError("音频必须是实数采样。")
    result = np.array(array, dtype=np.float32, order="C", copy=True)
    block = round(sample_rate * _BLOCK_SECONDS)
    context = round(sample_rate * _CONTEXT_SECONDS)
    join = round(sample_rate * 0.016)
    for begin in range(0, len(array), block):
        end = min(len(array), begin + block)
        low, high = max(0, begin - context), min(len(array), end + context)
        source = np.asarray(array[low:high], dtype=np.float32)
        if not np.isfinite(source).all():
            raise ValueError("音频包含无效的 NaN 或无限大采样。")
        if len(source) < round(sample_rate * 0.025):
            continue
        corrected = _correct_block(source, sample_rate)
        # Adjacent analyses can pick different synthesis phase origins. Store
        # 16 ms of the previous block's right context and blend into the next
        # block, preventing a phase jump without growing the working buffer.
        extended_end = min(len(array), end + join)
        core = corrected[begin - low:extended_end - low]
        overlap = min(join, len(core)) if begin else 0
        if overlap:
            ramp = np.linspace(0, 1, overlap, dtype=np.float32)[:, None]
            core[:overlap] *= ramp
            core[:overlap] += result[begin:begin + overlap] * (1 - ramp)
        result[begin:extended_end] = core
    return result
