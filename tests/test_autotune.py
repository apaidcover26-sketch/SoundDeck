"""Verify actual note snapping, changing notes and bounded voice processing."""

import numpy as np
import pytest

from sounddeck.autotune import apply_autotune


def _tone(frequency, rate, seconds=0.6):
    time = np.arange(round(rate * seconds)) / rate
    return (0.3 * np.sin(2 * np.pi * frequency * time)).astype(np.float32)[:, None]


def _nearest_note(frequency):
    return 440 * 2 ** (round(12 * np.log2(frequency / 440)) / 12)


def _fundamental(audio, rate, around):
    # Zero padding provides fine peak interpolation without extending audio.
    data = np.asarray(audio).reshape(-1)
    fft_size = max(len(data), rate * 4)
    spectrum = np.abs(np.fft.rfft(data * np.hanning(len(data)), n=fft_size))
    frequencies = np.fft.rfftfreq(fft_size, 1 / rate)
    band = (frequencies > around * 0.8) & (frequencies < around * 1.2)
    return frequencies[band][np.argmax(spectrum[band])]


@pytest.mark.parametrize("rate", [8_000, 44_100, 48_000, 192_000])
@pytest.mark.parametrize("frequency", [62, 230, 450, 1030])
def test_snaps_to_nearest_semitone_at_every_supported_rate(rate, frequency):
    source = _tone(frequency, rate)
    original = source.copy()
    result = apply_autotune(source, rate, realtime=True)
    actual = _fundamental(result[rate // 10:rate // 2], rate, frequency)
    assert abs(1200 * np.log2(actual / _nearest_note(frequency))) < 8
    assert result.shape == source.shape
    assert result.dtype == np.float32
    assert result.flags.c_contiguous
    assert np.isfinite(result).all()
    assert np.max(np.abs(result)) <= 0.300001
    np.testing.assert_array_equal(source, original)


def test_dynamic_glide_becomes_multiple_fixed_notes():
    rate = 48_000
    time = np.arange(rate) / rate
    # Fundamental changes continuously from 380 Hz to 550 Hz.
    source = (0.3 * np.sin(2 * np.pi * (380 * time + 85 * time ** 2))).astype(np.float32)[:, None]
    result = apply_autotune(source, rate)
    measured = []
    for center in (0.12, 0.22, 0.32, 0.52, 0.62, 0.82, 0.92):
        original_frequency = 380 + 170 * center
        chunk = result[round((center - 0.02) * rate):round((center + 0.02) * rate)]
        actual = _fundamental(chunk, rate, original_frequency)
        target = _nearest_note(original_frequency)
        assert abs(1200 * np.log2(actual / target)) < 12
        measured.append(actual)
    # A constant shift or ring-modulated robot cannot satisfy these plateaus.
    assert measured[-1] - measured[0] > 125


@pytest.mark.parametrize("frequency", [123, 239, 450])
def test_formant_rich_harmonic_voice_retains_fundamental_and_stereo(frequency):
    rate = 48_000
    time = np.arange(rate) / rate
    vowel = np.zeros_like(time)
    for harmonic in range(1, 13):
        amplitude = 1 / harmonic + 2 * np.exp(-0.5 * ((harmonic * frequency - 800) / 120) ** 2)
        vowel += amplitude * np.sin(2 * np.pi * frequency * harmonic * time + 0.2 * harmonic)
    vowel = (vowel * (0.3 / np.max(np.abs(vowel)))).astype(np.float32)
    source = np.column_stack((vowel, vowel * -0.5))
    result = apply_autotune(source, rate)
    actual = _fundamental(result[rate // 5:rate * 4 // 5, 0], rate, frequency)
    assert abs(1200 * np.log2(actual / _nearest_note(frequency))) < 8
    np.testing.assert_allclose(result[:, 1], result[:, 0] * -0.5, atol=1e-7)
    assert np.max(np.abs(result)) <= 0.300001


@pytest.mark.parametrize("rate", [8_000, 192_000])
def test_silence_unvoiced_noise_and_tiny_clips_pass_through(rate):
    silence = np.zeros((rate // 3, 2), dtype=np.float32)
    noise = np.random.default_rng(8).normal(0, 0.08, (rate // 3, 2)).astype(np.float32)
    tiny = np.array([[0.5, -0.25], [-0.1, 0.4]], dtype=np.float32)
    for source in (silence, noise, tiny):
        result = apply_autotune(source, rate)
        np.testing.assert_array_equal(result, source)
        assert result is not source


def test_unvoiced_gap_inside_speech_remains_unmodified():
    rate = 48_000
    tone = _tone(450, rate, 0.3)
    noise = np.random.default_rng(9).normal(0, 0.08, (rate // 5, 1)).astype(np.float32)
    source = np.concatenate((tone, noise, tone))
    result = apply_autotune(source, rate)
    middle = slice(round(rate * 0.35), round(rate * 0.45))
    np.testing.assert_array_equal(result[middle], source[middle])


def test_long_clip_keeps_duration_and_crossfades_working_blocks():
    rate = 48_000
    source = _tone(450, rate, 4.3)
    result = apply_autotune(source, rate)
    assert result.shape == source.shape
    assert abs(_fundamental(result[rate:rate * 3, 0], rate, 450) - 440) < 1
    for boundary in (rate * 2, rate * 4):
        data = result[boundary - 10:boundary + round(rate * 0.02), 0]
        # Normal tone differences are ~0.018; an unjoined phase origin could
        # produce an audible one-sample jump of almost twice the input peak.
        assert np.max(np.abs(np.diff(data))) < 0.04


@pytest.mark.parametrize("rate", [True, 7_999, 192_001, float("nan")])
def test_rejects_invalid_rates(rate):
    with pytest.raises(ValueError):
        apply_autotune(np.zeros((100, 1), np.float32), rate)


@pytest.mark.parametrize("source", [
    np.zeros((100, 3), np.float32),
    np.array([[float("nan")]], np.float32),
    np.array([[float("inf")]], np.float32),
])
def test_rejects_invalid_audio(source):
    with pytest.raises(ValueError):
        apply_autotune(source, 48_000)
