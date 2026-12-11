"""Signal checks for the clear, low-pitched hall-and-delay voice preset."""

from unittest.mock import patch

import numpy as np
import pytest

from sounddeck import effects
from sounddeck.effects import EffectSettings, process_audio


def tone(rate, seconds, frequency=440, level=0.3):
    time = np.arange(round(rate * seconds)) / rate
    return (level * np.sin(2 * np.pi * frequency * time)).astype(np.float32)[:, None]


def rms(audio):
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


def test_new_hall_preset_lowers_pitch_two_semitones_and_retains_direct_voice():
    rate = 48_000
    source = tone(rate, 2.0)
    rendered = process_audio(source, rate, EffectSettings(preset="佛祖回声"))
    direct = process_audio(source, rate, EffectSettings(semitones=-2))
    body = rendered[rate // 4:rate * 3 // 2, 0]
    frequencies = np.fft.rfftfreq(len(body), 1 / rate)
    spectrum = np.abs(np.fft.rfft(body * np.hanning(len(body))))
    measured = frequencies[np.argmax(spectrum)]
    assert measured == pytest.approx(440 * 2 ** (-2 / 12), abs=2.0)
    # Before the delayed voices accumulate, the straight voice remains the
    # dominant audible component, rather than only a distant reverb wash.
    early = slice(round(rate * 0.025), round(rate * 0.18))
    dry = direct[early, 0]
    wet = rendered[early, 0]
    assert np.corrcoef(dry, wet)[0, 1] > 0.98
    assert rms(wet) >= rms(dry) * 0.70
    assert len(rendered) == len(source) + round(2.4 * rate)


def test_impulse_contains_clear_direct_sound_separate_echo_and_late_hall_decay():
    rate = 48_000
    source = np.zeros((round(0.2 * rate), 1), dtype=np.float32)
    position = round(0.05 * rate)
    source[position, 0] = 0.6
    rendered = effects._temple_echo(source, rate)
    assert rendered[position, 0] == pytest.approx(0.6 * 0.85, abs=1e-6)
    assert abs(rendered[position + round(0.24 * rate), 0]) >= 0.6 * 0.17
    assert abs(rendered[position + round(0.48 * rate), 0]) >= 0.6 * 0.08
    # Manual reflections finish at 1.08 s. Later energy must come from the hall.
    late_hall = rendered[round(1.6 * rate):round(1.9 * rate)]
    assert rms(late_hall) > 1e-6
    early_tail = rendered[len(source):len(source) + round(0.7 * rate)]
    final_tail = rendered[-round(0.4 * rate):]
    assert rms(early_tail) > rms(final_tail) * 5
    assert np.all(rendered[-1] == 0)


@pytest.mark.parametrize("rate", [8_000, 44_100, 48_000, 192_000])
@pytest.mark.parametrize("channels", [1, 2])
def test_hall_preset_keeps_shape_source_and_safe_peak_at_all_supported_rates(rate, channels):
    mono = tone(rate, 0.08)
    source = mono if channels == 1 else np.column_stack((mono[:, 0], -mono[:, 0] * 0.45))
    original = source.copy()
    rendered = process_audio(source, rate, EffectSettings(preset="佛祖回声", gain_db=18))
    np.testing.assert_array_equal(source, original)
    assert not np.shares_memory(rendered, source)
    assert rendered.shape == (len(source) + round(2.4 * rate), channels)
    assert rendered.dtype == np.float32
    assert rendered.flags.c_contiguous
    assert np.isfinite(rendered).all()
    assert np.max(np.abs(rendered)) <= 1.0
    assert np.all(rendered[[0, -1]] == 0)
    assert np.max(np.abs(rendered[len(source):])) > 1e-4


@pytest.mark.parametrize("channels", [1, 2])
def test_silent_hall_preset_adds_no_noise_and_tiny_clips_are_safe(channels):
    rate = 48_000
    silence = np.zeros((2, channels), dtype=np.float32)
    rendered = process_audio(silence, rate, EffectSettings(preset="佛祖回声"))
    assert rendered.shape == (2 + round(2.4 * rate), channels)
    assert not np.any(rendered)
    tiny = np.full((2, channels), 0.15, dtype=np.float32)
    assert np.isfinite(process_audio(tiny, rate, EffectSettings(preset="佛祖回声"))).all()


def test_hall_tail_budget_is_checked_before_pitch_or_reverb_allocation():
    rate = 48_000
    source = tone(rate, 0.3)
    budget = round(2.5 * rate) * np.dtype(np.float32).itemsize
    with patch.object(effects, "MAX_AUDIO_BYTES", budget), patch.object(effects, "time_stretch") as stretch, patch.object(effects, "_temple_echo") as hall:
        with pytest.raises(ValueError, match="内存上限"):
            process_audio(source, rate, EffectSettings(preset="佛祖回声"))
    stretch.assert_not_called()
    hall.assert_not_called()


def test_hall_decay_is_independent_of_processing_chunk_boundaries():
    rate = 8_000
    source = tone(rate, 0.9, frequency=310)
    regular = effects._temple_echo(source, rate)
    with patch.object(effects, "_CHUNK_FRAMES", 713):
        many_chunks = effects._temple_echo(source, rate)
    np.testing.assert_allclose(many_chunks, regular, atol=2e-7)


def test_existing_echo_keeps_its_original_delay_and_tail():
    rate = 8_000
    source = np.zeros((800, 1), dtype=np.float32)
    source[400, 0] = 0.5
    rendered = process_audio(source, rate, EffectSettings(preset="回声"))
    assert len(rendered) == len(source) + round(0.24 * rate) * 5
    assert rendered[400, 0] == pytest.approx(0.5)
    for repeat in range(1, 6):
        assert rendered[400 + round(0.24 * rate) * repeat, 0] == pytest.approx(0.5 * 0.38 ** repeat, abs=1e-7)
