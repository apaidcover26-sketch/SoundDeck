"""Verify audible signal behavior and safe import boundaries without hardware."""

from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pedalboard.io import AudioFile
import pytest

from sounddeck import effects
from sounddeck.effects import EffectSettings, load_audio, process_audio, save_audio
from sounddeck.loudness import estimate_loudness_db, normalization_gain_db


SAMPLE_RATE = 48_000


def tone(frequency=440.0, seconds=1.0):
    positions = np.arange(round(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    return (0.4 * np.sin(2 * np.pi * frequency * positions)).astype(np.float32)[:, None]


def strongest_frequency(audio):
    # Omit transient edges of Rubber Band's analysis window.
    data = audio[len(audio) // 5:4 * len(audio) // 5, 0]
    spectrum = np.abs(np.fft.rfft(data * np.hanning(len(data))))
    return np.fft.rfftfreq(len(data), 1 / SAMPLE_RATE)[np.argmax(spectrum)]


def test_reverse_preserves_stereo_pairs_and_does_not_mutate_source():
    positions = np.linspace(-0.6, 0.6, 4_800, dtype=np.float32)
    original = np.column_stack((positions, -positions * 0.5))
    before = original.copy()
    result = process_audio(original, SAMPLE_RATE, EffectSettings(reverse=True))
    # Edges receive a deliberate 5-ms fade; the remaining frames reverse exactly.
    np.testing.assert_array_equal(result[240:-240], before[::-1][240:-240])
    np.testing.assert_array_equal(original, before)
    np.testing.assert_array_equal(result[[0, -1]], np.zeros((2, 2)))
    assert not np.shares_memory(original, result)


@pytest.mark.parametrize("semitones,expected", [(12.0, 880.0), (-12.0, 220.0)])
def test_pitch_moves_frequency_without_changing_duration(semitones, expected):
    source = tone(seconds=2)
    result = process_audio(source, SAMPLE_RATE, EffectSettings(semitones=semitones))
    assert abs(len(result) - len(source)) <= 2
    assert strongest_frequency(result) == pytest.approx(expected, abs=5)


@pytest.mark.parametrize("speed", [0.5, 1.5, 2.0])
def test_speed_changes_duration_and_preserves_pitch(speed):
    source = tone(seconds=2)
    result = process_audio(source, SAMPLE_RATE, EffectSettings(speed=speed))
    assert abs(len(result) - round(len(source) / speed)) <= 2
    assert strongest_frequency(result) == pytest.approx(440.0, abs=5)


def test_speed_and_pitch_can_be_changed_together():
    result = process_audio(tone(seconds=2), SAMPLE_RATE, EffectSettings(speed=2.0, semitones=12.0))
    assert len(result) == pytest.approx(SAMPLE_RATE, abs=2)
    assert strongest_frequency(result) == pytest.approx(880.0, abs=5)


@pytest.mark.parametrize("preset", effects.PRESETS)
def test_every_preset_is_finite_float32_bounded_and_keeps_channels(preset):
    source = np.column_stack((tone(seconds=0.3)[:, 0], tone(660, 0.3)[:, 0]))
    result = process_audio(source, SAMPLE_RATE, EffectSettings(preset=preset, gain_db=18))
    assert result.dtype == np.float32
    assert result.shape[1] == 2
    assert np.isfinite(result).all()
    assert np.max(np.abs(result)) <= 1.0
    assert result.flags.c_contiguous
    assert not np.shares_memory(source, result)


def test_echo_retains_tail_after_original_audio_ends():
    source = np.zeros((4_800, 1), dtype=np.float32)
    source[2_400] = 0.7
    result = process_audio(source, SAMPLE_RATE, EffectSettings(preset="回声"))
    assert len(result) == len(source) + round(0.24 * SAMPLE_RATE) * 5
    assert np.max(np.abs(result[len(source):])) > 0.1


def test_robot_preserves_original_and_produces_metallic_sidebands():
    source = tone(seconds=2)
    original = source.copy()
    result = process_audio(source, SAMPLE_RATE, EffectSettings(preset="机器人"))
    np.testing.assert_array_equal(source, original)
    spectrum = np.abs(np.fft.rfft(result[:, 0] * np.hanning(len(result))))
    bins = np.fft.rfftfreq(len(result), 1 / SAMPLE_RATE)
    carrier_bin = np.argmin(np.abs(bins - 440))
    lower_bin = np.argmin(np.abs(bins - 370))
    upper_bin = np.argmin(np.abs(bins - 510))
    assert spectrum[lower_bin] > spectrum[carrier_bin] * 0.25
    assert spectrum[upper_bin] > spectrum[carrier_bin] * 0.25


def test_phone_attenuates_bass_and_keeps_voice_band():
    low = process_audio(tone(80, 2), SAMPLE_RATE, EffectSettings(preset="电话"))
    voice = process_audio(tone(1000, 2), SAMPLE_RATE, EffectSettings(preset="电话"))
    assert np.sqrt(np.mean(low ** 2)) < np.sqrt(np.mean(voice ** 2)) * 0.03


@pytest.mark.parametrize("channels", [1, 2])
def test_wave_roundtrip(tmp_path: Path, channels):
    source = np.repeat(tone(seconds=0.1), channels, axis=1)
    path = tmp_path / "sample.wav"
    save_audio(path, source, SAMPLE_RATE)
    result, sample_rate = load_audio(path)
    assert sample_rate == SAMPLE_RATE
    assert result.shape == source.shape
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, source, atol=2e-7)


@pytest.mark.parametrize("extension", ["flac", "ogg", "mp3", "aiff"])
def test_supported_encoded_formats_can_be_imported(tmp_path, extension):
    path = tmp_path / f"sample.{extension}"
    with AudioFile(str(path), "w", samplerate=SAMPLE_RATE, num_channels=1) as destination:
        destination.write(tone(seconds=0.25).T)
    result, sample_rate = load_audio(path)
    assert sample_rate == SAMPLE_RATE
    assert result.shape[1] == 1
    assert len(result) > SAMPLE_RATE * 0.2
    assert np.isfinite(result).all()


def test_multichannel_import_is_rejected_before_decoding(tmp_path):
    path = tmp_path / "surround.wav"
    with AudioFile(str(path), "w", samplerate=SAMPLE_RATE, num_channels=6) as destination:
        destination.write(np.zeros((6, 1_024), dtype=np.float32))
    with pytest.raises(ValueError, match="单声道或双声道"):
        load_audio(path)


class HeaderOnlyFile:
    samplerate = SAMPLE_RATE
    num_channels = 2
    frames = SAMPLE_RATE * (effects.MAX_DURATION_SECONDS + 1)
    read_called = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, *args):
        self.read_called = True
        raise AssertionError("An oversized file must not be decoded")


def test_long_import_is_rejected_from_header_without_allocation(tmp_path):
    path = tmp_path / "large.wav"
    path.touch()
    reader = HeaderOnlyFile()
    with patch.object(effects, "AudioFile", return_value=reader):
        with pytest.raises(ValueError, match="30 分钟"):
            load_audio(path)
    assert not reader.read_called


def test_memory_budget_rejects_import_before_decoding(tmp_path):
    path = tmp_path / "large.wav"
    path.touch()
    reader = HeaderOnlyFile()
    reader.frames = 100_000
    with patch.object(effects, "MAX_AUDIO_BYTES", 1_024), patch.object(effects, "AudioFile", return_value=reader):
        with pytest.raises(ValueError, match="内存上限"):
            load_audio(path)
    assert not reader.read_called


def test_estimated_headers_cannot_bypass_running_decode_budget(tmp_path):
    path = tmp_path / "estimated.mp3"
    path.touch()
    reader = HeaderOnlyFile()
    reader.frames = 10
    reader.read = lambda count: np.zeros((2, 100), dtype=np.float32)
    with patch.object(effects, "MAX_AUDIO_BYTES", 1_024), patch.object(effects, "AudioFile", return_value=reader):
        with pytest.raises(ValueError, match="内存上限"):
            load_audio(path)


def test_slowing_audio_checks_output_budget_before_stretching():
    with patch.object(effects, "MAX_AUDIO_BYTES", 48_000 * 4), patch.object(effects, "time_stretch") as stretch:
        with pytest.raises(ValueError, match="内存上限"):
            process_audio(tone(seconds=0.75), SAMPLE_RATE, EffectSettings(speed=0.5))
    stretch.assert_not_called()


@pytest.mark.parametrize("audio", [np.array([np.nan]), np.array([np.inf]), np.zeros((100, 3)), np.zeros(0)])
def test_invalid_samples_channels_or_empty_audio_are_rejected(audio):
    with pytest.raises(ValueError):
        process_audio(audio, SAMPLE_RATE, EffectSettings())


@pytest.mark.parametrize("settings", [EffectSettings(speed=0), EffectSettings(speed=np.inf), EffectSettings(semitones=25), EffectSettings(semitones=np.nan), EffectSettings(preset="unknown"), EffectSettings(gain_db=100)])
def test_invalid_settings_are_rejected(settings):
    with pytest.raises(ValueError):
        process_audio(tone(), SAMPLE_RATE, settings)


def test_settings_are_immutable():
    settings = EffectSettings()
    with pytest.raises(FrozenInstanceError):
        settings.speed = 2.0


@pytest.mark.parametrize("channels", [1, 2])
def test_two_frame_wave_and_pitch_processing_are_safe(tmp_path, channels):
    source = np.full((2, channels), 0.25, dtype=np.float32)
    path = tmp_path / "tiny.wav"
    save_audio(path, source, SAMPLE_RATE)
    decoded, sample_rate = load_audio(path)
    assert decoded.shape == source.shape
    result = process_audio(decoded, sample_rate, EffectSettings(semitones=3))
    assert result.shape == source.shape
    assert np.isfinite(result).all()


def test_extreme_finite_input_cannot_generate_nonfinite_output():
    source = np.full((4_800, 1), np.finfo(np.float32).max, dtype=np.float32)
    result = process_audio(source, SAMPLE_RATE, EffectSettings(preset="机器人", gain_db=18))
    assert np.isfinite(result).all()
    assert np.max(np.abs(result)) <= 1.0


def test_normalization_matches_different_input_levels_without_mutating_source():
    source = tone(1000, 2)
    original = source.copy()
    results = [
        process_audio(source * level, SAMPLE_RATE, EffectSettings(normalize=True))
        for level in (0.2, 0.75, 2.0)
    ]
    for result in results[1:]:
        np.testing.assert_allclose(result, results[0], atol=2e-7)
    np.testing.assert_array_equal(source, original)
    assert estimate_loudness_db(results[0], SAMPLE_RATE) == pytest.approx(-20.0, abs=0.03)


def test_normalization_is_opt_in_and_existing_settings_still_work():
    assert not EffectSettings().normalize
    source = tone(seconds=0.3)
    np.testing.assert_array_equal(
        process_audio(source, SAMPLE_RATE, EffectSettings()),
        process_audio(source, SAMPLE_RATE, EffectSettings(normalize=False)),
    )


@pytest.mark.parametrize("kind", ["silence", "noise", "constant"])
def test_normalization_does_not_boost_silence_or_very_low_noise(kind):
    rng = np.random.default_rng(4)
    sources = {
        "silence": np.zeros((SAMPLE_RATE * 2, 2), dtype=np.float32),
        "noise": rng.normal(0, 0.0001, (SAMPLE_RATE * 2, 2)).astype(np.float32),
        "constant": np.full((SAMPLE_RATE * 2, 2), 0.0001, dtype=np.float32),
    }
    source = sources[kind]
    assert normalization_gain_db(source, SAMPLE_RATE) == 0.0
    np.testing.assert_array_equal(
        process_audio(source, SAMPLE_RATE, EffectSettings(normalize=True)),
        process_audio(source, SAMPLE_RATE, EffectSettings()),
    )


def test_normalization_boost_is_capped_at_twelve_db():
    source = tone(1000, 2) * 0.02
    assert normalization_gain_db(source, SAMPLE_RATE) == pytest.approx(12.0)
    normalized = process_audio(source, SAMPLE_RATE, EffectSettings(normalize=True))
    unnormalized = process_audio(source, SAMPLE_RATE, EffectSettings())
    np.testing.assert_allclose(normalized, unnormalized * 10 ** (12 / 20), atol=1e-8)


def test_normalization_preserves_unequal_and_opposite_phase_stereo_channels():
    left = tone(1000, 2)[:, 0] * 0.3
    source = np.column_stack((left, left * -0.25))
    normalized = process_audio(source, SAMPLE_RATE, EffectSettings(normalize=True))
    np.testing.assert_allclose(normalized[:, 1], normalized[:, 0] * -0.25, atol=1e-8)
    assert estimate_loudness_db(normalized, SAMPLE_RATE) == pytest.approx(-20.0, abs=0.03)


@pytest.mark.parametrize("seconds", [0.015, 0.08, 0.3])
def test_short_normalized_sounds_use_actual_duration_and_match_levels(seconds):
    source = tone(1000, seconds)
    quiet = process_audio(source * 0.2, SAMPLE_RATE, EffectSettings(normalize=True))
    loud = process_audio(source, SAMPLE_RATE, EffectSettings(normalize=True))
    np.testing.assert_allclose(quiet, loud, atol=2e-7)
    assert np.isfinite(quiet).all()
    assert np.max(np.abs(quiet)) < 1.0


@pytest.mark.parametrize("channels", [1, 2])
def test_normalization_handles_two_frame_clips(channels):
    source = np.full((2, channels), 0.04, dtype=np.float32)
    normalized = process_audio(source, SAMPLE_RATE, EffectSettings(normalize=True))
    assert normalized.shape == source.shape
    assert np.isfinite(normalized).all()
    assert np.max(np.abs(normalized)) <= 1.0


def test_normalization_gates_pauses_instead_of_turning_up_a_padded_clip():
    source = tone(1000, 3) * 0.2
    padded = np.concatenate((source, np.zeros((SAMPLE_RATE * 8, 1), dtype=np.float32)))
    assert normalization_gain_db(padded, SAMPLE_RATE) == pytest.approx(
        normalization_gain_db(source, SAMPLE_RATE), abs=0.25,
    )


def test_transient_peak_limits_normalization_gain_without_clipping_dynamics():
    source = tone(1000, 2) * 0.02
    source[SAMPLE_RATE, 0] = 0.9
    normalized = process_audio(source, SAMPLE_RATE, EffectSettings(normalize=True))
    assert np.max(np.abs(normalized)) == pytest.approx(0.98, abs=2e-7)
    # The transient and body receive the same gain; no compression or flat top.
    assert normalized[SAMPLE_RATE, 0] / source[SAMPLE_RATE, 0] == pytest.approx(
        normalized[1_017, 0] / source[1_017, 0], rel=1e-6,
    )


def test_manual_gain_is_applied_after_normalization():
    source = tone(1000, 2)
    normalized = process_audio(source, SAMPLE_RATE, EffectSettings(normalize=True))
    adjusted = process_audio(source, SAMPLE_RATE, EffectSettings(normalize=True, gain_db=-6.0))
    np.testing.assert_allclose(adjusted, normalized * 10 ** (-6 / 20), atol=2e-8)


def test_normalization_measures_the_processed_preset():
    processed = process_audio(tone(1000, 2) * 0.4, SAMPLE_RATE, EffectSettings(preset="电话", normalize=True))
    assert estimate_loudness_db(processed, SAMPLE_RATE) == pytest.approx(-20.0, abs=0.05)


@pytest.mark.parametrize("sample_rate", [8_000, 44_100, 192_000])
def test_normalization_filter_supports_all_device_rates(sample_rate):
    time = np.arange(sample_rate * 2) / sample_rate
    source = (np.sin(2 * np.pi * 1_000 * time) * 0.08).astype(np.float32)[:, None]
    processed = process_audio(source, sample_rate, EffectSettings(normalize=True))
    assert estimate_loudness_db(processed, sample_rate) == pytest.approx(-20.0, abs=0.03)
    assert np.isfinite(processed).all()


def test_invalid_normalization_setting_is_rejected():
    with pytest.raises(ValueError, match="布尔"):
        process_audio(tone(), SAMPLE_RATE, EffectSettings(normalize="yes"))
