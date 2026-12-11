"""Audio signal, replay timing, and synthetic device tests; no real capture."""

from threading import Event, Thread, current_thread
from time import monotonic, sleep
from types import SimpleNamespace
import wave

import numpy as np
import pytest

from sounddeck import engine


class FakeStream:
    def __init__(self, backend, **settings):
        self.backend = backend
        self.settings = settings
        self.active = False
        self.stop = Event()
        self.thread = None
        self.deliver = True
        self.output = []

    def start_stream(self):
        if self.backend.fail_microphone and self.settings.get("input_device_index") == 1:
            raise OSError("synthetic microphone start failure")
        self.active = True

        def run():
            frames = self.settings["frames_per_buffer"]
            channels = self.settings["channels"]
            while not self.stop.is_set():
                if self.deliver:
                    if self.settings.get("output"):
                        data = None
                    else:
                        dtype = np.int16 if self.settings["format"] == 16 else np.float32
                        value = 6000 if dtype == np.int16 else 0.1
                        data = np.full((frames, channels), value, dtype).tobytes()
                    block, status = self.settings["stream_callback"](data, frames, {}, 0)
                    if block is not None:
                        self.output.append(block)
                    if status != 0:
                        self.active = False
                        return
                self.stop.wait(frames / self.settings["rate"])
            self.active = False

        self.thread = Thread(target=run, daemon=True)
        self.thread.start()

    def stop_stream(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=1)
        self.active = False

    def close(self):
        self.stop_stream()

    def is_active(self):
        return self.active


class FakeBackend:
    def __init__(self):
        self.fail_microphone = False
        self.terminated = False
        self.devices = [
            dict(index=0, name="Synthetic speakers", hostApi=0, maxOutputChannels=2,
                 maxInputChannels=0, defaultSampleRate=48000, isLoopbackDevice=False),
            dict(index=1, name="Synthetic microphone", hostApi=0, maxOutputChannels=0,
                 maxInputChannels=1, defaultSampleRate=44100, isLoopbackDevice=False),
            dict(index=2, name="Synthetic speakers [Loopback]", hostApi=0, maxOutputChannels=0,
                 maxInputChannels=2, defaultSampleRate=48000, isLoopbackDevice=True),
        ]

    def get_device_count(self):
        return len(self.devices)

    def get_device_info_by_index(self, index):
        return self.devices[index]

    def get_host_api_info_by_type(self, _kind):
        return dict(index=0, defaultOutputDevice=0, defaultInputDevice=1)

    def get_default_wasapi_device(self, *, d_out=False, d_in=False):
        return self.devices[0 if d_out else 1]

    def get_wasapi_loopback_analogue_by_index(self, _index):
        return self.devices[2]

    def open(self, **settings):
        return FakeStream(self, **settings)

    def terminate(self):
        self.terminated = True


@pytest.fixture
def audio(monkeypatch):
    monkeypatch.setattr(engine, "pa", SimpleNamespace(
        PyAudio=FakeBackend, paFloat32=32, paInt16=16, paWASAPI=13,
        paContinue=0, paComplete=1, paAbort=2, paInputOverflow=2, paOutputUnderflow=4))
    instance = engine.AudioEngine()
    yield instance
    instance.close()


def wait_for(predicate, timeout=2):
    deadline = monotonic() + timeout
    while not predicate():
        if monotonic() >= deadline:
            raise AssertionError("Synthetic audio did not reach the expected state")
        sleep(0.01)


def test_resampling_preserves_duration_channels_and_tone_frequency():
    rate = 44100
    source = (0.4 * np.sin(np.arange(rate) * 2 * np.pi * 440 / rate)).astype(np.float32)
    before = source.copy()
    result = engine.prepare_clip(source, rate, 48000, 2)
    assert result.shape == (48000, 2)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(source, before)
    np.testing.assert_array_equal(result[:, 0], result[:, 1])
    strongest = np.argmax(abs(np.fft.rfft(result[:, 0])))
    assert strongest == 440


def test_mixing_sums_signals_pads_silence_and_bounds_output():
    clip = np.full((5, 2), 0.6, np.float32)
    mic = np.full((3, 1), 0.8, np.float32)
    result = engine.mix_frames(clip, mic, 1, 1, 2)
    np.testing.assert_allclose(result[:3], np.ones((3, 2), np.float32))
    np.testing.assert_allclose(result[3:], clip[3:] / 1.4, atol=1e-7)
    raw = engine.mix_frames(clip, mic, 1, 1, 2, limit=False)
    np.testing.assert_allclose(raw[:3], 1.4)
    np.testing.assert_array_equal(raw[3:], clip[3:])
    np.testing.assert_array_equal(engine.mix_frames(clip, None, channels=2), clip)
    assert engine.mix_frames(None, None).shape == (0, 2)
    with pytest.raises(ValueError):
        engine.mix_frames(clip, mic, float("nan"), 1, 2)


def test_peak_limiter_is_transparent_below_ceiling_and_preserves_stereo_ratio():
    source = np.column_stack((np.linspace(-0.6, 0.6, 1024), np.linspace(-0.3, 0.3, 1024))).astype(np.float32)
    limiter = engine._PeakLimiter(48000)
    before = source.copy()
    np.testing.assert_array_equal(limiter.process(source), source)
    np.testing.assert_array_equal(source, before)
    assert limiter.gain == 1.0
    overloaded = source * 3
    limited = limiter.process(overloaded)
    np.testing.assert_allclose(limited[:, 1], limited[:, 0] * 0.5, atol=1e-7)
    np.testing.assert_allclose(limited, overloaded * (0.98 / np.max(abs(overloaded))), atol=1e-7)
    assert np.max(abs(limited)) <= np.float32(0.98)


def test_peak_limiter_removes_hard_clip_harmonics_from_mixed_tones():
    rate = 48000
    tone = (0.8 * np.sin(2 * np.pi * 1000 * np.arange(rate) / rate)).astype(np.float32)[:, None]
    mixed = engine.mix_frames(tone, tone, channels=1, limit=False)
    hard_clipped = np.clip(mixed, -1, 1)
    limiter = engine._PeakLimiter(rate)
    # 20 ms blocks contain full periods, exercising persistent callback state.
    limited = np.concatenate([limiter.process(mixed[i:i + 960]) for i in range(0, rate, 960)])

    def harmonic_ratio(audio):
        bins = abs(np.fft.rfft(audio[:, 0]))
        return float(np.sqrt(sum(bins[i * 1000] ** 2 for i in range(2, 24))) / bins[1000])

    assert harmonic_ratio(hard_clipped) > 0.15
    assert harmonic_ratio(limited) < 0.00001
    assert np.max(abs(limited)) <= np.float32(0.98)
    assert not np.any(abs(limited) == 1.0)


def test_peak_limiter_release_crosses_blocks_smoothly_and_stays_bounded():
    limiter = engine._PeakLimiter(48000)
    limiter.process(np.full((960, 2), 2.0, np.float32))
    assert limiter.gain == pytest.approx(0.49)
    previous = limiter.gain
    for _ in range(50):
        source = np.full((960, 2), 0.5, np.float32)
        output = limiter.process(source)
        gain = output[:, 0] / 0.5
        assert gain[0] >= previous - 1e-7
        assert gain[0] - previous < 0.0001
        assert np.all(np.diff(gain) >= -1e-7)
        assert previous <= limiter.gain <= 1.0
        assert np.max(abs(output)) <= np.float32(0.98)
        previous = limiter.gain
    assert limiter.gain > 0.999
    # A new overload after recovery attacks before it reaches the output.
    output = limiter.process(np.full((960, 2), -4.0, np.float32))
    assert np.max(abs(output)) <= np.float32(0.98)
    assert limiter.gain == pytest.approx(0.245)


def test_output_callback_limits_raw_mix_and_exposes_overload_without_capture(audio):
    tone = (0.8 * np.sin(2 * np.pi * np.arange(960) / 48)).astype(np.float32)
    stereo = np.repeat(tone[:, None], 2, axis=1)
    audio._clip = stereo.copy()
    audio._mic_blocks.append(stereo.copy())
    audio._mic_frames = len(stereo)
    raw, status = audio._output_callback(None, len(stereo), {}, 0)
    output = np.frombuffer(raw, np.float32).reshape(-1, 2)
    assert status == engine.pa.paContinue
    assert audio.last_mix_peak == pytest.approx(1.6)
    assert audio.limiter_gain == pytest.approx(0.98 / 1.6)
    assert audio.limited
    np.testing.assert_allclose(output[:, 0], tone * (0.98 / 0.8), atol=1e-7)
    assert np.max(abs(output)) <= np.float32(0.98)
    audio.stop_output()
    assert audio.last_mix_peak == 0.0
    assert audio.limiter_gain == 1.0
    assert not audio.limited


def test_voice_compatible_clip_keeps_stereo_and_selects_single_channels():
    source = np.array([[0.2, -0.4], [0.6, 0.1]], np.float32)
    before = source.copy()
    np.testing.assert_array_equal(engine.voice_compatible_clip(source), source)
    for mode, channel in (("left", 0), ("right", 1)):
        result = engine.voice_compatible_clip(source, mode)
        np.testing.assert_array_equal(result, np.repeat(source[:, channel:channel + 1], 2, axis=1))
    np.testing.assert_array_equal(source, before)
    with pytest.raises(ValueError):
        engine.voice_compatible_clip(source, "unknown")


def test_voice_mono_averages_normal_stereo_and_recovers_cancelling_channels():
    normal = np.array([[0.2, 0.4], [-0.6, -0.2]], np.float32)
    mono = engine.voice_compatible_clip(normal, "mono")
    np.testing.assert_allclose(mono[:, 0], normal.mean(axis=1))
    np.testing.assert_array_equal(mono[:, 0], mono[:, 1])
    tone = np.linspace(-0.8, 0.8, 2048, dtype=np.float32)
    antiphase = np.column_stack((tone, -tone))
    recovered = engine.voice_compatible_clip(antiphase, "mono")
    np.testing.assert_array_equal(recovered[:, 0], tone)
    np.testing.assert_array_equal(recovered[:, 1], tone)
    # For unequal anti-phase channels, retain the stronger one.
    stronger_right = np.column_stack((tone * 0.8, -tone))
    recovered = engine.voice_compatible_clip(stronger_right, "mono")
    np.testing.assert_array_equal(recovered[:, 0], -tone)
    assert engine.voice_compatible_clip(np.zeros((0, 2), np.float32), "mono").shape == (0, 2)


def test_streaming_resampling_preserves_phase_and_duration_across_blocks():
    source = np.linspace(-0.5, 0.5, 44100, dtype=np.float32)
    resampler = engine._StreamingResampler(44100, 48000, 2)
    result = np.concatenate([resampler.process(source[i:i + 1024])
                             for i in range(0, len(source), 1024)])
    assert len(result) == 48000
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result[:, 0], result[:, 1])
    whole = engine._StreamingResampler(44100, 48000, 2).process(source)
    np.testing.assert_array_equal(result, whole)
    assert len(resampler._history) == 32


def _tone_amplitude(audio, sample_rate, frequency):
    values = np.asarray(audio).reshape(-1)
    positions = np.arange(len(values)) / sample_rate
    design = np.column_stack((np.sin(2 * np.pi * frequency * positions),
                              np.cos(2 * np.pi * frequency * positions),
                              np.ones(len(values))))
    coefficients = np.linalg.lstsq(design, values, rcond=None)[0]
    return float(np.hypot(coefficients[0], coefficients[1]))


@pytest.mark.parametrize("frequency", [1000, 5000, 10000, 15000])
def test_streaming_fir_preserves_microphone_high_frequencies(frequency):
    source = (0.5 * np.sin(2 * np.pi * frequency * np.arange(44100) / 44100)).astype(np.float32)
    resampler = engine._StreamingResampler(44100, 48000, 1)
    output = np.concatenate([resampler.process(source[i:i + 1024]) for i in range(0, len(source), 1024)])
    # Ignore the short startup transient; fit phase independently of FIR delay.
    amplitude = _tone_amplitude(output[1000:-1000, 0], 48000, frequency)
    assert abs(20 * np.log10(amplitude / 0.5)) <= 0.2


def test_streaming_fir_downsampling_rejects_above_nyquist_alias():
    source = (0.5 * np.sin(2 * np.pi * 10000 * np.arange(48000) / 48000)).astype(np.float32)
    resampler = engine._StreamingResampler(48000, 16000, 1)
    output = np.concatenate([resampler.process(source[i:i + 1024]) for i in range(0, len(source), 1024)])
    alias = _tone_amplitude(output[1000:-1000, 0], 16000, 6000)
    assert 20 * np.log10(max(alias, 1e-12) / 0.5) <= -40
    assert len(output) == 16000


@pytest.mark.parametrize("input_rate,output_rate", [(44100, 48000), (48000, 16000), (48000, 44100)])
def test_streaming_fir_random_packet_sizes_match_single_packet_and_flush(input_rate, output_rate):
    source = np.random.default_rng(57).normal(0, 0.1, (7777, 2)).astype(np.float32)
    streamed = engine._StreamingResampler(input_rate, output_rate, 2)
    sizes = (1, 7, 1024, 19, 63, 509)
    blocks = []
    cursor = 0
    index = 0
    while cursor < len(source):
        amount = sizes[index % len(sizes)]
        blocks.append(streamed.process(source[cursor:cursor + amount]))
        cursor += amount
        index += 1
    blocks.append(streamed.flush())
    whole = engine._StreamingResampler(input_rate, output_rate, 2)
    expected = np.concatenate((whole.process(source), whole.flush()))
    np.testing.assert_array_equal(np.concatenate(blocks), expected)
    assert streamed.flush().shape == (0, 2)
    with pytest.raises(RuntimeError):
        streamed.process(source[:1])


def test_streaming_fir_reports_delay_and_drains_impulse_tail():
    source = np.zeros((128, 1), np.float32)
    source[0, 0] = 1.0
    resampler = engine._StreamingResampler(44100, 48000, 1)
    first = resampler.process(source)
    tail = resampler.flush()
    result = np.concatenate((first, tail))
    assert abs(np.argmax(abs(result[:, 0])) / 48000 - resampler.latency_seconds) < 1 / 48000
    expected_frames = ((len(source) - 1) * resampler._up + resampler._filter_length + resampler._down - 1) // resampler._down
    assert len(result) == expected_frames
    assert len(tail) > 0
    assert resampler.latency_seconds < 0.001
    same_rate = engine._StreamingResampler(48000, 48000, 1)
    np.testing.assert_array_equal(same_rate.process(source), source)
    assert same_rate.latency_seconds == 0
    assert same_rate.flush().shape == (0, 1)


def test_pcm_ring_retains_exactly_latest_60_seconds_in_chronological_order():
    buffer = engine.PCMReplayBuffer(10, 2, 60)
    source = np.arange(1600, dtype=np.int16).reshape(800, 2)
    buffer.append(source[:350].tobytes())
    buffer.append(source[350:].tobytes())
    assert buffer.seconds == 60
    np.testing.assert_array_equal(np.frombuffer(buffer.snapshot(), np.int16).reshape(-1, 2), source[-600:])
    buffer.append(source.tobytes())  # An oversized single chunk is also bounded.
    assert len(buffer.snapshot()) == 600 * 2 * 2
    with pytest.raises(ValueError):
        buffer.append(b"x")


def test_snapshot_includes_silent_interval_and_is_exactly_60_seconds(audio, monkeypatch, tmp_path):
    source = np.arange(1200, dtype=np.int16).tobytes()
    audio._replay_buffer = engine.PCMReplayBuffer(10, 2, 60)
    audio._replay_buffer.append(source)
    audio._replay_enabled = True
    audio._replay_end_clock = 100.0
    monkeypatch.setattr(engine, "monotonic", lambda: 102.0)
    snapshot = audio.snapshot_replay()
    expected = source[20 * 4:] + bytes(20 * 4)
    assert snapshot == (expected, 10, 2)
    assert audio.replay_seconds == 60
    assert audio._replay_buffer.snapshot() == source
    audio._replay_buffer.append(bytes(40))
    assert snapshot[0] == expected  # Future capture does not mutate the key-press copy.
    audio.stop_replay()
    saved = audio.save_replay(tmp_path / "frozen.wav", snapshot)
    with wave.open(str(saved)) as reader:
        assert reader.getnframes() == 600
        assert reader.getnframes() / reader.getframerate() == 60
        assert reader.readframes(600) == expected


@pytest.mark.parametrize("seconds", [10, 30, 60])
def test_replay_save_duration_retains_exact_latest_frames(audio, monkeypatch, seconds):
    source = np.arange(1600, dtype=np.int16).reshape(800, 2)
    buffer = engine.PCMReplayBuffer(10, 2, 60)
    buffer.append(source[:350].tobytes())
    buffer.append(source[350:].tobytes())
    audio._replay_buffer = buffer
    audio._replay_enabled = True
    audio._replay_end_clock = 100.0
    monkeypatch.setattr(engine, "monotonic", lambda: 100.0)
    assert buffer.total_frames == 800
    assert buffer.frames == 600
    snapshot = audio.snapshot_replay(seconds)
    assert snapshot == (source[-seconds * 10:].tobytes(), 10, 2)
    assert audio.snapshot_replay() == (source[-600:].tobytes(), 10, 2)


def test_replay_shorter_available_audio_is_not_padded_to_selected_duration(audio, monkeypatch):
    source = np.arange(100, dtype=np.int16).reshape(50, 2)
    audio._replay_buffer = engine.PCMReplayBuffer(10, 2)
    audio._replay_buffer.append(source.tobytes())
    audio._replay_enabled = True
    audio._replay_end_clock = 100.0
    monkeypatch.setattr(engine, "monotonic", lambda: 100.0)
    assert audio.snapshot_replay(10) == (source.tobytes(), 10, 2)


@pytest.mark.parametrize("seconds", [0, -1, 61, float("nan"), float("inf"), "bad", 0.001])
def test_replay_duration_validation_does_not_accept_empty_or_unbounded_frames(audio, seconds):
    audio._replay_buffer = engine.PCMReplayBuffer(10, 2)
    audio._replay_buffer.append(bytes(100))
    with pytest.raises(ValueError):
        audio.snapshot_replay(seconds)


def test_replay_marks_are_offsets_of_the_same_frozen_audio(audio, monkeypatch, tmp_path):
    buffer = engine.PCMReplayBuffer(10, 2)
    audio._replay_buffer = buffer
    audio._replay_enabled = True
    audio._replay_end_clock = 100.0
    monkeypatch.setattr(engine, "monotonic", lambda: 100.0)
    source = np.arange(1400, dtype=np.int16).reshape(700, 2)
    buffer.append(source[:200].tobytes())
    first = audio.mark_replay()
    buffer.append(source[200:450].tobytes())
    second = audio.mark_replay()
    buffer.append(source[450:700].tobytes())
    assert first == engine.ReplayMarker(200, 10, 1)
    assert second.sequence == 2
    snapshot, marks = audio.snapshot_replay_with_marks(60)
    assert snapshot == (source[-600:].tobytes(), 10, 2)
    assert marks == [10.0, 35.0]
    shorter, short_marks = audio.snapshot_replay_with_marks(30)
    assert shorter == (source[-300:].tobytes(), 10, 2)
    assert short_marks == [5.0]
    # A short save does not throw away a mark that still exists in the 60s ring.
    assert len(audio._replay_markers) == 2
    buffer.append(bytes(800 * 4))
    assert audio.snapshot_replay_with_marks()[1] == []
    assert len(audio._replay_markers) == 0
    assert marks == [10.0, 35.0]
    audio.stop_replay()
    saved = audio.save_replay(tmp_path / "marked.wav", snapshot)
    with wave.open(str(saved)) as reader:
        assert reader.readframes(reader.getnframes()) == snapshot[0]


def test_replay_silent_tail_keeps_marker_time_and_expires_old_marks(audio, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(engine, "monotonic", lambda: clock[0])
    audio._replay_buffer = engine.PCMReplayBuffer(10, 2)
    audio._replay_buffer.append(np.ones((50, 2), np.int16).tobytes())
    audio._replay_enabled = True
    audio._replay_end_clock = 100.0
    audio.mark_replay()
    clock[0] = 102.0
    silence_mark = audio.mark_replay()
    assert silence_mark.frame == 70
    clock[0] = 104.0
    snapshot, marks = audio.snapshot_replay_with_marks(10)
    assert len(snapshot[0]) == 90 * 4
    assert marks == [5.0, 7.0]
    assert snapshot[0].endswith(bytes(40 * 4))
    clock[0] = 1000.0
    # Long idle intervals allocate no more than selected duration and discard
    # old marks according to the full elapsed timeline, not just allocated tail.
    snapshot, marks = audio.snapshot_replay_with_marks(10)
    assert snapshot == (bytes(100 * 4), 10, 2)
    assert marks == []
    assert len(audio._replay_markers) == 0


def test_replay_marks_are_bounded_and_can_include_snapshot_end_boundary(audio, monkeypatch):
    audio._replay_buffer = engine.PCMReplayBuffer(10, 2)
    audio._replay_buffer.append(bytes(100 * 4))
    audio._replay_enabled = True
    audio._replay_end_clock = 100.0
    monkeypatch.setattr(engine, "monotonic", lambda: 100.0)
    for _ in range(105):
        audio.mark_replay()
    assert len(audio._replay_markers) == 100
    assert audio._replay_markers[0].sequence == 6
    snapshot, marks = audio.snapshot_replay_with_marks(10)
    assert marks == [10.0] * 100
    assert len(snapshot[0]) == 100 * 4
    audio.stop_replay()
    assert len(audio._replay_markers) == 0
    with pytest.raises(ValueError, match="启用即时重放"):
        audio.mark_replay()


def test_replay_restart_and_source_switch_clear_marks(audio, monkeypatch):
    other = dict(audio._p.devices[2], index=3, name="Other synthetic loopback")
    audio._p.devices.append(other)
    audio.start_replay(2)
    audio.mark_replay()
    audio.start_replay(2)
    assert len(audio._replay_markers) == 0
    new = audio.mark_replay()
    assert new.sequence == 2
    audio.start_replay(3)
    assert len(audio._replay_markers) == 0


def test_replay_snapshot_audio_and_marks_hold_one_lock_against_capture(audio, monkeypatch):
    buffer = engine.PCMReplayBuffer(10, 2)
    buffer.append(bytes(200 * 4))
    audio._replay_buffer = buffer
    audio._replay_enabled = True
    audio._replay_end_clock = 100.0
    monkeypatch.setattr(engine, "monotonic", lambda: 100.0)
    audio.mark_replay()
    copied = Event()
    attempted = Event()
    original = buffer.snapshot

    def snapshot():
        data = original()
        copied.set()
        assert attempted.wait(1)
        return data

    monkeypatch.setattr(buffer, "snapshot", snapshot)

    def capture():
        assert copied.wait(1)
        attempted.set()
        with audio._replay_lock:
            buffer.append(bytes(100 * 4))
            audio.mark_replay()

    writer = Thread(target=capture)
    writer.start()
    snapshot, marks = audio.snapshot_replay_with_marks()
    writer.join(timeout=1)
    assert not writer.is_alive()
    assert len(snapshot[0]) == 200 * 4
    assert marks == [20.0]
    assert buffer.frames == 300
    assert len(audio._replay_markers) == 2


def test_capture_replay_recording_and_snapshot_save_can_run_together(audio, tmp_path):
    assert [device.id for device in audio.outputs()] == [0]
    assert [device.id for device in audio.microphones()] == [1]
    assert [device.id for device in audio.loopbacks()] == [2]
    audio.start_replay(2, 1)
    wait_for(lambda: audio.replay_seconds > 0.05)
    snapshot = audio.snapshot_replay()
    audio.start_recording(2, tmp_path / "recording.wav")
    wait_for(lambda: audio.record_seconds > 0.05)
    saved = audio.save_replay(tmp_path / "replay.wav", snapshot)
    assert audio.recording and audio.replay_enabled
    with wave.open(str(saved)) as reader:
        assert reader.readframes(reader.getnframes()) == snapshot[0]
    recording = audio.stop_recording()
    assert not audio.recording and audio.replay_enabled
    with wave.open(str(recording)) as reader:
        assert reader.getnframes() > 0


def test_idle_speakers_advance_replay_and_receive_silent_frames(audio):
    audio.start_replay(2, 1)
    wait_for(lambda: audio.replay_seconds > 0.05)
    audio._capture_stream.deliver = False
    previous = audio.replay_seconds
    wait_for(lambda: audio.replay_seconds > previous + 0.15)
    assert audio.snapshot_replay()[0].endswith(bytes(128))
    assert audio.replay_enabled


def test_output_mixes_resampled_real_mic_and_rejects_loopback_mic(audio):
    audio.start_output(0, 1)
    audio.play_clip(np.full((48000, 2), 0.1, np.float32), 48000)
    wait_for(lambda: audio.output_peak > 0.05 and audio.mic_peak > 0.05)
    assert audio.playing
    with pytest.raises(ValueError):
        audio.start_output(0, 2)
    assert audio.playing
    audio.stop_clip()
    assert not audio.playing
    audio.stop_output()
    assert audio.output_peak == audio.mic_peak == 0


def test_microphone_start_failure_cleans_up_unstarted_threads(audio):
    audio._p.fail_microphone = True
    with pytest.raises(RuntimeError, match="synthetic microphone start failure"):
        audio.start_output(0, 1)
    assert audio._output_stream is None
    assert audio._mic_stream is None
    assert "synthetic microphone start failure" in audio.last_error
    audio.close()
    audio.close()


def test_virtual_cable_pair_is_rejected_as_mic_to_prevent_feedback(audio):
    output = dict(audio._p.devices[0], index=3, name="VoiceMeeter Input (VB-Audio VoiceMeeter VAIO)")
    mic = dict(audio._p.devices[1], index=4, name="VoiceMeeter Output (VB-Audio VoiceMeeter VAIO)")
    audio._p.devices.extend([output, mic])
    with pytest.raises(ValueError):
        audio.start_output(3, 4)
    assert audio._output_stream is None


def test_silently_stopped_output_is_detected_on_status_poll(audio):
    audio.start_output(0, None)
    audio.play_clip(np.full((48000, 2), 0.1, np.float32), 48000)
    audio._output_stream.stop_stream()
    assert audio.last_error
    assert not audio.playing
    assert audio.output_peak == 0


def test_capture_device_failure_closes_recording_and_reports_error(audio, tmp_path):
    audio.start_replay(2)
    audio.start_recording(2, tmp_path / "failure.wav")
    wait_for(lambda: audio.record_seconds > 0)
    stream = audio._capture_stream
    stream.stop_stream()
    wait_for(lambda: not audio.recording and not audio.replay_enabled)
    assert audio.last_error
    with wave.open(str(tmp_path / "failure.wav")) as reader:
        assert reader.getnframes() > 0


def test_refresh_reinitializes_backend_and_clears_old_device_streams(audio, monkeypatch):
    previous = audio._p
    replacement = FakeBackend()
    replacement.devices.append(dict(replacement.devices[0], index=3, name="New USB speakers"))
    monkeypatch.setattr(engine.pa, "PyAudio", lambda: replacement)
    audio.start_replay(2)
    audio.start_output(0, None)
    audio.refresh_devices()
    assert previous.terminated
    assert audio._p is replacement
    assert [device.id for device in audio.outputs()] == [0, 3]
    assert not audio.replay_enabled and audio.replay_seconds == 0
    assert audio._capture_stream is None and audio._output_stream is None
    assert audio.last_error is None


def test_refresh_during_recording_preserves_recording_and_replay(audio, tmp_path):
    previous = audio._p
    audio.start_replay(2)
    audio.start_recording(2, tmp_path / "protected.wav")
    with pytest.raises(ValueError):
        audio.refresh_devices()
    assert audio._p is previous and not previous.terminated
    assert audio.recording and audio.replay_enabled
    wait_for(lambda: audio.record_seconds > 0)


def test_failed_device_refresh_reports_error_and_can_be_retried(audio, monkeypatch):
    previous = audio._p

    def unavailable():
        raise OSError("synthetic enumeration failure")

    monkeypatch.setattr(engine.pa, "PyAudio", unavailable)
    with pytest.raises(RuntimeError, match="synthetic enumeration failure"):
        audio.refresh_devices()
    assert previous.terminated and audio._p is None
    with pytest.raises(RuntimeError):
        audio.outputs()
    monkeypatch.setattr(engine.pa, "PyAudio", FakeBackend)
    audio.refresh_devices()
    assert audio.last_error is None
    assert [device.id for device in audio.outputs()] == [0]


def test_realtime_mic_conversion_runs_outside_callbacks_and_reuses_processor_on_device_restart(audio):
    class Processor:
        def __init__(self):
            self.calls = []
            self.closed = False

        def process(self, data, rate, cancel):
            self.calls.append(current_thread().name)
            return -data * 0.5, rate

        def close(self):
            self.closed = True

    processor = Processor()
    audio.set_mic_processor(processor)
    audio.start_output(0, 1)
    wait_for(lambda: audio.mic_voice_state == "active" and audio.mic_peak > 0.02)
    assert set(processor.calls) == {"SoundDeck voice conversion"}
    assert audio.mic_voice_error is None
    assert audio.mic_voice_dropped_chunks == 0
    assert any(np.frombuffer(raw, np.float32).min() < -0.02 for raw in audio._output_stream.output)
    voice = audio._mic_voice_stream
    audio.stop_output()
    assert not voice._thread.is_alive()
    assert audio.mic_voice_state == "stopped"
    assert not processor.closed
    previous = len(processor.calls)
    audio.start_output(0, 1)
    wait_for(lambda: len(processor.calls) > previous and audio.mic_voice_state == "active")
    audio.set_mic_processor(None)
    assert audio.mic_voice_state == "disabled"
    wait_for(lambda: audio.mic_peak > 0.07)


def test_realtime_processor_failure_mutes_microphone_but_clip_playback_continues(audio):
    class Broken:
        def process(self, data, rate, cancel):
            raise RuntimeError("synthetic missing model")

    audio.set_mic_processor(Broken())
    audio.start_output(0, 1)
    audio.play_clip(np.full((48000, 2), 0.2, np.float32), 48000)
    wait_for(lambda: audio.mic_voice_state == "error")
    assert "missing model" in audio.mic_voice_error
    assert "静音" in audio.last_error
    wait_for(lambda: audio.output_peak > 0.19)
    assert audio.mic_peak == 0 and audio._mic_frames == 0
    assert audio.playing


def test_processor_switch_cancels_old_result_without_holding_callback_lock(audio):
    class Waiting:
        def __init__(self):
            self.entered = Event()
            self.lock_free_during_cancel = False

        def process(self, data, rate, cancel):
            self.entered.set()
            assert cancel.wait(1)
            self.lock_free_during_cancel = audio._lock.acquire(timeout=0.2)
            if self.lock_free_during_cancel:
                audio._lock.release()
            return np.full_like(data, 0.9), rate

    class NewVoice:
        def process(self, data, rate, cancel):
            return -data, rate

    first = Waiting()
    audio.set_mic_processor(first)
    audio.start_output(0, 1)
    assert first.entered.wait(1)
    old_voice = audio._mic_voice_stream
    # Even while inference is blocked, a playback callback remains immediate.
    before = monotonic()
    block, status = audio._output_callback(None, 1024, {}, 0)
    assert monotonic() - before < 0.05
    assert status == engine.pa.paContinue
    np.testing.assert_array_equal(np.frombuffer(block, np.float32), 0)
    audio.set_mic_processor(NewVoice())
    assert first.lock_free_during_cancel
    assert not old_voice._thread.is_alive()
    wait_for(lambda: audio.mic_voice_state == "active" and audio.mic_peak > 0.07)
    assert not any(np.frombuffer(raw, np.float32).max() > 0.2 for raw in audio._output_stream.output)


def test_disconnected_microphone_cancels_inflight_voice_conversion(audio):
    class Waiting:
        def __init__(self):
            self.entered = Event()
            self.cancelled = Event()

        def process(self, data, rate, cancel):
            self.entered.set()
            assert cancel.wait(1)
            self.cancelled.set()
            return data, rate

    processor = Waiting()
    audio.set_mic_processor(processor)
    audio.start_output(0, 1)
    assert processor.entered.wait(1)
    voice = audio._mic_voice_stream
    audio._mic_stream.stop_stream()
    assert processor.cancelled.wait(1)
    wait_for(lambda: not voice._thread.is_alive())
    assert audio.mic_peak == 0
    assert audio._mic_frames == 0
    assert "麦克风" in audio.last_error
