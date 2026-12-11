"""Manual synthetic WASAPI packets; these tests never open a real audio device."""

from threading import Event, current_thread
from time import monotonic, sleep
from types import SimpleNamespace
import wave

import numpy as np
import pytest
from scipy.signal import firwin, upfirdn

from sounddeck import engine


def wait_for(predicate, timeout=2):
    deadline = monotonic() + timeout
    while not predicate():
        if monotonic() >= deadline:
            raise AssertionError("Synthetic relay did not reach the expected state")
        sleep(0.005)


class ManualStream:
    def __init__(self, backend, **settings):
        self.backend = backend
        self.settings = settings
        self.active = False
        self.closed = False

    def start_stream(self):
        if self.backend.fail_capture and self.settings.get("input_device_index") == 2:
            raise OSError("synthetic loopback start failure")
        self.active = True

    def stop_stream(self):
        self.active = False

    def close(self):
        self.closed = True
        self.active = False

    def is_active(self):
        return self.active

    def push(self, data, status=0):
        assert self.active
        width = 2 if self.settings["format"] == 16 else 4
        frames = len(data) // (self.settings["channels"] * width)
        result = self.settings["stream_callback"](data, frames, {}, status)
        if result[1] != 0:
            self.active = False
        return result


class ManualBackend:
    def __init__(self):
        def device(index, name, rate, inputs=0, outputs=0, loopback=False):
            return dict(index=index, name=name, hostApi=0, maxInputChannels=inputs,
                        maxOutputChannels=outputs, defaultSampleRate=rate, isLoopbackDevice=loopback)
        self.devices = [
            device(0, "Synthetic speakers", 44100, outputs=2),
            device(1, "Synthetic real microphone", 48000, inputs=1),
            device(2, "Synthetic speakers [Loopback]", 44100, inputs=2, loopback=True),
            device(3, "VoiceMeeter Input (synthetic voice route)", 48000, outputs=2),
            device(4, "VoiceMeeter Input (synthetic voice route) [Loopback]", 48000, inputs=2, loopback=True),
            device(5, "Synthetic headphones", 48000, outputs=1),
            device(6, "Synthetic headphones [Loopback]", 48000, inputs=1, loopback=True),
        ]
        self.streams = []
        self.terminated = False
        self.fail_capture = False

    def get_device_info_by_index(self, index):
        return self.devices[index]

    def get_device_count(self):
        return len(self.devices)

    def get_host_api_info_by_type(self, _kind):
        return dict(index=0)

    def get_wasapi_loopback_analogue_by_index(self, index):
        return self.devices[{0: 2, 3: 4, 5: 6}[index]]

    def open(self, **settings):
        stream = ManualStream(self, **settings)
        self.streams.append(stream)
        return stream

    def terminate(self):
        self.terminated = True


@pytest.fixture
def audio(monkeypatch):
    monkeypatch.setattr(engine, "pa", SimpleNamespace(
        PyAudio=ManualBackend, paFloat32=32, paInt16=16, paWASAPI=13,
        paContinue=0, paComplete=1, paAbort=2, paInputOverflow=2, paOutputUnderflow=4))
    instance = engine.AudioEngine()
    yield instance
    instance.close()


def read_output(audio, frames):
    raw, status = audio._output_callback(None, frames, {}, 0)
    assert status == engine.pa.paContinue
    return np.frombuffer(raw, np.float32).reshape(-1, audio._output_channels)


def test_relay_is_independent_of_replay_and_recording_and_resamples_packet_boundaries(audio, monkeypatch):
    calls = []
    original = engine._StreamingResampler.process

    def process(resampler, data):
        calls.append(current_thread().name)
        return original(resampler, data)

    monkeypatch.setattr(engine._StreamingResampler, "process", process)
    audio.start_output(3, None)
    audio.start_system_relay(2, 0.5)
    source = np.column_stack((
        9000 * np.sin(2 * np.pi * 440 * np.arange(4410) / 44100),
        5000 * np.sin(2 * np.pi * 880 * np.arange(4410) / 44100),
    )).astype(np.int16)
    cuts = (0, 1, 63, 1048, 2001, 4100, 4410)
    for first, last in zip(cuts, cuts[1:]):
        audio._capture_stream.push(source[first:last].tobytes())
    wait_for(lambda: audio._system_relay_frames == 4800)
    result = read_output(audio, 4800)
    # Compare the complete causal FIR signal against scipy's independent
    # upfirdn implementation, including leading latency and arbitrary splits.
    coefficients = firwin(32 * 160 + 1, 1 / 160, window=("kaiser", 8.6)) * 160
    expected = upfirdn(coefficients, source.astype(np.float32) / 32768,
                      up=160, down=147, axis=0)[:4800] * 0.5
    np.testing.assert_allclose(result, expected, atol=1e-7)
    assert set(calls) == {"SoundDeck capture"}
    assert audio.system_relay_enabled and audio.system_relay_peak > 0.2
    assert not audio.replay_enabled and not audio.recording
    assert audio._writer is None and audio._replay_buffer is None
    np.testing.assert_array_equal(read_output(audio, 64), 0)
    assert audio.system_relay_peak == 0


def test_relay_channel_conversion_mix_gains_and_linked_limiter(audio):
    audio.start_output(3, None)
    audio.start_system_relay(6, 2.0)
    source = np.full((64, 1), 16384, np.int16)
    audio._capture_stream.push(source.tobytes())
    wait_for(lambda: audio._system_relay_frames == 64)
    audio._mic_blocks.append(np.full((64, 2), 0.2, np.float32))
    audio._mic_frames = 64
    audio.play_clip(np.full((64, 2), 0.3, np.float32), 48000)
    result = read_output(audio, 64)
    assert audio.last_mix_peak == pytest.approx(1.5)
    np.testing.assert_allclose(result, 0.98, atol=1e-7)
    assert audio.limited
    assert audio.system_relay_peak == pytest.approx(0.5)
    assert audio.mic_peak == pytest.approx(0.2)
    audio.set_system_relay_gain(0)
    audio._capture_stream.push(source.tobytes())
    wait_for(lambda: audio._system_relay_frames == 64)
    np.testing.assert_array_equal(read_output(audio, 64), 0)


def test_relay_preserves_stereo_to_mono_average_on_a_mono_voice_output(audio):
    audio.start_output(5, None)
    audio.start_system_relay(4)
    source = np.tile(np.array([[12000, -4000]], np.int16), (80, 1))
    audio._capture_stream.push(source.tobytes())
    wait_for(lambda: audio._system_relay_frames == 80)
    np.testing.assert_array_equal(read_output(audio, 80), 4000 / 32768)


def test_relay_output_queue_is_bounded_and_keeps_exact_latest_frames(audio):
    audio.start_output(3, None)
    audio.start_system_relay(6)
    source = np.arange(14000, dtype=np.int16)[:, None]
    audio._capture_stream.push(source.tobytes())
    limit = int(48000 * 0.2)
    wait_for(lambda: audio._system_relay_frames == limit)
    result = read_output(audio, limit)
    np.testing.assert_array_equal(result[:, 0], source[-limit:, 0].astype(np.float32) / 32768)
    np.testing.assert_array_equal(result[:, 0], result[:, 1])
    assert audio._system_relay_frames == 0


def test_idle_loopback_pads_silence_and_discards_old_fir_history(audio):
    audio.start_output(3, None)
    audio.start_system_relay(2)
    audio._capture_stream.push(np.full((441, 2), 12000, np.int16).tobytes())
    wait_for(lambda: audio._system_relay_frames == 480)
    assert np.max(read_output(audio, 480)) > 0.3
    wait_for(lambda: audio._system_relay_needs_reset)
    np.testing.assert_array_equal(read_output(audio, 64), 0)
    assert audio.system_relay_enabled
    audio._capture_stream.push(bytes(64 * 2 * 2))
    wait_for(lambda: audio._system_relay_frames == 70)
    np.testing.assert_array_equal(read_output(audio, 70), 0)


def test_old_capture_backlog_and_prior_enable_session_are_not_sent(audio, monkeypatch):
    audio.start_output(3, None)
    audio.start_system_relay(6)
    started = audio._system_relay_started
    source = np.full((64, 1), 12000, np.int16).tobytes()
    audio._publish_system_relay(source, 1, started - 0.001)
    assert audio._system_relay_frames == 0
    audio._publish_system_relay(source, 1, started)
    assert audio._system_relay_frames == 64
    monkeypatch.setattr(engine, "monotonic", lambda: started + 1)
    audio._publish_system_relay(source, 1, started)
    assert audio._system_relay_frames == 0
    assert audio.system_relay_enabled
    np.testing.assert_array_equal(read_output(audio, 64), 0)
    audio._publish_system_relay(source, 1, started + 1)
    np.testing.assert_array_equal(read_output(audio, 64), 12000 / 32768)


def test_relay_shares_one_capture_with_recording_replay_and_stops_only_after_final_consumer(audio, tmp_path):
    audio.start_output(3, None)
    audio.start_system_relay(2)
    capture = audio._capture_stream
    audio.start_replay(2)
    audio.start_recording(2, tmp_path / "shared.wav")
    assert audio._capture_stream is capture
    assert len([s for s in audio._p.streams if s.settings.get("input_device_index") == 2]) == 1
    capture.push(np.full((441, 2), 6000, np.int16).tobytes())
    wait_for(lambda: audio.record_seconds > 0)
    audio.stop_replay()
    assert audio._capture_stream is capture and audio.system_relay_enabled and audio.recording
    audio.stop_recording()
    assert audio._capture_stream is capture and audio.system_relay_enabled
    with wave.open(str(tmp_path / "shared.wav")) as reader:
        assert reader.getnframes() >= 441
    audio.stop_system_relay()
    assert capture.closed and audio._capture_stream is None
    assert audio._system_relay_frames == 0 and audio.system_relay_peak == 0


@pytest.mark.parametrize("remaining", ["replay", "recording"])
def test_stopping_relay_preserves_another_capture_consumer(audio, tmp_path, remaining):
    audio.start_output(3, None)
    audio.start_system_relay(2)
    if remaining == "replay":
        audio.start_replay(2)
    else:
        audio.start_recording(2, tmp_path / "remaining.wav")
    capture = audio._capture_stream
    audio.stop_system_relay()
    assert not audio.system_relay_enabled and capture.active
    capture.push(np.full((100, 2), 8000, np.int16).tobytes())
    if remaining == "replay":
        wait_for(lambda: audio._replay_buffer.frames >= 100)
    else:
        wait_for(lambda: audio.record_seconds > 0)
    np.testing.assert_array_equal(read_output(audio, 100), 0)


def test_recording_duration_cap_does_not_stop_live_relay(audio, tmp_path):
    audio.start_output(3, None)
    audio.start_system_relay(6)
    audio.MAX_RECORD_SECONDS = 1
    audio.start_recording(6, tmp_path / "cap.wav")
    audio._capture_stream.push(np.full((48000, 1), 4000, np.int16).tobytes())
    wait_for(lambda: not audio.recording)
    assert audio.system_relay_enabled and audio._capture_stream.active
    assert audio._system_relay_frames <= 9600


def test_cancelled_resample_result_cannot_reenter_mix_or_block_callback_lock(audio, monkeypatch):
    entered, release = Event(), Event()
    original = engine._StreamingResampler.process

    def waiting(resampler, data):
        entered.set()
        assert release.wait(1)
        assert audio._lock.acquire(timeout=0.2)
        audio._lock.release()
        return original(resampler, data)

    monkeypatch.setattr(engine._StreamingResampler, "process", waiting)
    audio.start_output(3, None)
    audio.start_replay(2)
    audio.start_system_relay(2)
    audio._capture_stream.push(np.full((100, 2), 16000, np.int16).tobytes())
    assert entered.wait(1)
    audio.stop_system_relay()
    np.testing.assert_array_equal(read_output(audio, 64), 0)
    release.set()
    wait_for(lambda: audio._replay_buffer.frames >= 100)
    assert audio._system_relay_frames == 0 and not audio.system_relay_enabled
    assert audio._capture_stream.active


def test_loopback_of_voice_output_is_rejected_before_stream_open(audio):
    with pytest.raises(RuntimeError, match="启动语音输出"):
        audio.start_system_relay(2)
    audio.start_output(3, None)
    count = len(audio._p.streams)
    with pytest.raises(ValueError, match="同一个端点"):
        audio.start_system_relay(4)
    assert len(audio._p.streams) == count
    assert not audio.system_relay_enabled and audio.system_relay_error
    assert audio._output_stream.active


@pytest.mark.parametrize("identity", ["name", "endpoint_id", "index"])
def test_route_guard_uses_endpoint_identity_when_backend_analogue_is_unavailable(audio, monkeypatch, identity):
    def missing(_index):
        raise LookupError("synthetic unavailable analogue")
    monkeypatch.setattr(audio._p, "get_wasapi_loopback_analogue_by_index", missing)
    output = dict(audio._p.devices[3])
    loopback = dict(audio._p.devices[4])
    if identity == "endpoint_id":
        output[identity] = loopback[identity] = "same synthetic endpoint"
        loopback["name"] = "Different cached name"
    elif identity == "index":
        loopback["index"] = output["index"]
        loopback["name"] = "Different cached name"
    else:
        loopback["name"] = "  VOICEMEETER Input (synthetic voice route)   [Loopback]  "
    assert audio._same_loopback_output(loopback, output)
    assert not audio._same_loopback_output(audio._p.devices[2], output)


def test_output_route_change_to_captured_endpoint_mutes_and_rejects_before_open(audio):
    audio.start_output(3, None)
    audio.start_system_relay(2)
    capture = audio._capture_stream
    original_output = audio._output_stream
    count = len(audio._p.streams)
    with pytest.raises(ValueError, match="反馈"):
        audio.start_output(0, None)
    assert audio._output_stream is original_output and original_output.active
    assert len(audio._p.streams) == count and capture.closed
    assert not audio.system_relay_enabled and audio._system_relay_frames == 0
    assert "静音" in audio.system_relay_error


def test_safe_output_change_clears_old_queue_and_requires_explicit_reenable(audio):
    audio.start_output(3, None)
    audio.start_system_relay(2)
    audio._capture_stream.push(np.full((64, 2), 10000, np.int16).tobytes())
    wait_for(lambda: audio._system_relay_frames > 0)
    capture = audio._capture_stream
    audio.start_output(5, None)
    assert capture.closed and not audio.system_relay_enabled
    assert audio._system_relay_frames == 0 and audio.system_relay_peak == 0
    np.testing.assert_array_equal(read_output(audio, 64), 0)


def test_source_change_conflicts_are_rejected_without_killing_shared_capture(audio, tmp_path):
    audio.start_output(3, None)
    audio.start_replay(2)
    with pytest.raises(ValueError, match="相同来源"):
        audio.start_system_relay(6)
    audio.start_system_relay(2)
    capture = audio._capture_stream
    with pytest.raises(ValueError, match="系统声音转送"):
        audio.start_replay(6)
    with pytest.raises(ValueError, match="必须"):
        audio.start_recording(6, tmp_path / "different.wav")
    assert audio.system_relay_enabled and audio.replay_enabled and capture.active
    assert audio._capture_stream is capture


@pytest.mark.parametrize("failure", ["overflow", "disconnect", "malformed"])
def test_capture_error_mutes_clears_and_allows_relay_restart(audio, failure):
    audio.start_output(3, None)
    audio.start_system_relay(6)
    capture = audio._capture_stream
    capture.push(np.full((64, 1), 10000, np.int16).tobytes())
    wait_for(lambda: audio._system_relay_frames == 64)
    if failure == "overflow":
        capture.push(bytes(128), engine.pa.paInputOverflow)
    elif failure == "disconnect":
        capture.stop_stream()
    else:
        capture.push(b"unaligned")
    wait_for(lambda: not audio.system_relay_enabled)
    assert audio._system_relay_frames == 0 and audio.system_relay_peak == 0
    assert audio.system_relay_error and "静音" in audio.system_relay_error
    np.testing.assert_array_equal(read_output(audio, 64), 0)
    if failure != "overflow":
        wait_for(lambda: not audio._capture_thread.is_alive())
    audio.start_system_relay(6)
    assert audio.system_relay_enabled and audio.system_relay_error is None


def test_capture_start_failure_releases_handle_and_never_enables_relay(audio):
    audio.start_output(3, None)
    audio._p.fail_capture = True
    with pytest.raises(RuntimeError, match="synthetic loopback start failure"):
        audio.start_system_relay(2)
    assert not audio.system_relay_enabled and audio._capture_stream is None
    assert audio.system_relay_error and audio._system_relay_frames == 0
    assert audio._p.streams[-1].closed and audio._output_stream.active


def test_stopped_output_status_poll_mutes_relay_and_closes_its_capture(audio):
    audio.start_output(3, None)
    audio.start_system_relay(6)
    capture = audio._capture_stream
    audio._output_stream.stop_stream()
    assert audio.last_error
    assert capture.closed and not audio.system_relay_enabled
    assert audio.system_relay_error and audio._system_relay_frames == 0


def test_stop_relay_keeps_clip_and_converted_real_microphone_working(audio):
    class Processor:
        history_seconds = 0.04
        overlap_seconds = 0.01

        def __init__(self):
            self.calls = []

        def process(self, data, rate, cancel):
            self.calls.append((current_thread().name, np.max(np.abs(data))))
            return -data, rate

    processor = Processor()
    audio.set_mic_processor(processor)
    audio.start_output(3, 1)
    audio.start_system_relay(6)
    audio.play_clip(np.full((48000, 2), 0.2, np.float32), 48000)
    microphone, conversion = audio._mic_stream, audio._mic_voice_stream
    audio._capture_stream.push(np.full((64, 1), 24000, np.int16).tobytes())
    microphone.push(np.full((14400, 1), 0.1, np.float32).tobytes())
    wait_for(lambda: audio.mic_voice_state == "active" and audio._mic_frames > 0)
    assert all(name == "SoundDeck voice conversion" and peak < 0.11 for name, peak in processor.calls)
    audio.stop_system_relay()
    assert audio._mic_stream is microphone and audio._mic_voice_stream is conversion
    assert microphone.active and conversion._thread.is_alive() and audio.playing
    result = read_output(audio, 960)
    assert np.max(result) <= 0.2 + 1e-7 and np.min(result) >= 0.09
    assert audio.mic_peak > 0.09 and audio.system_relay_peak == 0
    audio.stop_output()
    assert not conversion._thread.is_alive()


def test_close_and_refresh_cancel_relay_without_stale_audio_or_workers(audio):
    audio.start_output(3, None)
    audio.start_system_relay(6)
    capture, worker = audio._capture_stream, audio._capture_thread
    audio.refresh_devices()
    assert capture.closed and not worker.is_alive()
    assert not audio.system_relay_enabled and audio._system_relay_frames == 0
    audio.start_output(3, None)
    audio.start_system_relay(6)
    capture, worker = audio._capture_stream, audio._capture_thread
    audio.close()
    audio.close()
    assert capture.closed and not worker.is_alive() and audio._p.terminated
    assert not audio.system_relay_enabled and audio._system_relay_frames == 0


@pytest.mark.parametrize("gain", [-1, float("nan"), float("inf")])
def test_invalid_relay_gain_cannot_change_live_gain_or_open_capture(audio, gain):
    audio.start_output(3, None)
    with pytest.raises(ValueError):
        audio.start_system_relay(6, gain)
    assert audio._capture_stream is None
    audio.start_system_relay(6, 0.75)
    with pytest.raises(ValueError):
        audio.set_system_relay_gain(gain)
    assert audio._system_relay_gain == 0.75 and audio.system_relay_enabled
