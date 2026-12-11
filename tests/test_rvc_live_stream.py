"""Streaming live-voice path: bare hops, rolling backend state, no real models."""

from threading import Event
from time import monotonic, sleep

import numpy as np
import pytest

from sounddeck.effects import EffectSettings
from sounddeck.rvc_backend import RVCError
from sounddeck.rvc_models import RvcSettings
from sounddeck.rvc_service import LiveProcessor, RvcService
from sounddeck import rvc_service
from sounddeck.voice_stream import MicVoiceStream

from test_rvc_backend import backend


def wait_for(predicate, timeout=2):
    deadline = monotonic() + timeout
    while not predicate():
        if monotonic() >= deadline:
            raise AssertionError("Synthetic voice stream did not reach expected state")
        sleep(0.002)


class StreamingProcessor:
    streaming = True
    stream_hop_seconds = 0.16

    def __init__(self):
        self.calls = []
        self.windows = 0

    def process(self, audio, sample_rate, cancel):
        self.windows += 1
        return audio, sample_rate

    def process_block(self, block, sample_rate, cancel, gap=False):
        self.calls.append((len(block), gap))
        return block.mean(axis=1, keepdims=True) * 0.5, sample_rate


def test_streaming_processor_receives_bare_hops_and_output_is_not_crossfaded():
    processor = StreamingProcessor()
    output = []
    stream = MicVoiceStream(processor, 8000, 2, output.append, history_seconds=1.2, overlap_seconds=0.04)
    assert stream.streaming
    assert (stream.hop_frames, stream.history_frames, stream.overlap_frames) == (1280, 0, 0)
    source = np.random.default_rng(3).normal(0, 0.1, (4 * 1280, 2)).astype(np.float32)
    try:
        # Uneven device packets: only complete hops reach the processor.
        stream.submit(source[:1000])
        assert not processor.calls
        for start in range(1000, len(source), 700):
            stream.submit(source[start:start + 700])
            # A microphone never delivers faster than real time; without this
            # pause the bounded queue would rightly drop the oldest hops.
            wait_for(lambda: stream.status.queued_chunks == 0)
        wait_for(lambda: len(output) == 4)
        actual = np.concatenate(output)
        expected = np.repeat(source.mean(axis=1, keepdims=True) * 0.5, 2, axis=1)
        np.testing.assert_allclose(actual, expected, atol=1e-7)
        # Only the first block starts a new timeline.
        assert processor.calls == [(1280, True), (1280, False), (1280, False), (1280, False)]
        assert processor.windows == 0
        assert stream.status.state == "active" and stream.status.dropped_chunks == 0
    finally:
        stream.stop()


def test_unsupported_device_rate_keeps_the_windowed_path():
    processor = StreamingProcessor()
    stream = MicVoiceStream(processor, 22050, 1, lambda _block: None)
    try:
        assert not stream.streaming
        assert stream.history_frames == round(0.4 * 22050)
        stream.submit(np.zeros((stream.hop_frames + stream.overlap_frames, 1), np.float32))
        wait_for(lambda: processor.windows == 1)
        assert not processor.calls
    finally:
        stream.stop()


def test_dropped_hops_are_reported_to_the_processor_as_a_gap():
    class Slow(StreamingProcessor):
        def __init__(self):
            super().__init__()
            self.entered, self.release = Event(), Event()

        def process_block(self, block, sample_rate, cancel, gap=False):
            if not self.calls:
                self.entered.set()
                while not self.release.wait(0.005):
                    if cancel.is_set():
                        break
            return super().process_block(block, sample_rate, cancel, gap)

    processor = Slow()
    output = []
    stream = MicVoiceStream(processor, 8000, 1, output.append)
    try:
        stream.submit(np.zeros((1280, 1), np.float32))
        assert processor.entered.wait(1)
        stream.submit(np.zeros((6 * 1280, 1), np.float32))
        assert stream.status.dropped_chunks == 4
        processor.release.set()
        wait_for(lambda: len(output) == 3)
        assert [gap for _, gap in processor.calls] == [True, True, False]
    finally:
        stream.stop()


def test_backend_stream_round_trip_and_validation(tmp_path):
    client, settings = backend(tmp_path)
    try:
        block = np.linspace(-0.5, 0.5, 5120, dtype=np.float32)
        audio, details = client.stream(block, 32000, settings, reset=True)
        assert audio.shape == (5120, 1) and audio.dtype == np.float32
        np.testing.assert_allclose(audio[:, 0], block, atol=1e-7)
        assert details == {"silent": False, "seconds": 0.0}
        for rate, data, params in ((44101, block, settings), (32000, block[:0], settings),
                                   (32000, np.full(8, np.nan, np.float32), settings),
                                   (32000, block, RvcSettings(False, settings.model_path))):
            with pytest.raises(ValueError):
                client.stream(data, rate, params)
        # A worker answering at another rate would shift the capture timeline.
        with pytest.raises(RVCError, match="实时音频格式"):
            client.stream(np.zeros(4800, np.float32), 48000, settings)
    finally:
        client.close()


class FakeStreamBackend:
    def __init__(self, config=None):
        self.info = {"device": "fake"}
        self.streamed, self.converted, self.closed = [], 0, False

    def load_model(self, settings, cancel=None):
        return self.info

    def convert(self, audio, rate, settings, cancel=None):
        self.converted += 1
        return np.asarray(audio, np.float32), rate

    def stream(self, block, rate, settings, cancel=None, *, reset=False):
        assert settings.enabled and np.ndim(block) == 1
        self.streamed.append((len(block), rate, reset))
        return np.asarray(block, np.float32)[:, None] * 0.5, {"silent": False, "seconds": 0.02}

    def close(self):
        self.closed = True


def test_live_processor_streams_mono_blocks_and_tracks_timing():
    fake = FakeStreamBackend()
    live = LiveProcessor("rvc", RvcSettings(True, "voice.pth"), EffectSettings(), fake)
    assert live.streaming
    stereo = np.stack((np.full(7680, 0.2, np.float32), np.full(7680, 0.4, np.float32)), axis=1)
    result, rate = live.process_block(stereo, 48000, Event(), gap=True)
    assert rate == 48000 and result.shape == (7680, 1)
    np.testing.assert_allclose(result, 0.15, atol=1e-7)
    assert fake.streamed == [(7680, 48000, True)] and live.stream_seconds == 0.02
    cancelled = Event()
    cancelled.set()
    with pytest.raises(Exception, match="已停止"):
        live.process_block(stereo, 48000, cancelled)


def test_stream_effects_keep_block_length_and_join_blocks_without_steps():
    fake = FakeStreamBackend()
    live = LiveProcessor("both", RvcSettings(True, "voice.pth"), EffectSettings(preset="低沉"), fake)
    rate, hop = 48000, 7680
    tone = (0.4 * np.sin(2 * np.pi * 220 * np.arange(6 * hop) / rate)).astype(np.float32)
    blocks = [live.process_block(tone[i:i + hop], rate, Event(), gap=i == 0)[0] for i in range(0, len(tone), hop)]
    assert all(block.shape[0] == hop and np.isfinite(block).all() for block in blocks)
    joined = np.concatenate(blocks)[:, 0]
    assert np.abs(joined[2 * hop:]).max() > 0.01
    steps = np.abs(np.diff(joined))
    seams = [steps[k - 1] for k in range(2 * hop, len(joined), hop)]
    # A seam is no rougher than the signal's own sample-to-sample motion.
    assert max(seams) <= steps[2 * hop:].max() + 1e-6
    # A gap discards the held tail instead of blending two different instants.
    live.process_block(tone[:hop], rate, Event(), gap=True)
    assert live._effect_history.shape == (round(live.history_seconds * rate), 1)


def test_prepare_live_warms_the_streaming_path_only():
    created = []

    def factory(config):
        created.append(FakeStreamBackend(config))
        return created[-1]

    service = RvcService(backend_factory=factory)
    try:
        live = service.prepare_live("rvc", RvcSettings(model_path="voice.pth"), EffectSettings())
        assert live.streaming and created[0].converted == 0
        assert created[0].streamed == [(7680, 48000, True)] * 3
    finally:
        service.close()


def test_saved_runtime_from_a_removed_release_falls_back_to_the_bundled_one(tmp_path, monkeypatch):
    bundled = tmp_path / "new"
    (bundled / "hubert").mkdir(parents=True)
    (bundled / "vendor").mkdir()
    for name in ("python.exe", "rmvpe.pt"):
        (bundled / name).write_bytes(b"x")
    defaults = {"python_executable": str(bundled / "python.exe"), "rvc_root": str(bundled / "vendor"),
                "hubert_dir": str(bundled / "hubert"), "rmvpe_path": str(bundled / "rmvpe.pt"),
                "device": "auto", "threads": 4, "request_timeout": 180.0}
    monkeypatch.setattr(rvc_service, "default_runtime", lambda: dict(defaults))
    removed = tmp_path / "old-release"
    saved = {"python_executable": str(removed / "python.exe"), "rvc_root": str(removed / "vendor"),
             "hubert_dir": str(removed / "hubert"), "rmvpe_path": str(removed / "rmvpe.pt"),
             "device": "cpu", "threads": 2}
    service = RvcService(saved, backend_factory=FakeStreamBackend)
    try:
        runtime = service.runtime
        assert {key: runtime[key] for key in defaults if key.endswith(("executable", "root", "dir", "path"))} == \
               {key: value for key, value in defaults.items() if key.endswith(("executable", "root", "dir", "path"))}
        assert runtime["device"] == "cpu" and runtime["threads"] == 2
        # A custom location that still exists is respected.
        custom = tmp_path / "custom-python.exe"
        custom.write_bytes(b"x")
        service.configure(dict(saved, python_executable=str(custom)))
        assert service.runtime["python_executable"] == str(custom)
    finally:
        service.close()
