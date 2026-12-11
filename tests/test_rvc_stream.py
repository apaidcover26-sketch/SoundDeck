"""Synthetic streaming conversion tests; no real models or audio devices."""

from threading import Event, current_thread
from time import monotonic, sleep

import numpy as np
import pytest
from scipy.signal import resample_poly

from sounddeck.voice_stream import MicVoiceStream


def wait_for(predicate, timeout=2):
    deadline = monotonic() + timeout
    while not predicate():
        if monotonic() >= deadline:
            raise AssertionError("Synthetic voice stream did not reach expected state")
        sleep(0.002)


class IdentityProcessor:
    def __init__(self):
        self.windows = []
        self.threads = []
        self.closed = False

    def process(self, audio, sample_rate, cancel):
        self.windows.append(audio.copy())
        self.threads.append(current_thread().name)
        return audio, sample_rate

    def close(self):
        self.closed = True


def test_stream_context_overlap_preserve_timeline_without_duplicate_samples():
    processor = IdentityProcessor()
    output = []
    stream = MicVoiceStream(processor, 8000, 2, output.append)
    source = np.random.default_rng(15).normal(0, 0.1, (5 * stream.hop_frames + stream.overlap_frames, 2)).astype(np.float32)
    try:
        first = stream.hop_frames + stream.overlap_frames
        stream.submit(source[:first])
        wait_for(lambda: len(output) == 1)
        cursor = first
        for expected in range(2, 6):
            stream.submit(source[cursor:cursor + stream.hop_frames])
            cursor += stream.hop_frames
            wait_for(lambda: len(output) == expected)
        actual = np.concatenate(output)
        assert len(actual) == 5 * stream.hop_frames
        # Initial fade is intentional. Every later sample appears exactly once
        # in order, including the overlapping context from adjacent windows.
        np.testing.assert_allclose(actual[stream.overlap_frames:], source[stream.overlap_frames:len(actual)], atol=3e-8)
        np.testing.assert_allclose(actual[:stream.overlap_frames], source[:stream.overlap_frames] * stream._fade, atol=3e-8)
        np.testing.assert_array_equal(processor.windows[0][:stream.history_frames], 0)
        np.testing.assert_array_equal(processor.windows[1][:stream.history_frames],
                                      np.concatenate((np.zeros((stream.history_frames - stream.hop_frames, 2), np.float32),
                                                      source[:stream.hop_frames])))
        assert stream.status.state == "active"
        assert stream.status.dropped_chunks == 0
        assert set(processor.threads) == {"SoundDeck voice conversion"}
    finally:
        stream.stop()
    assert not stream._thread.is_alive()
    assert not processor.closed  # The app/backend owns model lifetime.


def test_model_rate_and_mono_output_are_aligned_to_device_stereo():
    class HalfRateProcessor:
        def process(self, audio, sample_rate, cancel):
            return resample_poly(audio.mean(axis=1), 1, 2), sample_rate // 2

    output = []
    stream = MicVoiceStream(HalfRateProcessor(), 16000, 2, output.append)
    source = (0.2 * np.sin(2 * np.pi * 500 * np.arange(stream.hop_frames + stream.overlap_frames) / 16000)).astype(np.float32)
    try:
        stream.submit(np.repeat(source[:, None], 2, axis=1))
        wait_for(lambda: len(output) == 1)
        assert output[0].shape == (stream.hop_frames, 2)
        assert output[0].dtype == np.float32
        np.testing.assert_array_equal(output[0][:, 0], output[0][:, 1])
        np.testing.assert_allclose(output[0][stream.overlap_frames + 32:-32, 0],
                                   source[stream.overlap_frames + 32:stream.hop_frames - 32], atol=0.001)
    finally:
        stream.stop()


def test_non_equal_model_length_is_padded_or_cropped_at_window_boundary():
    stream = MicVoiceStream(IdentityProcessor(), 8000, 1, lambda _block: None)
    try:
        short = np.full((stream.window_frames - 5, 1), 0.25, np.float32)
        aligned = stream._align(short, 8000)
        assert aligned.shape == (stream.window_frames, 1)
        np.testing.assert_array_equal(aligned[:-5], 0.25)
        np.testing.assert_array_equal(aligned[-5:], 0)
        long = np.arange(stream.window_frames + 7, dtype=np.float32)
        np.testing.assert_array_equal(stream._align(long, 8000)[:, 0], long[:stream.window_frames])
    finally:
        stream.stop()


def test_slow_inference_discards_old_windows_and_never_accumulates_unbounded_audio():
    class SlowProcessor(IdentityProcessor):
        def __init__(self):
            super().__init__()
            self.entered = Event()
            self.release = Event()

        def process(self, audio, sample_rate, cancel):
            if not self.windows:
                self.entered.set()
                while not self.release.wait(0.005):
                    if cancel.is_set():
                        return audio, sample_rate
            return super().process(audio, sample_rate, cancel)

    processor = SlowProcessor()
    output = []
    stream = MicVoiceStream(processor, 8000, 1, output.append)
    total = 20 * stream.hop_frames + stream.overlap_frames
    source = (np.arange(total, dtype=np.float32) / total * 0.8)[:, None]
    try:
        initial = stream.hop_frames + stream.overlap_frames
        stream.submit(source[:initial])
        assert processor.entered.wait(1)
        stream.submit(source[initial:])
        assert stream.status.queued_chunks == 2
        assert stream.status.dropped_chunks == 17
        assert stream.status.state == "overloaded"
        assert stream.buffered_frames <= stream.history_frames + stream.hop_frames + stream.overlap_frames + 2 * stream.window_frames
        processor.release.set()
        wait_for(lambda: len(output) == 3)
        # The last two windows represent recent input, not an 18-block backlog.
        np.testing.assert_allclose(output[1][stream.overlap_frames:],
                                   source[18 * stream.hop_frames + stream.overlap_frames:19 * stream.hop_frames], atol=1e-7)
        np.testing.assert_allclose(output[2], source[19 * stream.hop_frames:20 * stream.hop_frames], atol=1e-7)
        # A gap fades the recent window from silence, not from an unrelated old tail.
        np.testing.assert_allclose(output[1][:stream.overlap_frames],
                                   source[18 * stream.hop_frames:18 * stream.hop_frames + stream.overlap_frames] * stream._fade, atol=1e-7)
        # Once real-time processing catches up, keep the historical drop count
        # but recover the current status instead of warning forever.
        for number in (21, 22):
            stream.submit(np.full((stream.hop_frames, 1), 0.4, np.float32))
            wait_for(lambda: len(output) == number - 17)
        assert stream.status.state == "active"
        assert stream.status.dropped_chunks == 17
    finally:
        stream.stop()


def test_cancellation_joins_worker_and_discards_inflight_result():
    class Cancellable:
        def __init__(self):
            self.entered = Event()
            self.cancelled = Event()

        def process(self, audio, sample_rate, cancel):
            self.entered.set()
            assert cancel.wait(1)
            self.cancelled.set()
            return np.ones_like(audio), sample_rate

    processor = Cancellable()
    output = []
    stream = MicVoiceStream(processor, 8000, 1, output.append)
    stream.submit(np.ones((stream.hop_frames + stream.overlap_frames, 1), np.float32))
    assert processor.entered.wait(1)
    before = monotonic()
    stream.stop()
    assert monotonic() - before < 0.5
    assert processor.cancelled.is_set()
    assert not stream._thread.is_alive()
    assert not output
    assert not stream.submit(np.zeros((10, 1), np.float32))


@pytest.mark.parametrize("failure", ["exception", "empty", "nan", "bad_rate", "complex"])
def test_processor_failure_is_reported_and_no_original_voice_is_emitted(failure):
    class Broken:
        def process(self, audio, sample_rate, cancel):
            if failure == "exception":
                raise RuntimeError("synthetic bad model")
            if failure == "empty":
                return np.zeros((0, 1), np.float32), sample_rate
            if failure == "nan":
                return np.full_like(audio, np.nan), sample_rate
            if failure == "bad_rate":
                return audio, 0
            return audio.astype(np.complex64), sample_rate

    output, statuses = [], []
    stream = MicVoiceStream(Broken(), 8000, 1, output.append, statuses.append)
    try:
        stream.submit(np.ones((stream.hop_frames + stream.overlap_frames, 1), np.float32))
        wait_for(lambda: stream.status.state == "error")
        assert stream.status.error and "静音" in stream.status.error
        assert statuses[-1].state == "error"
        assert not output
        assert not stream.submit(np.ones((1600, 1), np.float32))
    finally:
        stream.stop()


def test_partial_packets_do_not_run_inference_until_future_overlap_is_available():
    processor = IdentityProcessor()
    output = []
    stream = MicVoiceStream(processor, 8000, 1, output.append)
    try:
        stream.submit(np.ones((stream.hop_frames, 1), np.float32))
        assert stream.status.state == "warming"
        assert not processor.windows and not output
        stream.submit(np.ones((stream.overlap_frames, 1), np.float32))
        wait_for(lambda: len(output) == 1)
        assert len(output[0]) == stream.hop_frames
    finally:
        stream.stop()
