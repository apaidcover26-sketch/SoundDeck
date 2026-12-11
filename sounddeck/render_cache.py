"""Bounded, thread-safe rendered audio and inexpensive waveform envelopes."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future
from threading import Lock
from typing import Callable, Hashable

import numpy as np


AudioResult = tuple[np.ndarray, int]
_WAVEFORM_SCRATCH_BYTES = 8 * 1024 * 1024


class RenderCache:
    """Keep a small LRU of immutable renders, sharing concurrent calculations.

    A cache miss runs ``factory`` outside the lock. Each result is copied once
    into a contiguous float32 buffer, so making it read-only cannot change the
    factory's source array. Hits return the same read-only buffer without a copy.
    Failed and oversized renders are not retained. ``clear`` starts a new
    generation; already-running callers still receive their result, but their
    old render cannot refill the cache after it has been cleared.

    Hits include callers joining a calculation already in flight. Misses count
    factory invocations. Counters remain cumulative across ``clear`` calls.
    """

    def __init__(self, max_bytes: int = 64 * 1024 * 1024, max_entries: int = 4):
        for name, value in (("max_bytes", max_bytes), ("max_entries", max_entries)):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        self.max_bytes = int(max_bytes)
        self.max_entries = int(max_entries)
        self._lock = Lock()
        self._entries: OrderedDict[Hashable, AudioResult] = OrderedDict()
        self._pending: dict[Hashable, Future[AudioResult]] = {}
        self._epoch = 0
        self._bytes_used = 0
        self._hits = 0
        self._misses = 0

    @property
    def bytes_used(self) -> int:
        with self._lock:
            return self._bytes_used

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        with self._lock:
            return self._misses

    def clear(self) -> None:
        with self._lock:
            self._epoch += 1
            self._entries.clear()
            self._pending.clear()
            self._bytes_used = 0

    def discard_pending(self) -> None:
        """Detach cancelled calculations while keeping completed audio reusable."""
        with self._lock:
            self._epoch += 1
            self._pending.clear()

    def get_or_render(self, key: Hashable, factory: Callable[[], AudioResult]) -> AudioResult:
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
                self._hits += 1
                return cached
            future = self._pending.get(key)
            owner = future is None
            if owner:
                future = Future()
                self._pending[key] = future
                epoch = self._epoch
                self._misses += 1
            else:
                self._hits += 1
        if not owner:
            return future.result()

        try:
            rendered, sample_rate = factory()
            source = np.asarray(rendered)
            if source.ndim not in (1, 2) or (source.ndim == 2 and source.shape[1] == 0):
                raise ValueError("Rendered audio must be frame-major mono or multichannel samples")
            if not np.issubdtype(source.dtype, np.number) or np.iscomplexobj(source):
                raise ValueError("Rendered audio must contain real numeric samples")
            if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
                raise ValueError("Rendered sample rate must be a positive integer")
            samples = np.array(source, dtype=np.float32, order="C", copy=True)
            samples.setflags(write=False)
            result = (samples, int(sample_rate))
            with self._lock:
                if epoch == self._epoch and self.max_entries and samples.nbytes <= self.max_bytes:
                    while self._entries and (
                        len(self._entries) >= self.max_entries
                        or self._bytes_used + samples.nbytes > self.max_bytes
                    ):
                        _, oldest = self._entries.popitem(last=False)
                        self._bytes_used -= oldest[0].nbytes
                    self._entries[key] = result
                    self._bytes_used += samples.nbytes
            # Complete the future outside the lock: callbacks may call the cache.
            future.set_result(result)
            return result
        except BaseException as exc:
            future.set_exception(exc)
            raise
        finally:
            with self._lock:
                if self._pending.get(key) is future:
                    del self._pending[key]


def waveform_envelope(audio: np.ndarray, max_points: int = 1200) -> np.ndarray:
    """Return frame-bin absolute peaks, covering every frame and every channel.

    The result contains at most ``max_points`` values. A reusable float32
    scratch buffer is bounded to 8 MiB instead of allocating an absolute-value
    copy of the entire recording. Reductions run over batches of complete bins;
    unusually large individual bins are reduced in smaller chunks as well.
    """
    if isinstance(max_points, bool) or not isinstance(max_points, (int, np.integer)) or max_points <= 0:
        raise ValueError("max_points must be a positive integer")
    source = np.asarray(audio)
    if source.ndim == 1:
        source = source[:, None]
    if source.ndim != 2 or source.shape[1] == 0:
        raise ValueError("Audio must be frame-major mono or multichannel samples")
    if not np.issubdtype(source.dtype, np.number) or np.iscomplexobj(source):
        raise ValueError("Audio must contain real numeric samples")
    frames, channels = source.shape
    if frames == 0:
        return np.empty(0, dtype=np.float32)
    bin_width = (frames + int(max_points) - 1) // int(max_points)
    bin_count = (frames + bin_width - 1) // bin_width
    peaks = np.empty(bin_count, dtype=np.float32)
    max_chunk_frames = max(1, _WAVEFORM_SCRATCH_BYTES // (channels * np.dtype(np.float32).itemsize))
    # Normal application audio has one or two channels. Refuse impractically
    # wide frames that alone exceed the scratch budget, without allocating them.
    if channels * np.dtype(np.float32).itemsize > _WAVEFORM_SCRATCH_BYTES:
        raise ValueError("A single audio frame exceeds the waveform scratch budget")

    if bin_width <= max_chunk_frames:
        bins_per_chunk = max(1, max_chunk_frames // bin_width)
        full_bins = frames // bin_width
        scratch = np.empty((min(frames, bins_per_chunk * bin_width), channels), dtype=np.float32)
        for start_bin in range(0, full_bins, bins_per_chunk):
            count = min(bins_per_chunk, full_bins - start_bin)
            start_frame = start_bin * bin_width
            block_frames = count * bin_width
            block = scratch[:block_frames]
            np.absolute(source[start_frame:start_frame + block_frames], out=block, dtype=np.float32, casting="unsafe")
            peaks[start_bin:start_bin + count] = block.reshape(count, bin_width * channels).max(axis=1)
        if frames % bin_width:
            start_frame = full_bins * bin_width
            block = scratch[:frames - start_frame]
            np.absolute(source[start_frame:], out=block, dtype=np.float32, casting="unsafe")
            peaks[-1] = block.max()
    else:
        scratch = np.empty((max_chunk_frames, channels), dtype=np.float32)
        for bin_index in range(bin_count):
            start_frame = bin_index * bin_width
            end_frame = min(frames, start_frame + bin_width)
            peak = np.float32(0.0)
            for offset in range(start_frame, end_frame, max_chunk_frames):
                count = min(max_chunk_frames, end_frame - offset)
                block = scratch[:count]
                np.absolute(source[offset:offset + count], out=block, dtype=np.float32, casting="unsafe")
                peak = np.maximum(peak, block.max())
            peaks[bin_index] = peak
    return peaks
