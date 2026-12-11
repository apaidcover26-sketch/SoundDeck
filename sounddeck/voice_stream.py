"""Bounded streaming windows for a cancellable offline voice processor.

The microphone worker submits normal device-rate blocks. A separate worker
performs inference, aligns its output, and crossfades the shared overlap.
No inference or model loading runs in PortAudio callbacks.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import gcd
from threading import Condition, Event, Thread
from typing import Any, Callable

import numpy as np
from scipy.signal import resample_poly


@dataclass(frozen=True)
class VoiceStreamStatus:
    state: str
    error: str | None
    dropped_chunks: int
    queued_chunks: int


@dataclass(frozen=True)
class _Window:
    frame: int
    audio: np.ndarray


class MicVoiceStream:
    """A single serial inference worker with two waiting windows at most.

    ``processor.process(audio, rate, cancel)`` must honor cancellation within
    two seconds. Its backend owns model/process lifetime; this layer never
    calls ``processor.close()`` so the same configuration can survive changing
    an audio device. A cancelled result cannot reach the output callback.
    """

    def __init__(
        self, processor: Any, sample_rate: int, channels: int,
        deliver: Callable[[np.ndarray], None],
        report: Callable[[VoiceStreamStatus], None] | None = None,
        *, history_seconds: float = 0.4, hop_seconds: float = 0.2,
        overlap_seconds: float = 0.04,
    ):
        if not callable(getattr(processor, "process", None)):
            raise ValueError("实时变声处理器缺少 process 接口。")
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or not 8000 <= sample_rate <= 384000:
            raise ValueError("实时变声采样率无效。")
        if channels not in (1, 2):
            raise ValueError("实时变声只支持单声道或立体声。")
        if not 0 <= history_seconds <= 2 or not 0.02 <= hop_seconds <= 1 or not 0 < overlap_seconds < hop_seconds:
            raise ValueError("实时变声窗口长度无效。")
        # A processor with rolling state receives bare hops: it keeps its own
        # context and already returns blocks that join without a seam, so the
        # history window and the overlap crossfade below collapse to nothing.
        self.streaming = bool(getattr(processor, "streaming", False)
                              and callable(getattr(processor, "process_block", None))
                              and sample_rate % 100 == 0)
        if self.streaming:
            hop_seconds = float(getattr(processor, "stream_hop_seconds", 0.16))
            if not 0.04 <= hop_seconds <= 1 or abs(round(hop_seconds * 100) - hop_seconds * 100) > 1e-6:
                raise ValueError("实时变声窗口长度无效。")
            history_seconds = overlap_seconds = 0.0
        self.processor = processor
        self.sample_rate = sample_rate
        self.channels = channels
        self.history_frames = round(history_seconds * sample_rate)
        self.hop_frames = round(hop_seconds * sample_rate)
        self.overlap_frames = round(overlap_seconds * sample_rate)
        self.window_frames = self.history_frames + self.hop_frames + self.overlap_frames
        self._deliver = deliver
        self._report = report
        self._condition = Condition()
        self._cancel = Event()
        self._queue: deque[_Window] = deque()
        self._pending = np.zeros((0, channels), np.float32)
        self._history = np.zeros((self.history_frames, channels), np.float32)
        self._next_frame = 0
        self._dropped = 0
        self._last_drop_frame: int | None = None
        self._state = "warming"
        self._error: str | None = None
        self._stopped = False
        self._fade = (np.arange(1, self.overlap_frames + 1, dtype=np.float32)
                      / (self.overlap_frames + 1))[:, None]
        self._thread = Thread(target=self._worker, name="SoundDeck voice conversion", daemon=True)
        self._thread.start()

    @property
    def status(self) -> VoiceStreamStatus:
        with self._condition:
            return VoiceStreamStatus(self._state, self._error, self._dropped, len(self._queue))

    @property
    def buffered_frames(self) -> int:
        """Frames retained between calls, excluding the single in-flight window."""
        with self._condition:
            return len(self._history) + len(self._pending) + sum(len(job.audio) for job in self._queue)

    def _notify_status(self) -> None:
        if self._report is not None:
            self._report(self.status)

    def submit(self, audio: np.ndarray) -> bool:
        data = np.asarray(audio, dtype=np.float32)
        if data.ndim == 1:
            data = data[:, None]
        if data.ndim != 2 or data.shape[1] != self.channels or not np.isfinite(data).all():
            raise ValueError("实时变声输入必须是有效的帧 × 声道音频。")
        if not len(data):
            return True
        with self._condition:
            if self._stopped:
                return False
            self._pending = np.concatenate((self._pending, data), axis=0)
            needed = self.hop_frames + self.overlap_frames
            while len(self._pending) >= needed:
                window = np.concatenate((self._history, self._pending[:needed]), axis=0)
                if len(self._queue) >= 2:
                    self._queue.popleft()
                    self._dropped += 1
                    self._last_drop_frame = self._next_frame
                    self._state = "overloaded"
                self._queue.append(_Window(self._next_frame, window))
                if self.history_frames:
                    self._history = np.concatenate((self._history, self._pending[:self.hop_frames]), axis=0)[-self.history_frames:].copy()
                self._pending = self._pending[self.hop_frames:].copy()
                self._next_frame += self.hop_frames
            self._condition.notify()
        self._notify_status()
        return True

    def _align(self, audio: np.ndarray, rate: int) -> np.ndarray:
        if isinstance(rate, bool) or not isinstance(rate, (int, np.integer)) or not 8000 <= rate <= 384000:
            raise ValueError("实时变声模型返回了无效采样率。")
        data = np.asarray(audio)
        if data.ndim == 1:
            data = data[:, None]
        if (data.ndim != 2 or data.shape[1] not in (1, 2) or not len(data)
                or not np.issubdtype(data.dtype, np.number) or np.iscomplexobj(data)
                or not np.isfinite(data).all()):
            raise ValueError("实时变声模型返回了无效音频。")
        if len(data) > round(self.window_frames * int(rate) / self.sample_rate) * 4:
            raise ValueError("实时变声模型返回的音频长度异常。")
        data = np.array(data, dtype=np.float32, order="C", copy=True)
        if not np.isfinite(data).all():
            raise ValueError("实时变声模型返回的音频数值溢出。")
        if self.channels == 1 and data.shape[1] == 2:
            data = data.mean(axis=1, keepdims=True)
        elif self.channels == 2 and data.shape[1] == 1:
            data = np.repeat(data, 2, axis=1)
        if int(rate) != self.sample_rate:
            divisor = gcd(int(rate), self.sample_rate)
            data = resample_poly(data, self.sample_rate // divisor, int(rate) // divisor, axis=0)
        data = data[:self.window_frames]
        if len(data) < self.window_frames:
            data = np.pad(data, ((0, self.window_frames - len(data)), (0, 0)))
        return np.ascontiguousarray(data, dtype=np.float32)

    def _worker(self) -> None:
        tail: np.ndarray | None = None
        previous_frame: int | None = None
        try:
            while True:
                with self._condition:
                    while not self._queue and not self._stopped:
                        self._condition.wait(timeout=0.1)
                    if self._stopped:
                        return
                    job = self._queue.popleft()
                continuous = previous_frame is not None and job.frame == previous_frame + self.hop_frames
                if self.streaming:
                    # After dropped input the processor must not splice across
                    # two different points on the capture timeline either.
                    converted, rate = self.processor.process_block(
                        job.audio, self.sample_rate, self._cancel, gap=not continuous)
                else:
                    converted, rate = self.processor.process(job.audio, self.sample_rate, self._cancel)
                if self._cancel.is_set():
                    return
                converted = self._align(converted, rate)
                body = converted[self.history_frames:self.history_frames + self.hop_frames + self.overlap_frames]
                output = body[:self.hop_frames].copy()
                if continuous and tail is not None:
                    output[:self.overlap_frames] = tail * (1.0 - self._fade) + output[:self.overlap_frames] * self._fade
                else:
                    # The first/gapped block fades in; never blend different
                    # points on the capture timeline after dropped input.
                    output[:self.overlap_frames] *= self._fade
                tail = body[self.hop_frames:].copy()
                previous_frame = job.frame
                with self._condition:
                    if self._stopped:
                        return
                    recovering = (self._last_drop_frame is not None
                                  and job.frame < self._last_drop_frame + 2 * self.hop_frames)
                    self._state = "overloaded" if recovering else "active"
                self._deliver(output)
                self._notify_status()
        except Exception as exc:
            with self._condition:
                if self._stopped:
                    return
                self._error = f"实时变声已停止，麦克风变声通道已静音：{exc}"
                self._state = "error"
                self._stopped = True
                self._queue.clear()
                self._pending = np.zeros((0, self.channels), np.float32)
                self._cancel.set()
            self._notify_status()

    def stop(self, timeout: float = 2.0) -> None:
        with self._condition:
            self._stopped = True
            self._cancel.set()
            self._queue.clear()
            self._pending = np.zeros((0, self.channels), np.float32)
            self._condition.notify_all()
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            raise RuntimeError("实时变声处理器未及时响应取消，请关闭模型后重试。")
        with self._condition:
            if self._state != "error":
                self._state = "stopped"
        self._notify_status()
