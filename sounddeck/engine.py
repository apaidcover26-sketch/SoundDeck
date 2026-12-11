"""Windows audio I/O, bounded instant replay, and microphone mixing.

PyAudioWPatch provides the public WASAPI loopback interface. This module does
not install drivers or alter Windows' default audio devices. A virtual cable
must already exist if the selected output is to be used as a microphone by
another application.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import gcd, isfinite
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, RLock, Thread
from time import monotonic
from typing import Any
from uuid import uuid4
import wave

import numpy as np
from scipy.signal import firwin, resample_poly

from .voice_stream import MicVoiceStream, VoiceStreamStatus

try:
    import pyaudiowpatch as pa
except ImportError:  # Pure audio helpers remain usable without a Windows driver.
    pa = None


@dataclass(frozen=True)
class Device:
    id: int
    name: str
    channels: int
    sample_rate: int
    is_loopback: bool


@dataclass(frozen=True)
class ReplayMarker:
    """A key-press position on this replay session's cumulative frame timeline."""

    frame: int
    sample_rate: int
    sequence: int


def _channels(audio: np.ndarray, channels: int) -> np.ndarray:
    """Convert frames x channels audio; stereo-to-mono uses the mean."""
    if channels < 1:
        raise ValueError("声道数必须大于零。")
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2 or data.shape[1] < 1:
        raise ValueError("音频必须是帧 × 声道的数组。")
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    if channels == data.shape[1]:
        return np.ascontiguousarray(data, dtype=np.float32)
    if channels == 1:
        return np.ascontiguousarray(data.mean(axis=1, keepdims=True), dtype=np.float32)
    if data.shape[1] == 1:
        return np.ascontiguousarray(np.repeat(data, channels, axis=1))
    if data.shape[1] > channels:
        return np.ascontiguousarray(data[:, :channels])
    repeats = (channels + data.shape[1] - 1) // data.shape[1]
    return np.ascontiguousarray(np.tile(data, (1, repeats))[:, :channels])


def prepare_clip(
    audio: np.ndarray, sample_rate: int, target_rate: int, channels: int
) -> np.ndarray:
    """Copy, convert channels, and resample a whole clip outside audio callbacks."""
    if sample_rate <= 0 or target_rate <= 0:
        raise ValueError("采样率必须大于零。")
    data = _channels(audio, channels)
    if len(data) and sample_rate != target_rate:
        divisor = gcd(int(sample_rate), int(target_rate))
        data = resample_poly(data, target_rate // divisor, sample_rate // divisor, axis=0)
    return np.array(data, dtype=np.float32, order="C", copy=True)


def _gain(value: float) -> float:
    value = float(value)
    if not isfinite(value) or value < 0:
        raise ValueError("音量必须是大于或等于零的有限数值。")
    return value


def voice_compatible_clip(audio: np.ndarray, mode: str = "stereo") -> np.ndarray:
    """Prepare an explicitly chosen voice route without changing the source.

    Voice applications often combine the two input channels. For the optional
    mono route, an almost cancelled average falls back to the stronger channel
    so an out-of-phase stereo recording remains audible.
    """
    if mode not in ("stereo", "mono", "left", "right"):
        raise ValueError("语音声道请选择立体声、单声道、左声道或右声道。")
    data = _channels(audio, 2)
    if mode == "stereo":
        return data.copy()
    if mode == "left":
        mono = data[:, :1]
    elif mode == "right":
        mono = data[:, 1:2]
    else:
        mono = data.mean(axis=1, keepdims=True)
        if len(data):
            rms = np.sqrt(np.mean(data.astype(np.float64) ** 2, axis=0))
            merged_rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
            strongest = int(np.argmax(rms))
            if merged_rms < 0.25 * rms[strongest]:
                mono = data[:, strongest:strongest + 1]
    return np.ascontiguousarray(np.repeat(mono, 2, axis=1), dtype=np.float32)


def mix_frames(
    clip: np.ndarray | None,
    mic: np.ndarray | None,
    clip_gain: float = 1.0,
    mic_gain: float = 1.0,
    channels: int = 2,
    limit: bool = True,
) -> np.ndarray:
    """Mix blocks, optionally reduce an overloaded block without flattening it.

    The output callback disables this stateless safety reduction and uses its
    persistent linked-channel limiter instead.
    """
    clip_gain, mic_gain = _gain(clip_gain), _gain(mic_gain)
    clip_data = _channels(clip, channels) if clip is not None else np.zeros((0, channels), np.float32)
    mic_data = _channels(mic, channels) if mic is not None else np.zeros((0, channels), np.float32)
    mixed = np.zeros((max(len(clip_data), len(mic_data)), channels), dtype=np.float32)
    mixed[: len(clip_data)] += clip_data * clip_gain
    mixed[: len(mic_data)] += mic_data * mic_gain
    if limit and len(mixed):
        peak = float(np.max(np.abs(mixed)))
        if peak > 1.0:
            mixed /= peak
    return mixed


class _PeakLimiter:
    """Linked-channel block lookahead with immediate attack and smooth release.

    Each callback block is already available before playback, so its peak can
    bound a single shared gain. This preserves the waveform during sustained
    overload and stereo balance; quiet blocks recover over the release time.
    No filtering, makeup gain, or audio-device delay is added.
    """

    def __init__(self, sample_rate: int, ceiling: float = 0.98, release_seconds: float = 0.15):
        if sample_rate < 1 or not 0 < ceiling <= 1 or not isfinite(release_seconds) or release_seconds <= 0:
            raise ValueError("限幅器需要有效采样率、峰值和释放时间。")
        self.sample_rate = int(sample_rate)
        self.ceiling = float(ceiling)
        self.release_seconds = float(release_seconds)
        self.gain = 1.0

    def process(self, audio: np.ndarray) -> np.ndarray:
        data = np.array(audio, dtype=np.float32, order="C", copy=True)
        if not len(data):
            return data
        np.nan_to_num(data, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        peak = float(np.max(np.abs(data)))
        target = min(1.0, self.ceiling / peak) if peak else 1.0
        if target < self.gain:
            # Bound every sample before this block reaches the output device.
            self.gain = target
            data *= self.gain
        elif self.gain < 1.0:
            positions = np.arange(1, len(data) + 1, dtype=np.float64)
            release = 1.0 - (1.0 - self.gain) * np.exp(
                -positions / (self.sample_rate * self.release_seconds)
            )
            np.minimum(release, target, out=release)
            data *= release.astype(np.float32)[:, None]
            self.gain = float(release[-1])
        return data


class PCMReplayBuffer:
    """A frame-aligned, exactly bounded PCM16 ring; callers supply their lock."""

    def __init__(self, sample_rate: int, channels: int, seconds: int = 60):
        if sample_rate < 1 or channels < 1 or not 1 <= seconds <= 60:
            raise ValueError("即时重放需要有效采样率、声道和 1–60 秒的缓冲长度。")
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.max_frames = int(sample_rate * seconds)
        self._frame_bytes = self.channels * 2
        self._capacity = self.max_frames * self._frame_bytes
        self._chunks: deque[bytes] = deque()
        self._size = 0
        self._total_frames = 0

    def append(self, data: bytes) -> None:
        if len(data) % self._frame_bytes:
            raise ValueError("PCM 数据必须包含完整音频帧。")
        if not data:
            return
        self._total_frames += len(data) // self._frame_bytes
        chunk = bytes(data[-self._capacity :])
        self._chunks.append(chunk)
        self._size += len(chunk)
        excess = self._size - self._capacity
        while excess > 0:
            oldest = self._chunks.popleft()
            discard = min(excess, len(oldest))
            if discard < len(oldest):
                self._chunks.appendleft(oldest[discard:])
            self._size -= discard
            excess -= discard

    def snapshot(self) -> bytes:
        return b"".join(self._chunks)

    @property
    def seconds(self) -> float:
        return self._size / self._frame_bytes / self.sample_rate

    @property
    def frames(self) -> int:
        return self._size // self._frame_bytes

    @property
    def total_frames(self) -> int:
        """Total appended frames, including frames already evicted from the ring."""
        return self._total_frames


class _StreamingResampler:
    """Bounded, causal polyphase FIR live-audio resampler.

    Integer global positions preserve the exact phase across packet boundaries.
    The worker uses a shared polyphase lookup and only retains the FIR history;
    no filtering runs in the device callback. The symmetric filter introduces
    ``latency_seconds`` of delay. ``flush()`` emits the finite tail and closes
    this stream; live microphone shutdown may simply discard that small tail.
    """

    def __init__(self, input_rate: int, output_rate: int, channels: int):
        if input_rate < 1 or output_rate < 1 or channels < 1:
            raise ValueError("重采样需要有效采样率和声道数。")
        self.input_rate = int(input_rate)
        self.output_rate = int(output_rate)
        self.channels = int(channels)
        divisor = gcd(self.input_rate, self.output_rate)
        self._up = self.output_rate // divisor
        self._down = self.input_rate // divisor
        self._input_count = 0
        self._output_count = 0
        self._flushed = False
        if self._up == self._down:
            self.latency_seconds = 0.0
            self._filter_length = 1
            self._polyphase = np.ones((1, 1), np.float32)
        else:
            largest = max(self._up, self._down)
            half_length = 16 * largest
            self.latency_seconds = half_length / (self.input_rate * self._up)
            self._filter_length = 2 * half_length + 1
            coefficients = firwin(self._filter_length, 1.0 / largest, window=("kaiser", 8.6))
            coefficients = np.asarray(coefficients * self._up, dtype=np.float32)
            taps = (len(coefficients) + self._up - 1) // self._up
            padded = np.zeros(taps * self._up, np.float32)
            padded[:len(coefficients)] = coefficients
            self._polyphase = np.ascontiguousarray(padded.reshape(taps, self._up).T)
        self._tap_offsets = np.arange(self._polyphase.shape[1], dtype=np.int64)
        self._history = np.zeros((len(self._tap_offsets) - 1, self.channels), np.float32)

    def process(self, audio: np.ndarray) -> np.ndarray:
        if self._flushed:
            raise RuntimeError("重采样流已经结束，请创建新的重采样器。")
        data = _channels(audio, self.channels)
        if not len(data) or self.input_rate == self.output_rate:
            self._input_count += len(data)
            self._output_count += len(data)
            return data
        context = np.concatenate((self._history, data), axis=0)
        origin = self._input_count - len(self._history)
        self._input_count += len(data)
        end = (self._input_count * self._up + self._down - 1) // self._down
        times = np.arange(self._output_count, end, dtype=np.int64) * self._down
        latest = times // self._up - origin
        phases = times % self._up
        samples = context[latest[:, None] - self._tap_offsets[None, :]]
        coefficients = self._polyphase[phases]
        result = np.einsum("ijc,ij->ic", samples, coefficients, dtype=np.float32)
        self._output_count = end
        if len(self._history):
            self._history = context[-len(self._history):].copy()
        return np.ascontiguousarray(result, dtype=np.float32)

    def flush(self) -> np.ndarray:
        """Emit the remaining causal FIR tail exactly once, then end the stream."""
        if self._flushed:
            return np.zeros((0, self.channels), np.float32)
        if not self._input_count or self.input_rate == self.output_rate:
            self._flushed = True
            return np.zeros((0, self.channels), np.float32)
        final_count = ((self._input_count - 1) * self._up + self._filter_length + self._down - 1) // self._down
        remaining = final_count - self._output_count
        padding_frames = (self._filter_length - 1 + self._up - 1) // self._up
        tail = self.process(np.zeros((padding_frames, self.channels), np.float32))[:remaining]
        self._flushed = True
        return tail


class AudioEngine:
    """One output bus plus one shared speaker-capture bus.

    Callbacks only copy/enqueue/mix bounded blocks. Capture workers write WAV
    files and manage the 60-second ring without pausing the device. Public
    mutations are serialized; stream shutdown never holds a callback lock.
    """

    MAX_RECORD_SECONDS = 30 * 60

    def __init__(self, frames_per_buffer: int = 1024):
        if pa is None:
            raise RuntimeError("缺少 Windows 音频组件，请使用附带的安装脚本安装依赖。")
        self._p = pa.PyAudio()
        self._frames = int(frames_per_buffer)
        if self._frames < 64:
            self._p.terminate()
            raise ValueError("音频块大小至少为 64 帧。")
        self._control = RLock()
        self._lock = RLock()
        self._record_lock = RLock()
        self._replay_lock = RLock()
        self._closed = False
        self._last_error: str | None = None
        self._output_stream: Any = None
        self._output_device_info: dict | None = None
        self._output_rate = 48000
        self._output_channels = 2
        self._output_limiter = _PeakLimiter(self._output_rate)
        self._last_mix_peak = 0.0
        self._clip: np.ndarray | None = None
        self._clip_cursor = 0
        self._clip_gain = 1.0
        self._clip_loop = False
        self._mic_gain = 1.0
        self._output_peak = 0.0
        self._mic_peak = 0.0
        self._mic_blocks: deque[np.ndarray] = deque()
        self._mic_frames = 0
        self._mic_stream: Any = None
        self._mic_thread: Thread | None = None
        self._mic_stop = Event()
        self._mic_processor: Any = None
        self._mic_voice_stream: MicVoiceStream | None = None
        self._mic_voice_limit = 0
        self._mic_voice_generation = 0
        self._mic_voice_state = "disabled"
        self._mic_voice_error: str | None = None
        self._mic_voice_dropped_chunks = 0
        self._system_relay_enabled = False
        self._system_relay_gain = 1.0
        self._system_relay_peak = 0.0
        self._system_relay_error: str | None = None
        self._system_relay_device: int | None = None
        self._system_relay_generation = 0
        self._system_relay_started = 0.0
        self._system_relay_resampler: _StreamingResampler | None = None
        self._system_relay_needs_reset = False
        self._system_relay_blocks: deque[np.ndarray] = deque()
        self._system_relay_frames = 0
        self._capture_stream: Any = None
        self._capture_thread: Thread | None = None
        self._capture_stop = Event()
        self._capture_device: int | None = None
        self._capture_rate = 48000
        self._capture_channels = 2
        self._capture_clock = 0.0
        self._capture_timeline_frames = 0
        self._replay_enabled = False
        self._replay_buffer: PCMReplayBuffer | None = None
        self._replay_end_clock = 0.0
        self._replay_markers: deque[ReplayMarker] = deque(maxlen=100)
        self._replay_marker_sequence = 0
        self._writer: wave.Wave_write | None = None
        self._record_path: Path | None = None
        self._record_frames = 0
        self._record_rate = 48000
        self._saving_paths: set[Path] = set()

    def _error(self, message: str, exc: BaseException | None = None) -> None:
        with self._lock:
            self._last_error = f"{message}：{exc}" if exc is not None else message

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("音频引擎已经关闭。")
        if self._p is None:
            raise RuntimeError("音频设备初始化失败，请再次刷新设备。")

    def refresh_devices(self) -> None:
        """Reinitialize PortAudio so hot-plugged devices can be enumerated.

        Other AudioEngine instances must be closed by the caller first:
        PortAudio caches device information across active initializations.
        Recording is protected instead of being stopped by a refresh.
        """
        with self._control:
            if self._closed:
                raise RuntimeError("音频引擎已经关闭。")
            if self.recording:
                raise ValueError("正在录音，请先停止并保存录音，再刷新音频设备。")
            self.stop_replay()
            self.stop_output()
            previous, self._p = self._p, None
            try:
                if previous is not None:
                    previous.terminate()
                self._p = pa.PyAudio()
            except Exception as exc:
                self._error("无法刷新音频设备，请检查连接后再次刷新", exc)
                raise RuntimeError(self.last_error) from exc
            with self._lock:
                self._last_error = None

    def _device_info(self, index: int) -> dict:
        self._check_open()
        info = self._p.get_device_info_by_index(int(index))
        host = self._p.get_host_api_info_by_type(pa.paWASAPI)
        if int(info["hostApi"]) != int(host["index"]):
            raise ValueError("请选择 WASAPI 音频设备。")
        return info

    def _devices(self, kind: str) -> list[Device]:
        with self._control:
            self._check_open()
            try:
                host = int(self._p.get_host_api_info_by_type(pa.paWASAPI)["index"])
            except OSError:
                return []
            devices = []
            for index in range(self._p.get_device_count()):
                info = self._p.get_device_info_by_index(index)
                if int(info["hostApi"]) != host:
                    continue
                loopback = bool(info.get("isLoopbackDevice", False))
                key = "maxOutputChannels" if kind == "output" else "maxInputChannels"
                channels = int(info[key])
                if channels < 1 or loopback != (kind == "loopback"):
                    continue
                devices.append(Device(int(info["index"]), str(info["name"]), channels,
                                      int(round(info["defaultSampleRate"])), loopback))
            return devices

    def outputs(self) -> list[Device]:
        return self._devices("output")

    def microphones(self) -> list[Device]:
        return self._devices("input")

    def loopbacks(self) -> list[Device]:
        return self._devices("loopback")

    def _default(self, output: bool) -> int | None:
        with self._control:
            self._check_open()
            try:
                info = self._p.get_default_wasapi_device(d_out=output, d_in=not output)
                return int(info["index"])
            except (OSError, ValueError, KeyError):
                return None

    def default_output_id(self) -> int | None:
        return self._default(True)

    def default_input_id(self) -> int | None:
        return self._default(False)

    def loopback_for_output(self, output_id: int) -> int | None:
        with self._control:
            self._check_open()
            try:
                info = self._device_info(output_id)
                if info.get("isLoopbackDevice") or int(info["maxOutputChannels"]) < 1:
                    return None
                return int(self._p.get_wasapi_loopback_analogue_by_index(output_id)["index"])
            except (OSError, ValueError, LookupError, KeyError):
                return None

    @staticmethod
    def _close_stream(stream: Any) -> None:
        if stream is None:
            return
        try:
            stream.stop_stream()
        except Exception:
            pass
        try:
            stream.close()
        except Exception:
            pass

    def _take_mic(self, frames: int, channels: int) -> np.ndarray:
        data = np.zeros((frames, channels), dtype=np.float32)
        cursor = 0
        while self._mic_blocks and cursor < frames:
            block = self._mic_blocks.popleft()
            amount = min(len(block), frames - cursor)
            data[cursor : cursor + amount] = block[:amount]
            if amount < len(block):
                self._mic_blocks.appendleft(block[amount:])
            cursor += amount
            self._mic_frames -= amount
        return data

    def _take_system_relay(self, frames: int, channels: int) -> np.ndarray:
        """Drain already converted packets under the output callback lock."""
        data = np.zeros((frames, channels), dtype=np.float32)
        cursor = 0
        while self._system_relay_blocks and cursor < frames:
            block = self._system_relay_blocks.popleft()
            amount = min(len(block), frames - cursor)
            data[cursor:cursor + amount] = block[:amount]
            if amount < len(block):
                self._system_relay_blocks.appendleft(block[amount:])
            cursor += amount
            self._system_relay_frames -= amount
        return data

    def _disable_system_relay(self, error: str | None = None) -> None:
        """Invalidate worker results before a source or route can be closed."""
        with self._lock:
            self._system_relay_enabled = False
            self._system_relay_generation += 1
            self._system_relay_device = None
            self._system_relay_resampler = None
            self._system_relay_needs_reset = False
            self._system_relay_blocks.clear()
            self._system_relay_frames = 0
            self._system_relay_peak = 0.0
            if error is not None:
                self._system_relay_error = error

    def _publish_system_relay(self, raw: bytes, channels: int, received: float) -> None:
        """Convert live PCM16 in the shared capture worker, never in a callback."""
        with self._lock:
            if not self._system_relay_enabled or received < self._system_relay_started:
                return
            generation = self._system_relay_generation
            resampler = self._system_relay_resampler
            # Old recording/replay backlog must never become delayed live audio.
            if monotonic() - received > 0.2:
                self._system_relay_blocks.clear()
                self._system_relay_frames = 0
                self._system_relay_peak = 0.0
                self._system_relay_needs_reset = True
                return
            needs_reset = self._system_relay_needs_reset
            target_rate, target_channels = self._output_rate, self._output_channels
        if resampler is None:
            return
        if needs_reset:
            resampler = _StreamingResampler(self._capture_rate, target_rate, target_channels)
            with self._lock:
                if not self._system_relay_enabled or generation != self._system_relay_generation:
                    return
                self._system_relay_resampler = resampler
                self._system_relay_needs_reset = False
        audio = np.frombuffer(raw, dtype=np.int16).reshape(-1, channels).astype(np.float32)
        audio *= 1.0 / 32768.0
        block = resampler.process(audio)
        with self._lock:
            if (not self._system_relay_enabled or self._capture_stop.is_set()
                    or generation != self._system_relay_generation):
                return
            self._system_relay_blocks.append(block)
            self._system_relay_frames += len(block)
            limit = max(self._frames * 2, int(self._output_rate * 0.2))
            while self._system_relay_frames > limit and self._system_relay_blocks:
                oldest = self._system_relay_blocks.popleft()
                discard = min(self._system_relay_frames - limit, len(oldest))
                if discard < len(oldest):
                    self._system_relay_blocks.appendleft(oldest[discard:])
                self._system_relay_frames -= discard

    def _publish_mic(self, block: np.ndarray, generation: int) -> None:
        with self._lock:
            if generation != self._mic_voice_generation or self._mic_stop.is_set():
                return
            self._mic_blocks.append(block)
            self._mic_frames += len(block)
            # Converted speech arrives one whole hop at a time. A queue no
            # longer than the hop itself cut off the unplayed remainder of the
            # previous block whenever inference finished a little early.
            limit = max(self._frames * 2, int(self._output_rate * 0.2), self._mic_voice_limit)
            while self._mic_frames > limit and self._mic_blocks:
                excess = self._mic_frames - limit
                oldest = self._mic_blocks.popleft()
                discard = min(excess, len(oldest))
                if discard < len(oldest):
                    self._mic_blocks.appendleft(oldest[discard:])
                self._mic_frames -= discard

    def _start_mic_voice_stream(self) -> None:
        with self._lock:
            processor = self._mic_processor
            generation = self._mic_voice_generation
        if processor is None:
            return

        def report(status: VoiceStreamStatus) -> None:
            with self._lock:
                if generation != self._mic_voice_generation:
                    return
                self._mic_voice_state = status.state
                self._mic_voice_error = status.error
                self._mic_voice_dropped_chunks = status.dropped_chunks
                if status.error:
                    self._last_error = status.error
                    self._mic_blocks.clear()
                    self._mic_frames = 0
                    self._mic_peak = 0.0

        voice = MicVoiceStream(
            processor, self._output_rate, self._output_channels,
            lambda block: self._publish_mic(block, generation), report,
            history_seconds=getattr(processor, "history_seconds", 0.4),
            overlap_seconds=getattr(processor, "overlap_seconds", 0.04),
        )
        with self._lock:
            self._mic_voice_stream = voice
            self._mic_voice_limit = voice.hop_frames + int(self._output_rate * 0.12)
            self._mic_voice_state = "warming"
            self._mic_voice_error = None
            self._mic_voice_dropped_chunks = 0

    def _stop_mic_voice_stream(self) -> None:
        with self._lock:
            voice = self._mic_voice_stream
            self._mic_voice_generation += 1
            self._mic_blocks.clear()
            self._mic_frames = 0
            self._mic_peak = 0.0
        # Joining/inference cancellation must never hold the callback lock.
        if voice is not None:
            try:
                voice.stop()
            except Exception as exc:
                with self._lock:
                    self._mic_voice_state = "error"
                    self._mic_voice_error = str(exc)
                    self._last_error = str(exc)
                # Keep the handle so later stop/close can reap it. Do not
                # start a second conversion thread while this one is alive.
                raise
        with self._lock:
            self._mic_voice_stream = None
            self._mic_voice_limit = 0
            self._mic_voice_state = "stopped" if self._mic_processor is not None else "disabled"

    def set_mic_processor(self, processor: Any | None) -> None:
        """Switch a preconfigured processor without loading a model in a callback.

        Processor lifetime belongs to the caller. Disabled processing follows
        the original FIR/mixing path; an enabled processor failure stays muted.
        """
        if processor is not None and not callable(getattr(processor, "process", None)):
            raise ValueError("实时变声处理器缺少 process 接口。")
        with self._control:
            self._check_open()
            self._stop_mic_voice_stream()
            with self._lock:
                self._mic_processor = processor
                self._mic_voice_error = None
                self._mic_voice_dropped_chunks = 0
                self._mic_voice_state = "stopped" if processor is not None else "disabled"
            if processor is not None and self._mic_stream is not None and not self._mic_stop.is_set():
                self._start_mic_voice_stream()

    def _output_callback(self, _in_data: bytes, frame_count: int, _time: Any, status: int):
        channels = self._output_channels
        try:
            with self._lock:
                if status & pa.paOutputUnderflow:
                    self._last_error = "播放出现短暂卡顿；请关闭高负载应用或重启音频输出。"
                clip = np.zeros((frame_count, channels), dtype=np.float32)
                cursor = 0
                while self._clip is not None and cursor < frame_count:
                    remaining = len(self._clip) - self._clip_cursor
                    amount = min(remaining, frame_count - cursor)
                    if amount:
                        clip[cursor : cursor + amount] = self._clip[self._clip_cursor : self._clip_cursor + amount]
                    cursor += amount
                    self._clip_cursor += amount
                    if self._clip_cursor >= len(self._clip):
                        if self._clip_loop and len(self._clip):
                            self._clip_cursor = 0
                        else:
                            self._clip = None
                            self._clip_cursor = 0
                mic = self._take_mic(frame_count, channels)
                mixed = mix_frames(clip, mic, self._clip_gain, self._mic_gain, channels, limit=False)
                system = self._take_system_relay(frame_count, channels)
                mixed += system * self._system_relay_gain
                self._last_mix_peak = float(np.max(np.abs(mixed))) if len(mixed) else 0.0
                mixed = self._output_limiter.process(mixed)
                self._mic_peak = float(np.max(np.abs(mic))) if len(mic) else 0.0
                self._system_relay_peak = float(np.max(np.abs(system))) if len(system) else 0.0
                self._output_peak = float(np.max(np.abs(mixed))) if len(mixed) else 0.0
            return mixed.tobytes(), pa.paContinue
        except Exception as exc:
            self._error("播放设备发生错误，请重新选择输出设备", exc)
            with self._lock:
                self._clip = None
                self._output_peak = 0.0
                self._disable_system_relay("播放设备发生错误，系统声音转送已静音；请重新启动输出。")
            return bytes(frame_count * channels * 4), pa.paAbort

    def _start_mic(self, info: dict) -> None:
        channels = min(2, int(info["maxInputChannels"]))
        rate = int(round(info["defaultSampleRate"]))
        stop = Event()
        queue: Queue[bytes] = Queue(maxsize=16)

        def callback(data, _frames, _time, status):
            try:
                if stop.is_set():
                    return None, pa.paComplete
                if status & pa.paInputOverflow:
                    self._error("麦克风输入出现短暂卡顿。")
                try:
                    queue.put_nowait(data)
                except Full:
                    try:
                        queue.get_nowait()
                    except Empty:
                        pass
                    queue.put_nowait(data)
                return None, pa.paContinue
            except Exception as exc:
                self._error("麦克风设备发生错误", exc)
                stop.set()
                return None, pa.paAbort

        stream = self._p.open(format=pa.paFloat32, channels=channels, rate=rate, input=True,
                              input_device_index=int(info["index"]), frames_per_buffer=self._frames,
                              stream_callback=callback, start=False)
        self._mic_stream, self._mic_stop = stream, stop
        resampler = _StreamingResampler(rate, self._output_rate, self._output_channels)
        self._start_mic_voice_stream()

        def worker():
            try:
                while not stop.is_set():
                    try:
                        raw = queue.get(timeout=0.1)
                    except Empty:
                        if not stream.is_active():
                            raise RuntimeError("麦克风已断开或停止。")
                        continue
                    audio = np.frombuffer(raw, dtype=np.float32).reshape(-1, channels)
                    block = resampler.process(audio)
                    with self._lock:
                        voice = self._mic_voice_stream
                        enabled = self._mic_processor is not None
                        generation = self._mic_voice_generation
                    if enabled:
                        if voice is not None:
                            voice.submit(block)
                    else:
                        self._publish_mic(block, generation)
            except Exception as exc:
                if not stop.is_set():
                    self._error("麦克风输入已停止，请重新选择设备", exc)
                stop.set()
            finally:
                with self._lock:
                    voice = self._mic_voice_stream
                if voice is not None:
                    try:
                        voice.stop()
                    except Exception as exc:
                        self._error("麦克风停止后，实时变声未能及时取消", exc)

        self._mic_thread = Thread(target=worker, name="SoundDeck microphone", daemon=True)
        stream.start_stream()
        self._mic_thread.start()

    def start_output(self, output_id: int, mic_id: int | None, mic_gain: float = 1.0) -> None:
        with self._control:
            self._check_open()
            gain = _gain(mic_gain)
            output = self._device_info(output_id)
            if output.get("isLoopbackDevice") or int(output["maxOutputChannels"]) < 1:
                raise ValueError("请选择播放设备作为输出。")
            mic = self._device_info(mic_id) if mic_id is not None else None
            if mic is not None and (mic.get("isLoopbackDevice") or int(mic["maxInputChannels"]) < 1):
                raise ValueError("请选择真实麦克风；系统回环输入会造成反馈。")
            if mic is not None:
                output_name = str(output["name"]).casefold()
                mic_name = str(mic["name"]).casefold()
                virtual = any(token in output_name for token in ("voicemeeter", "cable"))
                without_direction = lambda name: name.replace("input", "").replace("output", "").strip()
                if virtual and without_direction(output_name) == without_direction(mic_name):
                    raise ValueError("麦克风与输出属于同一条虚拟音频线路，会造成反馈；请选择真实麦克风。")
            with self._lock:
                relay_device = self._system_relay_device if self._system_relay_enabled else None
            if (relay_device is not None
                    and self._same_loopback_output(self._loopback_info(relay_device), output)):
                message = "输出设备与系统声音转送来源属于同一个端点，会造成反馈；转送已静音。"
                self.stop_system_relay()
                self._disable_system_relay(message)
                raise ValueError(message)
            self.stop_output()
            with self._lock:
                self._last_error = None
                self._output_rate = int(round(output["defaultSampleRate"]))
                self._output_channels = min(2, int(output["maxOutputChannels"]))
                self._output_limiter = _PeakLimiter(self._output_rate)
                self._last_mix_peak = 0.0
                self._mic_gain = gain
                self._output_device_info = dict(output)
            try:
                self._output_stream = self._p.open(
                    format=pa.paFloat32, channels=self._output_channels, rate=self._output_rate,
                    output=True, output_device_index=output_id, frames_per_buffer=self._frames,
                    stream_callback=self._output_callback, start=False)
                if mic is not None:
                    self._start_mic(mic)
                self._output_stream.start_stream()
            except Exception as exc:
                self.stop_output()
                self._error("无法启动音频输出，请检查设备是否被占用", exc)
                raise RuntimeError(self.last_error) from exc

    def set_mic_gain(self, gain: float) -> None:
        with self._lock:
            self._mic_gain = _gain(gain)

    def play_clip(self, audio: np.ndarray, sample_rate: int, gain: float = 1.0, loop: bool = False) -> None:
        with self._control:
            self._check_open()
            if self._output_stream is None or not self._output_stream.is_active():
                raise RuntimeError("请先选择并启动播放输出。")
            prepared = prepare_clip(audio, int(sample_rate), self._output_rate, self._output_channels)
            if not len(prepared):
                raise ValueError("这个音频片段是空的。")
            gain = _gain(gain)
            with self._lock:
                self._clip, self._clip_cursor = prepared, 0
                self._clip_gain, self._clip_loop = gain, bool(loop)

    def stop_clip(self) -> None:
        with self._lock:
            self._clip, self._clip_cursor = None, 0

    def stop_output(self) -> None:
        with self._control:
            self.stop_system_relay()
            self._mic_stop.set()
            voice_error = None
            try:
                self._stop_mic_voice_stream()
            except Exception as exc:
                voice_error = exc
            self._close_stream(self._mic_stream)
            if self._mic_thread is not None and self._mic_thread.ident is not None:
                self._mic_thread.join(timeout=2.0)
            self._mic_stream, self._mic_thread = None, None
            self._close_stream(self._output_stream)
            self._output_stream = None
            with self._lock:
                self._output_device_info = None
                self._clip = None
                self._clip_cursor = 0
                self._mic_blocks.clear()
                self._mic_frames = 0
                self._mic_peak = self._output_peak = 0.0
                self._last_mix_peak = 0.0
                self._output_limiter = _PeakLimiter(self._output_rate)
            if voice_error is not None:
                raise voice_error

    def _loopback_info(self, loopback_id: int) -> dict:
        info = self._device_info(loopback_id)
        if not info.get("isLoopbackDevice") or int(info["maxInputChannels"]) < 1:
            raise ValueError("请选择扬声器对应的系统声音回环设备。")
        return info

    def _same_loopback_output(self, loopback: dict, output: dict) -> bool:
        """Compare the actual WASAPI analogue plus endpoint ids/name fallback."""
        if int(loopback["index"]) == int(output["index"]):
            return True
        for key in ("endpointId", "endpoint_id", "deviceId", "device_id", "uid"):
            if loopback.get(key) and loopback.get(key) == output.get(key):
                return True
        try:
            analogue = self._p.get_wasapi_loopback_analogue_by_index(int(output["index"]))
            if int(analogue["index"]) == int(loopback["index"]):
                return True
        except (AttributeError, OSError, ValueError, LookupError, KeyError, TypeError):
            pass
        def endpoint_name(info: dict) -> str:
            name = str(info.get("name", "")).casefold().replace("[loopback]", "")
            return " ".join(name.split())
        return bool(endpoint_name(loopback)) and endpoint_name(loopback) == endpoint_name(output)

    def start_system_relay(self, loopback_id: int, gain: float = 1.0) -> None:
        """Send current speaker/headphone audio to the active output, without a file."""
        with self._control:
            self._check_open()
            gain = _gain(gain)
            info = self._loopback_info(loopback_id)
            output = self._output_device_info
            if self._output_stream is None or not self._output_stream.is_active() or output is None:
                raise RuntimeError("请先选择并启动语音输出，再启用系统声音转送。")
            if self._same_loopback_output(info, output):
                message = "系统声音来源与语音输出属于同一个端点，会造成反馈；请选择扬声器或耳机来源。"
                self.stop_system_relay()
                self._disable_system_relay(message)
                raise ValueError(message)
            if (self.recording or self.replay_enabled) and self._capture_device != int(loopback_id):
                raise ValueError("系统声音转送、录音和即时重放必须使用相同来源；请先停止录音或即时重放。")
            self._disable_system_relay()
            try:
                self._ensure_capture(info)
                resampler = _StreamingResampler(self._capture_rate, self._output_rate, self._output_channels)
                with self._lock:
                    if self._capture_stop.is_set():
                        raise RuntimeError("系统声音设备已经停止，请重试。")
                    self._system_relay_resampler = resampler
                    self._system_relay_device = int(loopback_id)
                    self._system_relay_gain = gain
                    self._system_relay_started = monotonic()
                    self._system_relay_error = None
                    self._system_relay_enabled = True
            except Exception as exc:
                message = f"无法启用系统声音转送，已静音：{exc}"
                self._disable_system_relay(message)
                if not self.recording and not self.replay_enabled:
                    self._stop_capture()
                self._error(message)
                raise RuntimeError(message) from exc

    def stop_system_relay(self) -> None:
        with self._control:
            self._disable_system_relay()
            if not self.recording and not self.replay_enabled:
                self._stop_capture()

    def set_system_relay_gain(self, gain: float) -> None:
        with self._lock:
            self._system_relay_gain = _gain(gain)

    def _ensure_capture(self, info: dict) -> None:
        index = int(info["index"])
        if self._capture_stream is not None:
            if (self._capture_device == index and not self._capture_stop.is_set()
                    and self._capture_thread is not None and self._capture_thread.is_alive()):
                return
            self._stop_capture()
        rate = int(round(info["defaultSampleRate"]))
        channels = min(2, int(info["maxInputChannels"]))
        stop = Event()
        queue: Queue[tuple[bytes, float]] = Queue(maxsize=128)

        def callback(data, _frames, _time, status):
            try:
                if stop.is_set():
                    return None, pa.paComplete
                if status & pa.paInputOverflow:
                    self._error("系统声音捕获出现短暂卡顿，保存的声音可能缺少部分片段。")
                    self._disable_system_relay("系统声音捕获出现卡顿，转送已静音；请重新启用。")
                queue.put_nowait((data, monotonic()))
                return None, pa.paContinue
            except Full:
                self._error("音频写入速度不足，捕获已停止；请检查磁盘剩余空间。")
                self._disable_system_relay("系统声音捕获积压，转送已静音；请重新启用。")
                stop.set()
                return None, pa.paAbort
            except Exception as exc:
                self._error("系统声音设备发生错误", exc)
                self._disable_system_relay(f"系统声音设备发生错误，转送已静音：{exc}")
                stop.set()
                return None, pa.paAbort

        stream = self._p.open(format=pa.paInt16, channels=channels, rate=rate, input=True,
                              input_device_index=index, frames_per_buffer=self._frames,
                              stream_callback=callback, start=False)
        self._capture_stream, self._capture_stop = stream, stop
        self._capture_device, self._capture_rate, self._capture_channels = index, rate, channels
        self._capture_timeline_frames = 0

        def consume(data: bytes, received: float | None = None):
            frame_bytes = channels * 2
            if len(data) % frame_bytes:
                raise ValueError("系统声音捕获数据不包含完整音频帧。")
            if received is not None:
                self._publish_system_relay(data, channels, received)
            self._capture_timeline_frames += len(data) // frame_bytes
            with self._replay_lock:
                if self._replay_enabled and self._replay_buffer is not None:
                    self._replay_buffer.append(data)
                    self._replay_end_clock = self._capture_clock + self._capture_timeline_frames / rate
                    self._prune_replay_markers_locked(
                        self._replay_buffer.total_frames - self._replay_buffer.frames
                    )
            with self._record_lock:
                if self._writer is not None:
                    remaining = self.MAX_RECORD_SECONDS * rate - self._record_frames
                    amount = min(len(data) // frame_bytes, max(0, remaining))
                    if amount:
                        self._writer.writeframesraw(data[: amount * frame_bytes])
                        self._record_frames += amount
                    if self._record_frames >= self.MAX_RECORD_SECONDS * rate:
                        self._finish_recording()
                        self._error("录音已达到 30 分钟上限，已自动保存。")
                        with self._replay_lock:
                            if not self._replay_enabled and not self.system_relay_enabled:
                                stop.set()

        def silence(frames: int):
            # Large idle intervals are filled in bounded blocks, never as an
            # unbounded allocation. WASAPI emits no packets on idle speakers.
            if frames > 0:
                with self._lock:
                    # The live output already pads silence. Its next packet
                    # must not reuse FIR history from before this idle gap.
                    if self._system_relay_enabled:
                        self._system_relay_needs_reset = True
            while frames > 0 and not stop.is_set():
                amount = min(frames, self._frames)
                consume(bytes(amount * channels * 2))
                frames -= amount

        def worker():
            try:
                while not stop.is_set():
                    try:
                        data, received = queue.get(timeout=0.05)
                    except Empty:
                        if not stream.is_active():
                            raise RuntimeError("系统声音设备已断开或停止。")
                        expected = int((monotonic() - self._capture_clock) * rate)
                        # Stay one short interval behind arriving packets.
                        missing = expected - self._capture_timeline_frames - int(rate * 0.05)
                        silence(max(0, missing))
                        continue
                    packet_frames = len(data) // (channels * 2)
                    gap = int((received - self._capture_clock) * rate) - self._capture_timeline_frames - packet_frames
                    # Normal callback jitter must not insert gaps into audio.
                    if gap > int(rate * 0.075):
                        silence(gap)
                    consume(data, received)
            except Exception as exc:
                if not stop.is_set():
                    self._error("系统声音捕获已停止，请重新选择设备", exc)
                    self._disable_system_relay(f"系统声音捕获已停止，转送已静音：{exc}")
                stop.set()
            finally:
                with self._record_lock:
                    self._finish_recording()
                with self._replay_lock:
                    self._replay_enabled = False
                if self.system_relay_enabled:
                    self._disable_system_relay("系统声音捕获已停止，转送已静音；请重新启用。")

        self._capture_thread = Thread(target=worker, name="SoundDeck capture", daemon=True)
        try:
            self._capture_clock = monotonic()
            stream.start_stream()
            self._capture_thread.start()
        except Exception:
            stop.set()
            self._close_stream(stream)
            self._capture_stream, self._capture_thread, self._capture_device = None, None, None
            raise

    def _stop_capture(self) -> None:
        self._disable_system_relay()
        self._capture_stop.set()
        self._close_stream(self._capture_stream)
        if self._capture_thread is not None and self._capture_thread.ident is not None:
            self._capture_thread.join(timeout=2.0)
            if self._capture_thread.is_alive():
                self._error("音频写入线程尚未停止，请检查磁盘后重试。")
                raise RuntimeError(self.last_error)
        self._capture_stream, self._capture_thread, self._capture_device = None, None, None

    def start_replay(self, loopback_id: int, seconds: int = 60) -> None:
        with self._control:
            self._check_open()
            if not 1 <= int(seconds) <= 60:
                raise ValueError("即时重放长度请选择 1–60 秒。")
            info = self._loopback_info(loopback_id)
            if self.recording and self._capture_device != int(loopback_id):
                raise ValueError("正在录音时，请先结束录音，再更换即时重放的声音设备。")
            if self.system_relay_enabled and self._capture_device != int(loopback_id):
                raise ValueError("即时重放设备必须与系统声音转送相同；请先停止转送，再更换来源。")
            if self._capture_device != int(loopback_id):
                self._stop_capture()
            buffer = PCMReplayBuffer(int(round(info["defaultSampleRate"])),
                                     min(2, int(info["maxInputChannels"])), int(seconds))
            with self._lock:
                self._last_error = None
            try:
                self._ensure_capture(info)
                with self._replay_lock:
                    if self._capture_stop.is_set():
                        raise RuntimeError("系统声音设备已经停止，请重试。")
                    self._replay_buffer = buffer
                    self._replay_end_clock = monotonic()
                    self._replay_markers.clear()
                    self._replay_enabled = True
            except Exception as exc:
                with self._replay_lock:
                    self._replay_enabled = False
                    self._replay_markers.clear()
                self._error("无法启用即时重放，请检查声音设备", exc)
                raise RuntimeError(self.last_error) from exc

    def stop_replay(self) -> None:
        with self._control:
            with self._replay_lock:
                self._replay_enabled = False
                self._replay_buffer = None
                self._replay_markers.clear()
            if not self.recording and not self.system_relay_enabled:
                self._stop_capture()

    def _prune_replay_markers_locked(self, first_frame: int) -> None:
        while self._replay_markers and self._replay_markers[0].frame < first_frame:
            self._replay_markers.popleft()

    def _replay_position_locked(self) -> tuple[PCMReplayBuffer, int, int]:
        buffer = self._replay_buffer
        if buffer is None:
            raise ValueError("还没有可保存的声音；请先启用即时重放并等待片刻。")
        tail_frames = (max(0, int((monotonic() - self._replay_end_clock) * buffer.sample_rate))
                       if self._replay_enabled else 0)
        end_frame = buffer.total_frames + tail_frames
        first_frame = end_frame - min(buffer.max_frames, buffer.frames + tail_frames)
        self._prune_replay_markers_locked(first_frame)
        return buffer, end_frame, tail_frames

    def mark_replay(self) -> ReplayMarker:
        """Mark now in memory; rolling out of the replay ring discards the mark."""
        with self._replay_lock:
            if not self._replay_enabled:
                raise ValueError("请先启用即时重放，再标记值得保存的声音。")
            buffer, end_frame, _tail_frames = self._replay_position_locked()
            self._replay_marker_sequence += 1
            marker = ReplayMarker(end_frame, buffer.sample_rate, self._replay_marker_sequence)
            self._replay_markers.append(marker)
            return marker

    def _snapshot_replay_locked(
        self, seconds: float | None
    ) -> tuple[tuple[bytes, int, int], list[float]]:
        buffer, end_frame, tail_frames = self._replay_position_locked()
        requested_frames = buffer.max_frames
        if seconds is not None:
            try:
                seconds = float(seconds)
            except (TypeError, ValueError) as exc:
                raise ValueError("保存时长请选择大于零且不超过 60 秒的数值。") from exc
            if not isfinite(seconds) or not 0 < seconds <= 60:
                raise ValueError("保存时长请选择大于零且不超过 60 秒的数值。")
            requested_frames = min(buffer.max_frames, int(seconds * buffer.sample_rate))
            if requested_frames < 1:
                raise ValueError("保存时长至少需要包含一个音频帧。")
        frame_bytes = buffer.channels * 2
        # Only synthesize the bounded retained part of a silent tail. The full
        # timeline still advances so marks from long idle periods expire.
        data = buffer.snapshot()
        if tail_frames:
            data += bytes(min(tail_frames, requested_frames) * frame_bytes)
        data = data[-requested_frames * frame_bytes:]
        if not data:
            raise ValueError("还没有可保存的声音；请等待片刻后重试。")
        first_frame = end_frame - len(data) // frame_bytes
        marks = [(marker.frame - first_frame) / buffer.sample_rate
                 for marker in self._replay_markers
                 if first_frame <= marker.frame <= end_frame]
        return (data, buffer.sample_rate, buffer.channels), marks

    def snapshot_replay(self, seconds: float | None = None) -> tuple[bytes, int, int]:
        """Freeze the latest requested duration; shorter available audio is kept."""
        with self._replay_lock:
            return self._snapshot_replay_locked(seconds)[0]

    def snapshot_replay_with_marks(
        self, seconds: float | None = None
    ) -> tuple[tuple[bytes, int, int], list[float]]:
        """Atomically freeze audio plus mark offsets in seconds within that copy."""
        with self._replay_lock:
            return self._snapshot_replay_locked(seconds)

    def save_replay(self, path: Path, snapshot: tuple[bytes, int, int] | None = None) -> Path:
        path = Path(path).resolve()
        with self._control:
            self._check_open()
            if path in self._saving_paths:
                raise ValueError("这个即时重放文件正在保存，请选择另一个文件名。")
            with self._record_lock:
                if self._writer is not None and path == self._record_path:
                    raise ValueError("请为即时重放选择另一个文件名，避免覆盖当前录音。")
            data, rate, channels = snapshot if snapshot is not None else self.snapshot_replay()
            if not data or rate < 1 or channels < 1 or len(data) % (channels * 2):
                raise ValueError("即时重放快照不包含有效的完整音频帧。")
            self._saving_paths.add(path)
        # Disk I/O happens outside the replay lock; capture continues normally.
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(temporary), "wb") as writer:
                writer.setnchannels(channels)
                writer.setsampwidth(2)
                writer.setframerate(rate)
                writer.writeframes(data)
            temporary.replace(path)
        except Exception as exc:
            temporary.unlink(missing_ok=True)
            self._error("无法保存即时重放", exc)
            raise
        finally:
            with self._control:
                self._saving_paths.discard(path)
        return path

    def start_recording(self, loopback_id: int, path: Path) -> None:
        with self._control:
            self._check_open()
            if self.recording:
                raise ValueError("已经在录音，请先停止当前录音。")
            info = self._loopback_info(loopback_id)
            if self.replay_enabled and self._capture_device != int(loopback_id):
                raise ValueError("录音设备必须与即时重放相同；请先更换即时重放设备。")
            if self.system_relay_enabled and self._capture_device != int(loopback_id):
                raise ValueError("录音设备必须与系统声音转送相同；请先停止转送，再更换来源。")
            path = Path(path).resolve()
            if path in self._saving_paths:
                raise ValueError("这个文件正在保存即时重放，请使用另一个录音文件名。")
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                self._ensure_capture(info)
                writer = wave.open(str(path), "wb")
                try:
                    writer.setnchannels(self._capture_channels)
                    writer.setsampwidth(2)
                    writer.setframerate(self._capture_rate)
                except Exception:
                    writer.close()
                    raise
                with self._record_lock:
                    if self._capture_stop.is_set():
                        writer.close()
                        raise RuntimeError("系统声音设备已经停止，请重试。")
                    self._record_path, self._record_frames = path, 0
                    self._record_rate = self._capture_rate
                    self._writer = writer
                with self._lock:
                    self._last_error = None
            except Exception as exc:
                if not self.replay_enabled and not self.system_relay_enabled:
                    self._stop_capture()
                self._error("无法开始录音，请检查设备和保存位置", exc)
                raise RuntimeError(self.last_error) from exc

    def _finish_recording(self) -> None:
        writer, self._writer = self._writer, None
        if writer is not None:
            try:
                writer.close()
            except Exception as exc:
                self._error("录音文件保存失败，请检查磁盘空间", exc)

    def stop_recording(self) -> Path | None:
        with self._control:
            with self._record_lock:
                self._finish_recording()
                path = self._record_path
            if not self.replay_enabled and not self.system_relay_enabled:
                self._stop_capture()
            return path

    @property
    def recording(self) -> bool:
        with self._record_lock:
            return self._writer is not None

    @property
    def playing(self) -> bool:
        with self._lock:
            return self._clip is not None

    @property
    def record_seconds(self) -> float:
        with self._record_lock:
            return self._record_frames / self._record_rate

    @property
    def replay_enabled(self) -> bool:
        with self._replay_lock:
            return self._replay_enabled

    @property
    def replay_seconds(self) -> float:
        with self._replay_lock:
            buffer = self._replay_buffer
            if buffer is None:
                return 0.0
            tail = max(0.0, monotonic() - self._replay_end_clock) if self._replay_enabled else 0.0
            return min(buffer.max_frames / buffer.sample_rate, buffer.seconds + tail)

    @property
    def output_peak(self) -> float:
        with self._lock:
            return self._output_peak

    @property
    def mic_peak(self) -> float:
        with self._lock:
            return self._mic_peak

    @property
    def system_relay_enabled(self) -> bool:
        with self._lock:
            return self._system_relay_enabled

    @property
    def system_relay_peak(self) -> float:
        with self._lock:
            return self._system_relay_peak

    @property
    def system_relay_error(self) -> str | None:
        with self._lock:
            return self._system_relay_error

    @property
    def mic_voice_state(self) -> str:
        with self._lock:
            return self._mic_voice_state

    @property
    def mic_voice_error(self) -> str | None:
        with self._lock:
            return self._mic_voice_error

    @property
    def mic_voice_dropped_chunks(self) -> int:
        with self._lock:
            return self._mic_voice_dropped_chunks

    @property
    def last_mix_peak(self) -> float:
        with self._lock:
            return self._last_mix_peak

    @property
    def limiter_gain(self) -> float:
        with self._lock:
            return self._output_limiter.gain

    @property
    def limited(self) -> bool:
        with self._lock:
            return self._output_limiter.gain < 0.9995

    @property
    def last_error(self) -> str | None:
        with self._control:
            stream = self._output_stream
            if stream is not None and not self._closed:
                try:
                    if not stream.is_active():
                        self._error("播放设备已停止或断开，请重新启动音频输出。")
                        self.stop_system_relay()
                        self._disable_system_relay("播放设备已停止或断开，系统声音转送已静音。")
                        with self._lock:
                            self._clip = None
                            self._mic_peak = self._output_peak = 0.0
                except Exception as exc:
                    self._error("无法访问播放设备，请重新启动音频输出", exc)
                    self.stop_system_relay()
                    self._disable_system_relay(f"无法访问播放设备，系统声音转送已静音：{exc}")
            with self._lock:
                return self._last_error

    def close(self) -> None:
        with self._control:
            if self._closed:
                return
            self.stop_recording()
            self.stop_replay()
            self.stop_output()
            if self._p is not None:
                self._p.terminate()
            self._closed = True
