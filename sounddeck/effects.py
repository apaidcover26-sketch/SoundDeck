"""Offline clip processing, using Spotify Pedalboard's Rubber Band engine.

Public audio buffers are frame-major float32 arrays (frames, channels). The
original buffer is never changed. Pedalboard's time_stretch controls tempo and
pitch independently; this is intentionally not ordinary sample-rate conversion.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

import numpy as np
from pedalboard import Compressor, HighpassFilter, LowpassFilter, Pedalboard, Reverb, time_stretch
from pedalboard.io import AudioFile
from scipy.signal import butter, sosfilt

from .loudness import normalization_gain_db
from .preset_catalog import BUILTIN_PRESETS, CATALOG, render_preset, resolve_preset_name


PRESETS = (BUILTIN_PRESETS[0],) + tuple(CATALOG) + BUILTIN_PRESETS[1:]
AUDIO_EXTENSIONS = frozenset({".wav", ".mp3", ".flac", ".ogg", ".aif", ".aiff"})
# Decoded with FFmpeg (PyAV, already bundled for subtitle recognition). Only
# the sound track is used; video frames are never decoded.
MEDIA_AUDIO_EXTENSIONS = frozenset({".m4a", ".aac", ".wma", ".opus", ".amr", ".ac3", ".ape", ".mka"})
VIDEO_EXTENSIONS = frozenset({".mp4", ".m4v", ".mkv", ".mov", ".avi", ".flv", ".webm", ".wmv", ".ts", ".3gp", ".mpg", ".mpeg"})
SUPPORTED_EXTENSIONS = AUDIO_EXTENSIONS | MEDIA_AUDIO_EXTENSIONS | VIDEO_EXTENSIONS
IMPORT_FILTER = "音频和视频 ({});;所有文件 (*)".format(" ".join("*" + suffix for suffix in sorted(SUPPORTED_EXTENSIONS)))
MAX_DURATION_SECONDS = 30 * 60
# An additional decoded-buffer budget bounds memory use for high-rate files.
MAX_AUDIO_BYTES = 256 * 1024 * 1024
_CHUNK_FRAMES = 65_536
_FADE_SECONDS = 0.005
_ECHO_DELAY_SECONDS = 0.24
_ECHO_REPEATS = 5
_TEMPLE_TAIL_SECONDS = 2.4
_TEMPLE_END_FADE_SECONDS = 0.4
_TEMPLE_REFLECTIONS = ((0.24, 0.22), (0.48, 0.12), (0.76, 0.07), (1.08, 0.04))


@dataclass(frozen=True)
class EffectSettings:
    reverse: bool = False
    semitones: float = 0.0
    speed: float = 1.0
    preset: str = "原声"
    gain_db: float = 0.0
    normalize: bool = False

    def __post_init__(self):
        object.__setattr__(self, "preset", resolve_preset_name(self.preset))


def _sample_rate(value: int) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("采样率无效。")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("采样率无效。") from exc
    if not math.isfinite(number) or not number.is_integer() or not 8_000 <= number <= 192_000:
        raise ValueError("采样率必须在 8000 到 192000 Hz 之间。")
    return int(number)


def _check_size(frames: int, channels: int, sample_rate: int) -> None:
    if channels not in (1, 2):
        raise ValueError("只支持单声道或双声道音频，请先把多声道音频转换为立体声。")
    if frames <= 0:
        raise ValueError("音频为空。")
    if frames > sample_rate * MAX_DURATION_SECONDS:
        raise ValueError("音频或处理后的音频不能超过 30 分钟。")
    if frames * channels * np.dtype(np.float32).itemsize > MAX_AUDIO_BYTES:
        raise ValueError("音频解码后超过 256 MB 内存上限，请截取较短片段。")


def _audio_array(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    array = np.asarray(audio)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        raise ValueError("音频应为帧 × 声道的二维数组。")
    _check_size(array.shape[0], array.shape[1], sample_rate)
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.complexfloating):
        raise ValueError("音频必须是实数采样。")
    if not np.isfinite(array).all():
        raise ValueError("音频包含无效的 NaN 或无限大采样。")
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.array(array, dtype=np.float32, order="C", copy=True)
    if not np.isfinite(result).all():
        raise ValueError("音频采样超出了浮点数范围。")
    return result


def _load_media(path: Path) -> tuple[np.ndarray, int]:
    """Decode the first sound track of a video or FFmpeg-only audio file.

    More than two channels are mixed down to stereo. The decoded length is
    checked while reading, so a long film fails early instead of filling memory.
    """
    import av

    try:
        container = av.open(str(path))
    except Exception as exc:
        raise ValueError(f"无法打开这个文件，可能已损坏或格式不受支持：{path.name}") from exc
    with container:
        streams = [stream for stream in container.streams.audio]
        if not streams:
            raise ValueError(f"这个文件里没有声音：{path.name}")
        stream = streams[0]
        sample_rate = _sample_rate(stream.rate or stream.codec_context.sample_rate)
        source_channels = int(stream.codec_context.channels or 2)
        channels = 1 if source_channels == 1 else 2
        resampler = av.AudioResampler(format="fltp", layout="mono" if channels == 1 else "stereo", rate=sample_rate)
        chunks: list[np.ndarray] = []
        frames = 0

        def keep(converted):
            nonlocal frames
            for frame in converted:
                block = frame.to_ndarray().astype(np.float32, copy=False)
                if block.ndim != 2 or block.shape[0] != channels or not block.shape[1]:
                    continue
                frames += block.shape[1]
                _check_size(frames, channels, sample_rate)
                chunks.append(np.nan_to_num(block, nan=0.0, posinf=1.0, neginf=-1.0))

        try:
            for packet in container.demux(stream):
                for frame in packet.decode():
                    keep(resampler.resample(frame))
            keep(resampler.resample(None))
        except ValueError:
            raise
        except Exception as exc:
            if not chunks:
                raise ValueError(f"无法解码这个文件的声音：{path.name}") from exc
            # A damaged tail keeps what decoded cleanly before it.
    _check_size(frames, channels, sample_rate)
    audio = np.ascontiguousarray(np.concatenate(chunks, axis=1).T, dtype=np.float32)
    np.clip(audio, -1.0, 1.0, out=audio)
    return audio, sample_rate


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    """Decode the sound of an audio or video file, with bounded reads."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError("支持常见音频（WAV、MP3、FLAC、M4A 等）和视频（MP4、MKV、MOV 等）文件。")
    if not path.is_file():
        raise FileNotFoundError(f"找不到文件：{path}")
    if suffix not in AUDIO_EXTENSIONS:
        return _load_media(path)
    with AudioFile(str(path), "r") as source:
        sample_rate = _sample_rate(source.samplerate)
        channels = int(source.num_channels)
        # Check the header before allocating decoded samples. Some MP3 headers
        # are estimates, so the running frame count below is checked as well.
        _check_size(int(source.frames), channels, sample_rate)
        chunks: list[np.ndarray] = []
        frames = 0
        while True:
            chunk = source.read(_CHUNK_FRAMES)
            if chunk.shape[1] == 0:
                break
            frames += chunk.shape[1]
            _check_size(frames, channels, sample_rate)
            if chunk.shape[0] != channels or not np.isfinite(chunk).all():
                raise ValueError("音频文件包含无效采样或声道信息。")
            chunks.append(chunk)
        _check_size(frames, channels, sample_rate)
        # Move to the application's frame-major layout once after decoding.
        audio = np.ascontiguousarray(np.concatenate(chunks, axis=1).T, dtype=np.float32)
    np.clip(audio, -1.0, 1.0, out=audio)
    return audio, sample_rate


def save_audio(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write a portable 24-bit PCM WAV; caller controls the destination."""
    path = Path(path)
    if path.suffix.lower() != ".wav":
        raise ValueError("导出文件请使用 .wav 扩展名。")
    sample_rate = _sample_rate(sample_rate)
    array = _audio_array(audio, sample_rate)
    np.clip(array, -1.0, 1.0, out=array)
    with AudioFile(
        str(path), "w", samplerate=sample_rate,
        num_channels=array.shape[1], bit_depth=24,
    ) as destination:
        # Set the channel-major layout explicitly, including for 1-2 frame files.
        destination.write(np.empty((array.shape[1], 0), dtype=np.float32))
        for start in range(0, array.shape[0], _CHUNK_FRAMES):
            destination.write(np.ascontiguousarray(array[start:start + _CHUNK_FRAMES].T))


def _settings_values(settings: EffectSettings) -> tuple[float, float, float]:
    if not isinstance(settings.normalize, (bool, np.bool_)):
        raise ValueError("自动统一音量开关必须是布尔值。")
    if settings.preset not in PRESETS:
        raise ValueError("未知变音预设。")
    try:
        semitones, speed, gain_db = map(float, (settings.semitones, settings.speed, settings.gain_db))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("效果参数必须是有效数字。") from exc
    if not all(math.isfinite(value) for value in (semitones, speed, gain_db)):
        raise ValueError("效果参数必须是有限数字。")
    if not -24.0 <= semitones <= 24.0:
        raise ValueError("音调范围为 -24 到 +24 半音。")
    if not 0.5 <= speed <= 2.0:
        raise ValueError("速度范围为 0.5 到 2.0 倍。")
    if not -60.0 <= gain_db <= 18.0:
        raise ValueError("音量增益范围为 -60 到 +18 dB。")
    preset_pitch = {"低沉": -5.0, "清亮": 5.0, "佛祖回声": -2.0}.get(settings.preset, 0.0)
    if settings.preset in CATALOG:
        preset_pitch = CATALOG[settings.preset].pitch
    pitch = float(np.clip(semitones + preset_pitch, -24.0, 24.0))
    return pitch, speed, gain_db


def _echo(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    delay = max(1, round(sample_rate * _ECHO_DELAY_SECONDS))
    result = np.zeros((len(audio) + delay * _ECHO_REPEATS, audio.shape[1]), dtype=np.float32)
    result[:len(audio)] = audio
    for repeat in range(1, _ECHO_REPEATS + 1):
        offset = repeat * delay
        result[offset:offset + len(audio)] += audio * (0.38 ** repeat)
    return result


def _temple_echo(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Clear direct speech with delayed reflections and a finite hall tail.

    Process the wet reverb in bounded chunks with persistent state; avoid
    allocating another full padded, transposed clip. A smooth 400 ms fade
    brings the finite 2.4-second tail to silence instead of cutting the hall
    decay abruptly. The source is never modified.
    """
    frames = len(audio) + round(sample_rate * _TEMPLE_TAIL_SECONDS)
    _check_size(frames, audio.shape[1], sample_rate)
    result = np.zeros((frames, audio.shape[1]), dtype=np.float32)
    hall = Pedalboard([Reverb(room_size=0.84, damping=0.55, wet_level=0.18,
                             dry_level=0.0, width=0.9, freeze_mode=0.0)])
    for start in range(0, frames, _CHUNK_FRAMES):
        count = min(_CHUNK_FRAMES, frames - start)
        chunk = np.zeros((audio.shape[1], count), dtype=np.float32)
        available = min(count, max(0, len(audio) - start))
        if available:
            chunk[:, :available] = audio[start:start + available].T
        result[start:start + count] = hall(chunk, sample_rate, reset=False).T
    for start in range(0, len(audio), _CHUNK_FRAMES):
        source = audio[start:start + _CHUNK_FRAMES]
        result[start:start + len(source)] += source * np.float32(0.85)
        for delay_seconds, level in _TEMPLE_REFLECTIONS:
            offset = round(sample_rate * delay_seconds)
            result[start + offset:start + offset + len(source)] += source * np.float32(level)
    fade = min(round(sample_rate * _TEMPLE_END_FADE_SECONDS), frames)
    if fade > 1:
        result[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
    return result


def _fade_edges(audio: np.ndarray, sample_rate: int) -> None:
    # Limit fades to one quarter of very short clips to retain their content.
    count = min(round(sample_rate * _FADE_SECONDS), len(audio) // 4)
    if count >= 2:
        envelope = np.linspace(0.0, 1.0, count, dtype=np.float32)[:, None]
        audio[:count] *= envelope
        audio[-count:] *= envelope[::-1]


def process_audio(audio: np.ndarray, sr: int, settings: EffectSettings, *, include_tail: bool = True, realtime: bool = False) -> np.ndarray:
    """Render reverse, independent pitch/tempo, a preset and volume to a copy.

    A short edge fade suppresses start/stop clicks. Over-range output is reduced
    uniformly before clipping, preserving stereo balance and avoiding hard
    clipping. The echo presets append finite 1.2/2.4-second tails.
    Optional gated weighted-RMS normalization follows the preset and precedes
    the user's manual gain. It does not compress or change channel balance.
    """
    sample_rate = _sample_rate(sr)
    pitch, speed, gain_db = _settings_values(settings)
    # Validate predicted output before potentially expensive allocations.
    source_shape = np.shape(audio)
    if len(source_shape) in (1, 2):
        channels = 1 if len(source_shape) == 1 else source_shape[1]
        predicted_frames = max(1, math.ceil(source_shape[0] / speed))
        if settings.preset == "回声":
            predicted_frames += round(sample_rate * _ECHO_DELAY_SECONDS) * _ECHO_REPEATS
        elif settings.preset == "佛祖回声":
            predicted_frames += round(sample_rate * _TEMPLE_TAIL_SECONDS)
        elif include_tail and settings.preset in CATALOG:
            predicted_frames += round(sample_rate * CATALOG[settings.preset].tail_seconds)
        _check_size(predicted_frames, channels, sample_rate)
    result = _audio_array(audio, sample_rate)
    # Audio devices use normalized floating-point samples. Bound unexpected
    # over-range input before it reaches native DSP or a multiplication.
    np.clip(result, -1.0, 1.0, out=result)
    if settings.reverse:
        result = np.ascontiguousarray(result[::-1])
    # The low-latency granular shifter spreads very low/octave-down tones.
    # Use the accurate engine for deep monster shifts, even on live windows.
    live_pitch = realtime and settings.preset in CATALOG and speed == 1.0 and pitch >= -7
    if (pitch != 0.0 or speed != 1.0) and not live_pitch:
        # Tiny clips need enough zero padding for the FFT engine to infer the
        # channel layout and analyze a window; remove that padding afterwards.
        short_frames = len(result) if len(result) < 1_024 else None
        stretch_input = result
        if short_frames is not None:
            stretch_input = np.pad(result, ((0, 1_024 - len(result)), (0, 0)))
        result = np.ascontiguousarray(time_stretch(
            np.ascontiguousarray(stretch_input.T),
            samplerate=sample_rate,
            stretch_factor=speed,
            pitch_shift_in_semitones=pitch,
            high_quality=True,
            # Formant changes are part of the low/high voice presets.
            preserve_formants=(CATALOG[settings.preset].preserve_formants if settings.preset in CATALOG
                               else settings.preset not in ("低沉", "清亮")),
        ).T, dtype=np.float32)
        if short_frames is not None:
            result = np.ascontiguousarray(result[:max(1, round(short_frames / speed))])

    if settings.preset == "机器人":
        # Ring modulation produces metallic sidebands without requiring a model.
        phase = np.arange(len(result), dtype=np.float64) * (2.0 * np.pi * 70.0 / sample_rate)
        result *= (0.3 + 0.7 * np.cos(phase)).astype(np.float32)[:, None]
        result = np.tanh(result * 2.5).astype(np.float32) * 0.75
    elif settings.preset == "电话":
        upper = min(3_400.0, sample_rate * 0.45)
        coefficients = butter(4, (300.0, upper), btype="bandpass", fs=sample_rate, output="sos")
        result = sosfilt(coefficients, result, axis=0).astype(np.float32)
    elif settings.preset == "回声":
        result = _echo(result, sample_rate)
    elif settings.preset == "佛祖回声":
        result = _temple_echo(result, sample_rate)
    elif settings.preset == "广播":
        board = Pedalboard([
            HighpassFilter(cutoff_frequency_hz=90.0),
            LowpassFilter(cutoff_frequency_hz=min(6_000.0, sample_rate * 0.45)),
            Compressor(threshold_db=-18.0, ratio=3.0, attack_ms=5.0, release_ms=100.0),
        ])
        result = np.ascontiguousarray(board(np.ascontiguousarray(result.T), sample_rate).T)
    elif settings.preset in CATALOG:
        result = render_preset(result, sample_rate, CATALOG[settings.preset], include_tail=include_tail,
                               pitch_shift=pitch if live_pitch else 0, realtime=realtime)

    _check_size(len(result), result.shape[1], sample_rate)
    if not np.isfinite(result).all():
        raise ValueError("音频处理产生了无效采样，请换一段音频。")
    if settings.normalize:
        result *= np.float32(10.0 ** (normalization_gain_db(result, sample_rate) / 20.0))
    result *= np.float32(10.0 ** (gain_db / 20.0))
    if not np.isfinite(result).all():
        raise ValueError("音频处理产生了无效采样，请减小音量增益。")
    peak = float(np.max(np.abs(result)))
    if peak > 1.0:
        result /= np.float32(peak)
    np.clip(result, -1.0, 1.0, out=result)
    _fade_edges(result, sample_rate)
    return np.ascontiguousarray(result, dtype=np.float32)
