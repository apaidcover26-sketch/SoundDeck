"""Data-only Pedalboard effect chains; no external plugins or executable presets."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys

import numpy as np
import pedalboard as pb

from .autotune import apply_autotune
from .preset_aliases import PRESET_ALIASES

BUILTIN_PRESETS = ("原声", "低沉", "清亮", "机器人", "电话", "回声", "广播", "佛祖回声")
PLUGIN_PARAMETERS = {
    "Bitcrush": {"bit_depth": (2, 24)},
    "Chorus": {"rate_hz": (0.05, 12), "depth": (0, 1), "centre_delay_ms": (1, 30), "feedback": (-0.7, 0.7), "mix": (0, 1)},
    "Compressor": {"threshold_db": (-50, 0), "ratio": (1, 12), "attack_ms": (0.1, 100), "release_ms": (10, 1000)},
    "Delay": {"delay_seconds": (0.01, 1), "feedback": (0, 0.7), "mix": (0, 0.7)},
    "Distortion": {"drive_db": (0, 30)},
    "Gain": {"gain_db": (-30, 6)},
    "HighpassFilter": {"cutoff_frequency_hz": (20, 2000)},
    "LowpassFilter": {"cutoff_frequency_hz": (300, 18000)},
    "HighShelfFilter": {"cutoff_frequency_hz": (200, 16000), "gain_db": (-18, 12), "q": (0.3, 4)},
    "LowShelfFilter": {"cutoff_frequency_hz": (40, 3000), "gain_db": (-18, 12), "q": (0.3, 4)},
    "PeakFilter": {"cutoff_frequency_hz": (60, 16000), "gain_db": (-18, 12), "q": (0.3, 8)},
    "Phaser": {"rate_hz": (0.05, 12), "depth": (0, 1), "centre_frequency_hz": (100, 6000), "feedback": (-0.7, 0.7), "mix": (0, 1)},
    "Resample": {"target_sample_rate": (2000, 48000)},
    "Reverb": {"room_size": (0, 0.95), "damping": (0, 1), "wet_level": (0, 0.7), "dry_level": (0.2, 1), "width": (0, 1)},
}


@dataclass(frozen=True)
class Preset:
    name: str
    category: str
    description: str
    pitch: float
    preserve_formants: bool
    tail_seconds: float
    history_seconds: float
    plugins: tuple[tuple[str, tuple[tuple[str, float], ...]], ...]
    processor: str = "none"


def _number(value, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError("预设参数超出范围或不是有限数字。")
    return float(value)


def load_catalog(path: Path) -> dict[str, Preset]:
    if not path.is_file():
        return {}
    if path.stat().st_size > 1024 * 1024:
        raise ValueError("预设文件超过 1 MB。")
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict) or set(payload) != {"version", "presets"} or type(payload["version"]) is not int or payload["version"] != 1:
        raise ValueError("预设文件格式无效。")
    entries = payload["presets"]
    if not isinstance(entries, list) or len(entries) > 1000:
        raise ValueError("预设列表过长或格式无效。")
    presets = {}
    for item in entries:
        if not isinstance(item, dict) or item.keys() - {"name", "category", "description", "pitch", "preserve_formants", "tail_seconds", "history_seconds", "plugins", "processor"}:
            raise ValueError("预设包含未知字段。")
        name = item.get("name")
        if not isinstance(name, str) or not name.strip() or len(name) > 64 or name in presets or name in BUILTIN_PRESETS:
            raise ValueError("预设名称为空、重复或过长。")
        text = [item.get("category", "音效"), item.get("description", "")]
        if any(not isinstance(value, str) or len(value) > 240 for value in text):
            raise ValueError("预设说明无效。")
        preserve = item.get("preserve_formants", True)
        if not isinstance(preserve, bool):
            raise ValueError("共振峰保护必须为布尔值。")
        processor = item.get("processor", "none")
        if not isinstance(processor, str) or processor not in {"none", "belial", "autotune"}:
            raise ValueError("未知人声处理器。")
        plugins = item.get("plugins", [])
        if not isinstance(plugins, list) or len(plugins) > 8:
            raise ValueError("每个预设最多使用 8 个效果。")
        chain = []
        for plugin in plugins:
            if not isinstance(plugin, dict) or set(plugin) != {"type", "parameters"}:
                raise ValueError("效果链格式无效。")
            kind, parameters = plugin["type"], plugin["parameters"]
            if not isinstance(kind, str) or kind not in PLUGIN_PARAMETERS or not isinstance(parameters, dict) or parameters.keys() - PLUGIN_PARAMETERS[kind].keys():
                raise ValueError("未知效果或效果参数。")
            validated = {key: _number(value, *PLUGIN_PARAMETERS[kind][key]) for key, value in parameters.items()}
            getattr(pb, kind)(**validated)
            chain.append((kind, tuple(validated.items())))
        presets[name] = Preset(name, *text, _number(item.get("pitch", 0), -24, 24), preserve,
                               _number(item.get("tail_seconds", 0), 0, 4),
                               _number(item.get("history_seconds", 0.4), 0.4, 1.2), tuple(chain), processor)
    return presets


def catalog_path() -> Path:
    root = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]
    if root.name == "source":
        root = root.parent
    return root / "presets" / "pedalboard.json"


CATALOG = load_catalog(catalog_path())


def resolve_preset_name(name):
    """Only known retired names migrate; unknown names still fail validation."""
    if isinstance(name, str):
        target = PRESET_ALIASES.get(name, name)
        if target in CATALOG or target in BUILTIN_PRESETS:
            return target
    return name


def _belial_texture(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    # A slow ring sideband roughens the voice without the robot's 70 Hz buzz.
    result = audio.copy()
    for start in range(0, len(result), 65536):
        count = min(65536, len(result) - start)
        phase = (np.arange(count, dtype=np.float64) + start) * (2 * np.pi * 32 / sample_rate)
        carrier = (0.64 + 0.36 * np.cos(phase)).astype(np.float32)
        result[start:start + count] *= carrier[:, None]
    return result


def render_preset(audio: np.ndarray, sample_rate: int, preset: Preset, *, include_tail: bool = True, pitch_shift: float = 0, realtime: bool = False) -> np.ndarray:
    if pitch_shift:
        # The native pitch plugin compensates its own latency when reset=True.
        # Treat each history window as a complete buffer before the other DSP.
        original_frames = len(audio)
        shifted_input = np.pad(audio, ((0, max(0, 1024 - original_frames)), (0, 0)))
        audio = np.ascontiguousarray(pb.PitchShift(semitones=pitch_shift)(
            np.ascontiguousarray(shifted_input.T), sample_rate, reset=True).T[:original_frames])
    if preset.processor == "autotune":
        audio = apply_autotune(audio, sample_rate, realtime=realtime)
    elif preset.processor == "belial":
        audio = _belial_texture(audio, sample_rate)
    plugins = []
    for kind, pairs in preset.plugins:
        parameters = dict(pairs)
        if "cutoff_frequency_hz" in parameters:
            parameters["cutoff_frequency_hz"] = min(parameters["cutoff_frequency_hz"], sample_rate * 0.45)
        if "target_sample_rate" in parameters:
            parameters["target_sample_rate"] = min(parameters["target_sample_rate"], sample_rate)
        plugins.append(getattr(pb, kind)(**parameters))
    board = pb.Pedalboard(plugins)
    frames = len(audio) + (round(sample_rate * preset.tail_seconds) if include_tail else 0)
    result = np.empty((frames, audio.shape[1]), dtype=np.float32)
    written = 0

    def consume(chunk):
        nonlocal written
        output = board(chunk, sample_rate, reset=False).T
        count = min(len(output), frames - written)
        result[written:written + count] = output[:count]
        written += count

    for start in range(0, frames, 65536):
        count = min(65536, frames - start)
        # Explicit channel-major layout, including very short stereo buffers.
        chunk = np.zeros((audio.shape[1], max(64, count)), dtype=np.float32)
        available = min(count, max(0, len(audio) - start))
        if available:
            chunk[:, :available] = audio[start:start + available].T
        consume(chunk)
    # Resample buffers filter latency with reset=False. Drain that native state
    # instead of padding missing output with silence or losing the last words.
    for _ in range(16):
        if written >= frames:
            break
        consume(np.zeros((audio.shape[1], 4096), dtype=np.float32))
    if written != frames:
        raise ValueError("效果链未输出完整音频。")
    if include_tail and preset.tail_seconds:
        fade = min(round(sample_rate * 0.2), frames - len(audio))
        if fade > 1:
            result[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)[:, None]
    return result
