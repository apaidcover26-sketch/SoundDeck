"""Manage independent clip/live RVC workers without importing Torch in Qt."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import math
import sys
import threading
import numpy as np

from .effects import EffectSettings, process_audio
from .preset_catalog import CATALOG
from .rvc_backend import RVCBackend, RVCConfig, RVCCancelled
from .rvc_models import RvcSettings


def default_runtime() -> dict:
    root = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]
    if root.name == "source" and (root.parent / "rvc-runtime" / "python.exe").is_file():
        root = root.parent
    python = root / "rvc-runtime" / "python.exe"
    if not python.is_file() and not getattr(sys, "frozen", False):
        python = root.parents[1] / "work" / "rvc-venv" / "Scripts" / "python.exe"
    return {
        "python_executable": str(python), "rvc_root": str(root / "vendor" / "rvc"),
        "hubert_dir": str(root / "rvc-assets" / "hubert_base"),
        "rmvpe_path": str(root / "rvc-assets" / "rmvpe.pt"),
        "device": "auto", "threads": 4, "request_timeout": 180.0,
        "live_gpu_priority": True,
    }


def _runtime(values: dict | None) -> dict:
    if values is not None and not isinstance(values, dict):
        raise ValueError("RVC 运行环境设置必须是对象。")
    result = default_runtime()
    unknown = set(values or {}) - set(result)
    if unknown:
        raise ValueError("RVC 运行环境设置包含未知参数。")
    defaults = dict(result)
    result.update(values or {})
    for key in ("python_executable", "rvc_root", "hubert_dir", "rmvpe_path"):
        if not isinstance(result[key], str) or not result[key].strip() or "\x00" in result[key]:
            raise ValueError("RVC 运行环境路径无效。")
        # A saved absolute path outlives the folder it pointed into: after
        # unpacking a newer release beside (or instead of) the old one, the
        # library still named the previous version's runtime. Prefer the copy
        # shipped with this program whenever the saved location is gone.
        try:
            stale = not Path(result[key]).exists() and Path(defaults[key]).exists()
        except OSError:
            stale = False
        if stale:
            result[key] = defaults[key]
    if isinstance(result["threads"], bool) or not isinstance(result["threads"], int):
        raise ValueError("RVC 线程数必须是整数。")
    timeout = result["request_timeout"]
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout):
        raise ValueError("RVC 等待时间必须是有限数字。")
    # Config validation is deliberately independent of optional dependency availability.
    RVCConfig(**result)
    return result


class LiveProcessor:
    def __init__(self, mode, settings, effects, backend=None):
        self.mode, self.settings, self.backend = mode, settings, backend
        # A live stream must preserve capture time; these tools are clip-only.
        self.effects = replace(effects, reverse=False, speed=1.0, normalize=False)
        self.history_seconds = (1.2 if mode in {"effects", "both"}
                                and effects.preset in {"回声", "佛祖回声"} else 0.4)
        if mode in {"effects", "both"} and effects.preset in CATALOG:
            self.history_seconds = CATALOG[effects.preset].history_seconds
        # Independent pitch windows have different phase origins. Keep their
        # splice brief so a held vowel does not dip for 40 ms every 200 ms.
        self.overlap_seconds = 0.04
        if mode in {"effects", "both"} and effects.preset in CATALOG:
            preset = CATALOG[effects.preset]
            if preset.pitch or effects.semitones or preset.processor != "none":
                self.overlap_seconds = 0.008
        self.info = dict(getattr(backend, "info", {}))
        self._closed = threading.Event()
        # A backend with rolling state converts only the new block. The voice
        # stream then skips its own history/overlap windows for the RVC stage.
        self.streaming = callable(getattr(backend, "stream", None))
        self.stream_hop_seconds = 0.16
        self.stream_seconds = 0.0
        self.stream_silent = False
        self._effect_history = None
        self._effect_held = None

    def process_block(self, block, sample_rate, cancel, gap=False):
        """Streaming counterpart of ``process``: one hop in, one hop out."""
        if self._closed.is_set() or cancel.is_set():
            raise RVCCancelled("实时变声已停止。")
        data = np.asarray(block, dtype=np.float32)
        mono = data if data.ndim == 1 else data.mean(axis=1, dtype=np.float32)
        result, details = self.backend.stream(mono, sample_rate, self.settings, cancel, reset=bool(gap))
        self.stream_seconds, self.stream_silent = details["seconds"], details["silent"]
        if self.mode == "both":
            result = self._stream_effects(result, sample_rate, gap)
        if self._closed.is_set() or cancel.is_set():
            raise RVCCancelled("实时变声已停止。")
        return result, sample_rate

    def _stream_effects(self, converted, rate, gap):
        """Apply the live effect to converted blocks, delayed by one overlap.

        Each window is [history | new block]. The last ``overlap`` samples of a
        window are held back and crossfaded with the next window's rendering
        of the same instant, exactly like the windowed path, without waiting
        for future input.
        """
        history_frames = round(self.history_seconds * rate)
        overlap = max(1, round(self.overlap_seconds * rate))
        if gap or self._effect_history is None or len(self._effect_history) != history_frames:
            self._effect_history = np.zeros((history_frames, 1), np.float32)
            self._effect_held = None
        window = np.concatenate((self._effect_history, converted), axis=0)
        extra = {"include_tail": False, "realtime": True} if self.effects.preset in CATALOG else {}
        processed = np.asarray(process_audio(window, rate, self.effects, **extra)[:len(window)], dtype=np.float32)
        if processed.ndim == 1:
            processed = processed[:, None]
        if len(processed) < len(window):
            processed = np.pad(processed, ((0, len(window) - len(processed)), (0, 0)))
        body = processed[-(len(converted) + overlap):].copy()
        fade = (np.arange(1, overlap + 1, dtype=np.float32) / (overlap + 1))[:, None]
        held = self._effect_held
        if held is not None and held.shape == body[:overlap].shape:
            body[:overlap] = held * (1.0 - fade) + body[:overlap] * fade
        else:
            body[:overlap] *= fade
        self._effect_held = body[len(converted):].copy()
        if history_frames:
            self._effect_history = window[-history_frames:].copy()
        return body[:len(converted)]

    def process(self, audio, sample_rate, cancel):
        if self._closed.is_set() or cancel.is_set():
            raise RVCCancelled("实时变声已停止。")
        result, rate = audio, sample_rate
        if self.backend is not None:
            result, rate = self.backend.convert(result, rate, self.settings, cancel)
        if self.mode in {"effects", "both"}:
            count = len(result)
            # Keep the causal part of echo/reverb; the stream supplies history.
            extra = {"include_tail": False, "realtime": True} if self.effects.preset in CATALOG else {}
            result = process_audio(result, rate, self.effects, **extra)[:count]
        if self._closed.is_set() or cancel.is_set():
            raise RVCCancelled("实时变声已停止。")
        return result, rate

    def close(self):
        self._closed.set()
        if self.backend is not None:
            self.backend.close()


class RvcService:
    def __init__(self, runtime_dict=None, *, backend_factory=RVCBackend):
        self._runtime = _runtime(runtime_dict)
        self._factory = backend_factory
        self._lock = threading.Lock()
        self._clip_backend = None
        self._live = []
        self._render_cancels = []
        self._closed = False
        # Length of one live block. Shorter means less delay and more GPU
        # calls per second; the worker needs a whole number of 10 ms frames.
        self.live_hop_seconds = 0.16

    @property
    def runtime(self):
        with self._lock:
            return dict(self._runtime)

    def runtime_fingerprint(self):
        return tuple(sorted(self.runtime.items()))

    def configure(self, values):
        updated = _runtime(values)
        with self._lock:
            if self._closed:
                raise RVCCancelled("变声服务已关闭。")
            if updated == self._runtime:
                return
            self._runtime = updated
            backend, self._clip_backend = self._clip_backend, None
        if backend is not None:
            backend.close()

    def render(self, audio, rate, rvc, effects, cancel=None, *, runtime_fingerprint=None):
        with self._lock:
            if self._closed:
                raise RVCCancelled("变声服务已关闭。")
            if runtime_fingerprint is not None and runtime_fingerprint != tuple(sorted(self._runtime.items())):
                raise RVCCancelled("RVC 运行环境已改变，请重新处理选段。")
        if rvc.enabled:
            with self._lock:
                if self._closed:
                    raise RVCCancelled("变声服务已关闭。")
                if runtime_fingerprint is not None and runtime_fingerprint != tuple(sorted(self._runtime.items())):
                    raise RVCCancelled("RVC 运行环境已改变，请重新处理选段。")
                if self._clip_backend is None:
                    self._clip_backend = self._factory(RVCConfig(**self._runtime))
                backend = self._clip_backend
                cancel = cancel or threading.Event()
                self._render_cancels.append(cancel)
            try:
                audio, rate = backend.convert(audio, rate, rvc, cancel)
            finally:
                with self._lock:
                    self._render_cancels.remove(cancel)
        return process_audio(audio, rate, effects), rate

    def cancel_render(self):
        # An idle loaded worker remains reusable; only active jobs are cancelled.
        with self._lock:
            events = list(self._render_cancels)
        for event in events:
            event.set()

    def prepare_live(self, mode, rvc, effects, cancel=None):
        if mode not in {"effects", "rvc", "both"}:
            raise ValueError("请选择音效变声、RVC 或叠加变声。")
        if not isinstance(rvc, RvcSettings) or not isinstance(effects, EffectSettings):
            raise ValueError("实时变声参数无效。")
        with self._lock:
            if self._closed:
                raise RVCCancelled("变声服务已关闭。")
            backend = self._factory(RVCConfig(**self._runtime)) if mode != "effects" else None
            processor = LiveProcessor(mode, replace(rvc, enabled=True), effects, backend)
            hop = self.live_hop_seconds
            if isinstance(hop, (int, float)) and not isinstance(hop, bool) and 0.08 <= hop <= 0.48:
                processor.stream_hop_seconds = round(hop * 100) / 100
            self._live = [item for item in self._live if not item._closed.is_set()]
            self._live.append(processor)
        try:
            if cancel is not None and cancel.is_set():
                raise RVCCancelled("实时变声加载已取消。")
            if backend is not None:
                backend.load_model(processor.settings, cancel)
                # Warm the exact live window shape before opening capture.
                # This synthesized tone is discarded and never sent to a device.
                rate = 48000
                if processor.streaming:
                    frames = round(processor.stream_hop_seconds * rate)
                    tone = (0.003 * np.sin(2 * np.pi * 220 * np.arange(frames) / rate)).astype(np.float32)
                    for _ in range(3):
                        backend.stream(tone, rate, processor.settings, cancel, reset=True)
                else:
                    frames = round((processor.history_seconds + 0.24) * rate)
                    tone = (0.003 * np.sin(2 * np.pi * 220 * np.arange(frames) / rate)).astype(np.float32)[:, None]
                    backend.convert(tone, rate, processor.settings, cancel)
                processor.info = dict(backend.info)
            if cancel is not None and cancel.is_set():
                raise RVCCancelled("实时变声加载已取消。")
            return processor
        except BaseException:
            processor.close()
            raise

    def close(self):
        with self._lock:
            self._closed = True
            for cancel in self._render_cancels:
                cancel.set()
            backends = [self._clip_backend] if self._clip_backend is not None else []
            processors, self._live = self._live, []
            self._clip_backend = None
        for processor in processors:
            processor.close()
        for backend in backends:
            backend.close()
