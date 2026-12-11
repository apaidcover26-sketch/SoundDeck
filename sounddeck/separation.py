"""Offline UVR vocal separation through the independent local Torch runtime.

The desktop process never imports Torch. A bounded, persistent subprocess uses
the installed HP2/HP5 checkpoint and checksum-verified UVR inference source.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import queue
import sys
import time

import numpy as np

from .rvc_backend import RVCBackend, RVCConfig, RVCError, RVCCancelled, MAX_PCM_BYTES, _audio_input


class SeparationError(RVCError):
    pass


class SeparationCancelled(SeparationError, RVCCancelled):
    pass


def bundled_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    root = Path(__file__).resolve().parents[1]
    return root.parent if root.name == "source" else root


def find_model(config: RVCConfig, *, bundle_root: Path | None = None) -> Path:
    """Find existing local weights; no model or package is downloaded."""
    vendor = Path(config.rvc_root).resolve()
    directories = [(bundle_root or bundled_root()) / "models/rvc/assets/uvr5_weights",
                   vendor.parent.parent / "models/rvc/assets/uvr5_weights",
                   Path(config.rmvpe_path).resolve().parent / "uvr5_weights"]
    for directory in directories:
        for name in ("HP2_all_vocals.pth", "HP5_only_main_vocal.pth"):
            candidate = directory / name
            if candidate.is_file():
                return candidate
    raise SeparationError("找不到本地人声分离模型 HP2_all_vocals.pth。请检查 models/rvc/assets/uvr5_weights。")


class SeparationService(RVCBackend):
    """Call separate() off the UI thread; progress receives (fraction, message).

    Both returned stems have the input sample rate and exact frame count. Mono
    is duplicated for the stereo network and returned as one channel. Cancelling
    terminates the worker immediately, including during model loading/inference.
    No temporary audio files are created and the caller's source is untouched.
    """
    def __init__(self, runtime_config: RVCConfig | dict, model_path: str | Path = "", *,
                 chunk_seconds: float = 20.0, context_seconds: float = 2.0,
                 worker_script: str | Path = ""):
        config = RVCConfig(**runtime_config) if isinstance(runtime_config, dict) else runtime_config
        if not isinstance(config, RVCConfig):
            raise ValueError("人声分离运行环境格式无效。")
        for value, low, high, label in ((chunk_seconds, 1, 60, "分段时长"),
                                       (context_seconds, 0, 5, "上下文时长")):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"人声分离{label}无效。")
        super().__init__(config)
        self.model_path = Path(model_path).resolve() if model_path else None
        self.chunk_seconds = float(chunk_seconds)
        self.context_seconds = float(context_seconds)
        self.worker_script = worker_script
        # A saved RVC configuration may point at an older installation without
        # UVR source. Inference code must come from this application bundle.
        # Explicit test workers can retain their temporary vendor fixture.
        self.vendor_root = Path(config.rvc_root).resolve() if worker_script else bundled_root() / "vendor/rvc"

    def _worker_path(self) -> Path:
        if self.worker_script:
            return Path(self.worker_script).resolve()
        if getattr(sys, "frozen", False):
            return Path(sys.executable).parent / "source/sounddeck/separation_worker.py"
        return Path(__file__).with_name("separation_worker.py")

    def _check_config(self):
        self.model_path = self.model_path or find_model(self.config)
        for label, filename in (("分离运行时", self.config.python_executable),
                                ("分离处理脚本", self._worker_path()),
                                ("人声分离模型", self.model_path),
                                ("官方源码清单", self.vendor_root / "SOURCE.json"),
                                ("UVR 源码清单", self.vendor_root / "SOURCE_UVR.json")):
            if not Path(filename).is_file():
                raise SeparationError(f"找不到{label}：{filename}")

    def _check_cancel(self, cancel, *, terminate=False):
        if self._closed or (cancel is not None and cancel.is_set()):
            if terminate:
                self.request_cancel()
            raise SeparationCancelled("人声分离已取消。")

    def _start_locked(self, cancel):
        self._check_cancel(cancel)
        if self._process is not None and self._process.poll() is None:
            return self.info
        self._check_config()
        options = self.config.to_dict()
        options["rvc_root"] = str(self.vendor_root)
        options["model_path"] = str(self.model_path)
        command = [str(self.config.python_executable), "-I", str(self._worker_path()),
                   "--config", json.dumps(options, ensure_ascii=False)]
        process, responses = self._spawn(command)
        with self._lock:
            if self._closed:
                self._terminate([process])
                raise SeparationCancelled("人声分离已关闭。")
            self._process, self._responses = process, responses
        try:
            header, _ = self._wait(process, responses, 0, cancel)
            self.info = dict(header.get("info", {}))
            return self.info
        except BaseException:
            self.request_cancel()
            raise

    def _wait(self, process, responses, identifier, cancel, progress=None):
        deadline = time.monotonic() + self.config.request_timeout
        while True:
            self._check_cancel(cancel, terminate=True)
            if time.monotonic() >= deadline:
                self.request_cancel()
                raise SeparationError("人声分离处理超时，请缩短选段或检查运行环境。")
            try:
                result = responses.get(timeout=0.05)
            except queue.Empty:
                continue
            if isinstance(result, BaseException):
                detail = " ".join(list(self._stderr)[-3:])[-1200:]
                raise SeparationError(f"人声分离进程意外结束。{detail}") from result
            header, pcm = result
            if header.get("id") != identifier:
                raise SeparationError("人声分离消息顺序不正确。")
            if not header.get("ok", False):
                raise SeparationError(str(header.get("error", "人声分离失败。")))
            if header.get("type") == "progress":
                value = header.get("progress")
                if pcm or isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                    raise SeparationError("人声分离进度格式无效。")
                if progress:
                    progress(float(value))
                continue
            return header, pcm

    def separate(self, audio, sample_rate: int, *, cancel=None, progress=None):
        data = _audio_input(audio, sample_rate)
        if data.ndim == 1:
            data = data[:, None]
        data = np.ascontiguousarray(np.clip(data, -1, 1), dtype="<f4")
        self._acquire(cancel)
        try:
            self._check_cancel(cancel)
            if progress:
                progress(0.0, "载入本地人声分离模型…")
            self._start_locked(cancel)
            context = round(int(sample_rate) * self.context_seconds)
            chunk = min(round(int(sample_rate) * self.chunk_seconds), MAX_PCM_BYTES // 16 - 2 * context)
            if chunk < 1:
                raise SeparationError("人声分离分段大小无效。")
            vocals = np.empty_like(data)
            accompaniment = np.empty_like(data)
            total = len(data)
            for start in range(0, total, chunk):
                self._check_cancel(cancel, terminate=True)
                end = min(total, start + chunk)
                begin, finish = max(0, start - context), min(total, end + context)
                part = np.ascontiguousarray(data[begin:finish])
                self._request_id += 1
                identifier = self._request_id
                process, responses = self._process, self._responses
                if process is None or responses is None:
                    raise SeparationCancelled("人声分离已取消。")
                self._send(process, {"id": identifier, "op": "separate", "rate": int(sample_rate),
                                    "frames": len(part), "channels": part.shape[1]}, part.tobytes(), cancel)
                def update(value):
                    if progress:
                        progress((start + (end - start) * value) / total, "分离人声与背景音")
                header, payload = self._wait(process, responses, identifier, cancel, update)
                if (any(isinstance(header.get(name), bool) or not isinstance(header.get(name), int)
                        for name in ("rate", "frames", "channels"))
                        or header.get("rate") != int(sample_rate) or header.get("frames") != len(part)
                        or header.get("channels") != part.shape[1]
                        or len(payload) != len(part) * part.shape[1] * 8):
                    raise SeparationError("人声分离返回的音频时长或格式无效。")
                result = np.frombuffer(payload, dtype="<f4").reshape(len(part), part.shape[1] * 2)
                if not np.isfinite(result).all():
                    raise SeparationError("人声分离返回了无效音频采样。")
                offset = start - begin
                selected = result[offset:offset + end - start]
                vocals[start:end] = selected[:, :part.shape[1]]
                accompaniment[start:end] = selected[:, part.shape[1]:]
                self.info.update(header.get("info", {}))
            self._check_cancel(cancel, terminate=True)
            # One shared gain preserves the relative stem levels and prevents
            # either reconstructed stem from clipping during playback/export.
            peak = max(float(np.max(np.abs(vocals))), float(np.max(np.abs(accompaniment))))
            if peak > 1:
                vocals /= peak
                accompaniment /= peak
            if progress:
                progress(1.0, "人声与背景音分离完成。")
            return vocals, accompaniment, int(sample_rate)
        except BaseException as error:
            self.request_cancel()
            if isinstance(error, RVCError) and not isinstance(error, SeparationError):
                raise SeparationError(str(error)) from error
            raise
        finally:
            self._request_lock.release()
