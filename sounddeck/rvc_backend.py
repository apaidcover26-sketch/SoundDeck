"""Persistent RVC subprocesses, isolated from the Qt/audio dependency runtime.

The worker uses modern Torch's weights-only loader for every checkpoint.
Call conversion on a worker thread; use a separate instance for live voice.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import queue
import struct
import subprocess
import sys
import threading
import time

import numpy as np

from .rvc_models import RvcSettings


MAX_PCM_BYTES = 64 * 1024 * 1024
MAX_HEADER_BYTES = 1024 * 1024


class RVCError(RuntimeError):
    pass


class RVCCancelled(RVCError):
    pass


@dataclass(frozen=True)
class RVCConfig:
    python_executable: str | Path
    rvc_root: str | Path
    hubert_dir: str | Path
    rmvpe_path: str | Path
    device: str = "auto"
    threads: int = 4
    request_timeout: float = 180.0
    worker_script: str | Path = ""
    # Let the live worker ask Windows for first call on the GPU scheduler.
    live_gpu_priority: bool = True

    def __post_init__(self):
        if not isinstance(self.live_gpu_priority, bool):
            raise ValueError("显卡优先级开关必须是布尔值。")
        if self.device not in {"auto", "cpu", "cuda", "cuda:0"}:
            raise ValueError("RVC 设备请选择自动、CPU 或 CUDA。")
        if isinstance(self.threads, bool) or not isinstance(self.threads, int) or not 1 <= self.threads <= 16:
            raise ValueError("RVC 线程数必须为 1 到 16。")
        if isinstance(self.request_timeout, bool) or not isinstance(self.request_timeout, (int, float)) or not np.isfinite(self.request_timeout) or not 1 <= self.request_timeout <= 1800:
            raise ValueError("RVC 等待时间必须为 1 到 1800 秒。")

    def to_dict(self) -> dict:
        return {name: str(value) if isinstance(value, Path) else value
                for name, value in asdict(self).items()}


def _read_exact(stream, count: int) -> bytes:
    parts = bytearray()
    while len(parts) < count:
        piece = stream.read(count - len(parts))
        if not piece:
            raise EOFError("RVC 运行进程已结束。")
        parts.extend(piece)
    return bytes(parts)


def _read_frame(stream) -> tuple[dict, bytes]:
    length = struct.unpack("<I", _read_exact(stream, 4))[0]
    if not 1 <= length <= MAX_HEADER_BYTES:
        raise RVCError("RVC 返回了无效消息。")
    header = json.loads(_read_exact(stream, length).decode("utf-8"))
    if not isinstance(header, dict):
        raise RVCError("RVC 返回了无效消息。")
    count = header.get("pcm_bytes", 0)
    if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= MAX_PCM_BYTES:
        raise RVCError("RVC 返回的音频过大或格式无效。")
    return header, _read_exact(stream, count) if count else b""


def _write_frame(stream, header: dict, payload: bytes = b"") -> None:
    metadata = dict(header, pcm_bytes=len(payload))
    encoded = json.dumps(metadata, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if not 1 <= len(encoded) <= MAX_HEADER_BYTES or len(payload) > MAX_PCM_BYTES:
        raise RVCError("RVC 音频或消息过大，请先缩短选段。")
    for piece in (struct.pack("<I", len(encoded)), encoded, payload):
        view = memoryview(piece)
        while view:
            count = stream.write(view)
            if not count:
                raise BrokenPipeError("RVC 输入管道已结束。")
            view = view[count:]
    stream.flush()


def _audio_input(audio, sample_rate: int) -> np.ndarray:
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, np.integer)) or not 8000 <= sample_rate <= 192000:
        raise ValueError("RVC 采样率必须为 8000 到 192000 Hz。")
    source = np.asarray(audio)
    if source.dtype.kind not in "fi" or source.ndim not in (1, 2):
        raise ValueError("RVC 输入必须是数字音频采样。")
    if source.ndim == 2 and source.shape[1] not in (1, 2):
        raise ValueError("RVC 支持单声道或双声道输入。")
    if not len(source) or len(source) / int(sample_rate) > 1800:
        raise ValueError("RVC 选段必须非空且不超过 30 分钟。")
    if not np.isfinite(source).all():
        raise ValueError("RVC 输入包含无效音频采样。")
    return np.ascontiguousarray(source, dtype=np.float32)


class RVCBackend:
    def __init__(self, config: RVCConfig):
        self.config = config
        self._lock = threading.Lock()
        self._request_lock = threading.Lock()
        self._process = None
        self._responses = None
        self._closed = False
        self._request_id = 0
        self.info: dict = {}
        self._stderr = deque(maxlen=32)

    def _worker_path(self) -> Path:
        if self.config.worker_script:
            return Path(self.config.worker_script).resolve()
        if getattr(sys, "frozen", False):
            return Path(sys.executable).parent / "source" / "sounddeck" / "rvc_worker.py"
        return Path(__file__).with_name("rvc_worker.py")

    def _check_config(self):
        for label, filename in (("变声运行时", self.config.python_executable),
                                ("变声处理脚本", self._worker_path()),
                                ("HuBERT 模型", Path(self.config.hubert_dir) / "pytorch_model.bin"),
                                ("HuBERT 配置", Path(self.config.hubert_dir) / "config.json"),
                                ("HuBERT 预处理配置", Path(self.config.hubert_dir) / "preprocessor_config.json"),
                                ("RMVPE 模型", self.config.rmvpe_path),
                                ("官方推理源码清单", Path(self.config.rvc_root) / "SOURCE.json")):
            if not Path(filename).is_file():
                raise RVCError(f"找不到{label}：{filename}")

    def _check_cancel(self, cancel, *, terminate=False):
        if self._closed:
            raise RVCCancelled("RVC 处理已关闭。")
        if cancel is not None and cancel.is_set():
            if terminate:
                self.request_cancel()
            raise RVCCancelled("RVC 处理已取消。")

    def _acquire(self, cancel):
        while not self._request_lock.acquire(timeout=0.05):
            self._check_cancel(cancel)
        try:
            self._check_cancel(cancel)
        except BaseException:
            self._request_lock.release()
            raise

    def _spawn(self, command):
        environment = os.environ.copy()
        for name in ("PYTHONPATH", "PYTHONHOME"):
            environment.pop(name, None)
        environment.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                            "OMP_NUM_THREADS": str(self.config.threads), "MKL_NUM_THREADS": str(self.config.threads),
                            "RVC_CUDA_GRAPH": "0", "PYTHONUTF8": "1"})
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, env=environment, bufsize=0,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        responses = queue.Queue(maxsize=4)
        def receive():
            try:
                while True:
                    responses.put(_read_frame(process.stdout), timeout=2)
            except BaseException as error:
                try:
                    responses.put(error, timeout=2)
                except queue.Full:
                    pass
        def drain_errors():
            try:
                for line in iter(process.stderr.readline, b""):
                    self._stderr.append(line.decode("utf-8", errors="replace").strip()[-1000:])
            except (OSError, ValueError):
                pass
        threading.Thread(target=receive, daemon=True).start()
        threading.Thread(target=drain_errors, daemon=True).start()
        return process, responses

    def _wait(self, process, responses, identifier, cancel):
        deadline = time.monotonic() + self.config.request_timeout
        while True:
            self._check_cancel(cancel, terminate=True)
            if time.monotonic() >= deadline:
                self.request_cancel()
                raise RVCError("RVC 处理超时，请缩短选段或检查运行环境。")
            try:
                result = responses.get(timeout=0.05)
            except queue.Empty:
                continue
            if isinstance(result, BaseException):
                detail = " ".join(list(self._stderr)[-3:])[-1200:]
                raise RVCError(f"RVC 运行进程意外结束。{detail}") from result
            header, pcm = result
            if header.get("id") != identifier:
                self.request_cancel()
                raise RVCError("RVC 消息顺序不正确。")
            if not header.get("ok", False):
                raise RVCError(str(header.get("error", "RVC 处理失败。")))
            return header, pcm

    def _send(self, process, header, payload, cancel):
        # A full OS pipe can block write(). Keep cancellation on the caller
        # thread so terminating the worker also unblocks the writer.
        finished = threading.Event()
        errors = []
        def write():
            try:
                _write_frame(process.stdin, header, payload)
            except BaseException as error:
                errors.append(error)
            finally:
                finished.set()
        threading.Thread(target=write, daemon=True).start()
        deadline = time.monotonic() + self.config.request_timeout
        while not finished.wait(0.05):
            self._check_cancel(cancel, terminate=True)
            if time.monotonic() >= deadline:
                self.request_cancel()
                raise RVCError("RVC 输入传输超时。")
        self._check_cancel(cancel, terminate=True)
        if errors:
            raise errors[0]

    def _start_locked(self, cancel):
        self._check_cancel(cancel)
        if self._process is not None and self._process.poll() is None:
            return self.info
        self._check_config()
        options = self.config.to_dict()
        command = [str(self.config.python_executable), "-I", str(self._worker_path()),
                   "--config", json.dumps(options, ensure_ascii=False)]
        process, responses = self._spawn(command)
        with self._lock:
            if self._closed:
                process.terminate()
                raise RVCCancelled("RVC 处理已关闭。")
            self._process, self._responses = process, responses
        try:
            header, _ = self._wait(process, responses, 0, cancel)
            self.info = dict(header.get("info", {}))
            return self.info
        except BaseException:
            self.request_cancel()
            raise

    def start(self, cancel=None) -> dict:
        self._acquire(cancel)
        try:
            return self._start_locked(cancel)
        finally:
            self._request_lock.release()

    def _request(self, op, settings: RvcSettings, payload=b"", sample_rate=0, frames=0, cancel=None, **extra):
        self._acquire(cancel)
        try:
            self._start_locked(cancel)
            model, _ = settings.validate_files()
            if model is None:
                raise RVCError("请先启用 RVC 并选择模型。")
            self._request_id += 1
            identifier = self._request_id
            process, responses = self._process, self._responses
            self._check_cancel(cancel)
            if process is None or responses is None:
                raise RVCCancelled("RVC 处理已取消。")
            try:
                self._send(process, {"id": identifier, "op": op, "settings": settings.to_dict(),
                           "rate": int(sample_rate), "frames": int(frames), **extra}, payload, cancel)
                return self._wait(process, responses, identifier, cancel)
            except (BrokenPipeError, OSError) as error:
                self.request_cancel()
                raise RVCError("RVC 运行进程已结束，请重新加载模型。") from error
        finally:
            self._request_lock.release()

    def load_model(self, settings: RvcSettings, cancel=None) -> dict:
        header, _ = self._request("load", settings, cancel=cancel)
        self.info.update(header.get("info", {}))
        return self.info

    def convert(self, audio, sample_rate: int, settings: RvcSettings | None = None, cancel=None):
        data = _audio_input(audio, sample_rate)
        self._check_cancel(cancel)
        settings = settings or RvcSettings()
        if not isinstance(settings, RvcSettings):
            raise ValueError("RVC 参数格式无效。")
        if not settings.enabled:
            return data.copy(), int(sample_rate)
        settings.validate_files()
        mono = data if data.ndim == 1 else data.mean(axis=1, dtype=np.float32)
        mono = np.ascontiguousarray(np.clip(mono, -1, 1), dtype="<f4")
        context = round(sample_rate * 0.2)
        chunk = min(int(sample_rate) * 120, MAX_PCM_BYTES // 4 - 2 * context)
        if len(mono) > chunk:
            output = None
            for start in range(0, len(mono), chunk):
                self._check_cancel(cancel)
                end = min(len(mono), start + chunk)
                begin, finish = max(0, start - context), min(len(mono), end + context)
                part, rate = self._convert_chunk(mono[begin:finish], int(sample_rate), settings, cancel)
                if output is None:
                    output = np.zeros((round(len(mono) * rate / sample_rate), 1), dtype=np.float32)
                    output_rate = rate
                if rate != output_rate:
                    self.request_cancel()
                    raise RVCError("RVC 分段采样率发生变化。")
                first, last = round(start * rate / sample_rate), round(end * rate / sample_rate)
                offset = round((start - begin) * rate / sample_rate)
                selected = part[offset:offset + last - first]
                if len(selected) != last - first:
                    raise RVCError("RVC 分段音频时长无效。")
                output[first:last] = selected
            return output, output_rate
        return self._convert_chunk(mono, int(sample_rate), settings, cancel)

    def stream(self, block, sample_rate: int, settings: RvcSettings, cancel=None, *, reset: bool = False):
        """Convert the next live block with rolling worker-side state.

        ``block`` is mono at the device rate and its length must stay constant
        between calls. The result has the same length and rate. Pass ``reset``
        after a gap on the capture timeline. Returns ``(audio, details)``.
        """
        mono = np.asarray(block, dtype=np.float32).reshape(-1)
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, np.integer)) or sample_rate % 100:
            raise ValueError("实时 RVC 采样率必须是 100 的整数倍。")
        if not len(mono) or not np.isfinite(mono).all():
            raise ValueError("实时 RVC 输入必须是有效的非空音频。")
        if not isinstance(settings, RvcSettings) or not settings.enabled:
            raise ValueError("实时 RVC 参数格式无效。")
        mono = np.ascontiguousarray(np.clip(mono, -1, 1), dtype="<f4")
        header, payload = self._request("stream", settings, mono.tobytes(), int(sample_rate), len(mono),
                                        cancel, reset=bool(reset))
        if header.get("rate") != int(sample_rate) or header.get("frames") != len(mono) or len(payload) != len(mono) * 4:
            self.request_cancel()
            raise RVCError("RVC 返回的实时音频格式无效。")
        result = np.frombuffer(payload, dtype="<f4").astype(np.float32, copy=True).reshape(-1, 1)
        if not np.isfinite(result).all():
            self.request_cancel()
            raise RVCError("RVC 返回了无效音频采样。")
        np.clip(result, -1, 1, out=result)
        self.info.update(header.get("info", {}))
        seconds = header.get("seconds", 0.0)
        return result, {"silent": header.get("silent") is True,
                        "seconds": float(seconds) if isinstance(seconds, (int, float)) and not isinstance(seconds, bool) else 0.0}

    def _convert_chunk(self, mono, sample_rate, settings, cancel):
        header, payload = self._request("convert", settings, mono.tobytes(), int(sample_rate), len(mono), cancel)
        rate, frames = header.get("rate"), header.get("frames")
        if isinstance(rate, bool) or not isinstance(rate, int) or rate not in (32000, 40000, 48000) or isinstance(frames, bool) or not isinstance(frames, int) or frames < 0 or len(payload) != frames * 4:
            self.request_cancel()
            raise RVCError("RVC 返回的音频格式无效。")
        result = np.frombuffer(payload, dtype="<f4").astype(np.float32, copy=True).reshape(-1, 1)
        expected = round(len(mono) * rate / sample_rate)
        if len(result) != expected:
            self.request_cancel()
            raise RVCError("RVC 返回的音频时长与源片段不匹配。")
        if not np.isfinite(result).all():
            self.request_cancel()
            raise RVCError("RVC 返回了无效音频采样。")
        np.clip(result, -1, 1, out=result)
        self.info.update(header.get("info", {}))
        return result, rate

    @staticmethod
    def _terminate(processes):
        processes = [process for process in processes if process is not None]
        deadline = time.monotonic() + 1.5
        for process in processes:
            if process.poll() is None:
                try:
                    process.terminate()
                except OSError:
                    pass
        for process in processes:
            try:
                process.wait(timeout=max(0.01, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    process.kill()
                except OSError:
                    pass
            for stream in (process.stdin, process.stdout, process.stderr):
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass

    def request_cancel(self):
        with self._lock:
            processes = [self._process]
            self._process = self._responses = None
        self._terminate(processes)

    def close(self):
        with self._lock:
            self._closed = True
        self.request_cancel()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
