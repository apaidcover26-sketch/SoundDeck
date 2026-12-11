"""Controlled, isolated RVC inference process; stdout is a framed PCM protocol.

No user installation code is imported. Checkpoints are loaded only by Torch's
restricted weights-only unpickler, then validated before network allocation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
from pathlib import Path
import struct
import sys
import time

MAX_PCM_BYTES = 64 * 1024 * 1024
MAX_HEADER_BYTES = 1024 * 1024


def read_exact(stream, count):
    data = bytearray()
    while len(data) < count:
        piece = stream.read(count - len(data))
        if not piece:
            raise EOFError()
        data.extend(piece)
    return bytes(data)


def read_frame(stream):
    count = struct.unpack("<I", read_exact(stream, 4))[0]
    if not 1 <= count <= MAX_HEADER_BYTES:
        raise ValueError("RVC 请求消息无效。")
    header = json.loads(read_exact(stream, count).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("RVC 请求格式无效。")
    size = header.get("pcm_bytes", 0)
    if isinstance(size, bool) or not isinstance(size, int) or not 0 <= size <= MAX_PCM_BYTES:
        raise ValueError("RVC 请求音频过大。")
    return header, read_exact(stream, size) if size else b""


def write_frame(stream, header, pcm=b""):
    encoded = json.dumps(dict(header, pcm_bytes=len(pcm)), ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(encoded) > MAX_HEADER_BYTES or len(pcm) > MAX_PCM_BYTES:
        raise ValueError("RVC 响应过大。")
    for piece in (struct.pack("<I", len(encoded)), encoded, pcm):
        view = memoryview(piece)
        while view:
            count = stream.write(view)
            if not count:
                raise BrokenPipeError()
            view = view[count:]
    stream.flush()


def verify_vendor(root):
    root = Path(root).resolve()
    manifest = json.loads((root / "SOURCE.json").read_text(encoding="utf-8"))
    if manifest.get("revision") != "81eed5e8f68b6bed1789f682fe78cdd324495afc":
        raise ValueError("RVC 官方源码版本不匹配。")
    files = manifest.get("files", {})
    required = {"infer/hubert.py", "infer/rmvpe.py", "tools/cuda_graph.py", "infer/module/models.py",
                "infer/module/attentions.py", "infer/module/commons.py", "infer/module/modules.py", "infer/module/transforms.py"}
    if not required.issubset(files):
        raise ValueError("RVC 官方源码清单不完整。")
    for filename, entry in files.items():
        path = (root / filename).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("RVC 官方源码路径无效。")
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry.get("sha256"):
            raise ValueError(f"RVC 官方源码校验失败：{filename}")
    return root


def raise_gpu_priority():
    """Give this live-voice process first call on the GPU scheduler.

    Windows shares the GPU between processes by scheduling priority class. A
    game rendering uncapped frames at the default class left a live block
    waiting 222 ms on average (361 ms worst) for 160 ms of speech on an
    RTX 3060 laptop; at the real-time class the same block took 25 ms. The
    work is a short burst per block, so the game gives up little time. Only
    the live worker asks for this; clip conversion keeps the default class.
    """
    if sys.platform != "win32":
        return "default"
    try:
        import ctypes
        gdi32 = ctypes.WinDLL("gdi32")
        function = gdi32.D3DKMTSetProcessSchedulingPriorityClass
        function.argtypes, function.restype = [ctypes.c_void_p, ctypes.c_int], ctypes.c_long
        process = ctypes.WinDLL("kernel32").GetCurrentProcess
        process.restype = ctypes.c_void_p
        for level, name in ((5, "realtime"), (4, "high")):
            if function(process(), level) == 0:
                return name
    except Exception:
        pass
    return "default"


def bounded_int(value, low, high, label):
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"RVC {label}无效。")
    return value


def validate_config(values):
    if not isinstance(values, (list, tuple)) or len(values) != 18:
        raise ValueError("RVC 模型 config 必须包含 18 项。")
    config = list(values)
    bounds = {0: (16, 2049), 1: (1, 1024), 2: (32, 256), 3: (32, 256), 4: (32, 1024),
              5: (1, 8), 6: (1, 12), 7: (1, 9), 13: (32, 512), 15: (1, 256), 16: (32, 256)}
    for position, (low, high) in bounds.items():
        bounded_int(config[position], low, high, f"config[{position}]")
    if config[2] % 2 or config[3] % config[5]:
        raise ValueError("RVC 网络通道配置不兼容。")
    if isinstance(config[8], bool) or not isinstance(config[8], (int, float)) or not math.isfinite(config[8]) or not 0 <= config[8] <= 0.5:
        raise ValueError("RVC dropout 无效。")
    if config[9] not in ("1", "2"):
        raise ValueError("RVC 残差网络版本无效。")
    for position in (10, 12, 14):
        if not isinstance(config[position], (list, tuple)) or not 1 <= len(config[position]) <= 5:
            raise ValueError("RVC 卷积配置无效。")
        for value in config[position]:
            bounded_int(value, 1, 32, "卷积参数")
        config[position] = list(config[position])
    dilation = config[11]
    if not isinstance(dilation, (list, tuple)) or len(dilation) != len(config[10]):
        raise ValueError("RVC 残差卷积配置无效。")
    for values in dilation:
        if not isinstance(values, (list, tuple)) or not 1 <= len(values) <= 3:
            raise ValueError("RVC 残差扩张配置无效。")
        for value in values:
            bounded_int(value, 1, 16, "扩张参数")
    config[11] = [list(values) for values in dilation]
    if len(config[12]) != len(config[14]):
        raise ValueError("RVC 上采样配置不匹配。")
    if config[13] % (2 ** len(config[12])):
        raise ValueError("RVC 上采样通道配置不匹配。")
    if any(kernel < rate or (kernel - rate) % 2 for rate, kernel in zip(config[12], config[14])):
        raise ValueError("RVC 上采样卷积无法保持帧时长。")
    rate = config[-1]
    if isinstance(rate, str):
        rate = {"32k": 32000, "40k": 40000, "48k": 48000}.get(rate, 0)
    bounded_int(rate, 32000, 48000, "模型采样率")
    if rate not in (32000, 40000, 48000) or math.prod(config[12]) != rate // 100:
        raise ValueError("RVC 模型采样率与上采样配置不匹配。")
    config[-1] = rate
    return config


def safe_load(path, torch, *, max_bytes=512 * 1024 * 1024):
    path = Path(path).resolve()
    if not path.is_file() or not 0 < path.stat().st_size <= max_bytes:
        raise ValueError("RVC 权重文件不存在或超出大小限制。")
    # Never retry with weights_only=False or allowlist user-defined classes.
    try:
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as error:
        raise ValueError("模型无法作为纯权重安全载入。请使用标准 RVC 导出的推理 .pth，训练检查点或包含自定义 Python 对象的文件不受支持。") from error


def validate_state(state, torch, *, max_elements=160_000_000, inference_batch_counters=False):
    if not isinstance(state, dict) or not 1 <= len(state) <= 3000:
        raise ValueError("RVC 权重必须是非空 tensor 字典。")
    elements = 0
    for key, value in state.items():
        if not isinstance(key, str) or not key or len(key) > 512 or not torch.is_tensor(value):
            raise ValueError("RVC 权重含有非 tensor 内容。")
        if value.layout != torch.strided or value.is_quantized or value.ndim > 5:
            raise ValueError("RVC 权重 tensor 格式无效。")
        # The distributed half-precision RMVPE checkpoint stores training-only
        # BatchNorm counts as fp16, where large counts overflow to infinity.
        # eval() never uses them. Normalize only this exact scalar buffer;
        # network weights and running statistics retain strict finite checks.
        if inference_batch_counters and key.endswith(".num_batches_tracked") and value.ndim == 0:
            value = state[key] = torch.zeros((), dtype=torch.int64)
        elements += value.numel()
        if elements > max_elements or value.numel() > 50_000_000:
            raise ValueError("RVC 权重网络过大。")
        if value.dtype not in (torch.float16, torch.float32, torch.float64, torch.bfloat16, torch.int64, torch.int32):
            raise ValueError("RVC 权重 tensor 类型无效。")
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError("RVC 权重包含无效数值。")
    return state


def validate_checkpoint(checkpoint, torch):
    if not isinstance(checkpoint, dict) or "config" not in checkpoint or "weight" not in checkpoint:
        raise ValueError("文件不是导出的 RVC 声音模型。")
    # Validate the entire checkpoint before choosing speaker zero. An unused
    # row must not bypass tensor size, dtype or finite-value checks.
    state = validate_state(checkpoint["weight"], torch)
    version, f0 = checkpoint.get("version", "v1"), checkpoint.get("f0", 1)
    if version not in ("v1", "v2") or isinstance(f0, bool) or not isinstance(f0, int) or f0 not in (0, 1):
        raise ValueError("RVC 模型版本或音高模式无效。")
    embedding, phone = state.get("emb_g.weight"), state.get("enc_p.emb_phone.weight")
    if embedding is None or embedding.ndim != 2 or embedding.shape[0] < 1:
        raise ValueError("RVC 说话人权重与配置不匹配。")
    raw_config = checkpoint["config"]
    if not isinstance(raw_config, (list, tuple)) or len(raw_config) != 18:
        raise ValueError("RVC 模型 config 必须包含 18 项。")
    raw_config = list(raw_config)
    # SoundDeck's existing RVC protocol always chooses speaker zero. Keep its
    # exact trained vector and avoid allocating unused multi-speaker rows.
    raw_config[-3] = 1
    config = validate_config(raw_config)
    if embedding.shape[1] != config[16]:
        raise ValueError("RVC 说话人通道与配置不匹配。")
    if phone is None or tuple(phone.shape) != (config[3], 256 if version == "v1" else 768):
        raise ValueError("RVC 特征权重与模型版本不匹配。")
    clean = {key: value for key, value in state.items() if not key.startswith("enc_q.")}
    clean["emb_g.weight"] = embedding[:1].clone()
    return config, clean, version, f0


class Runtime:
    def __init__(self, options):
        vendor = verify_vendor(options["rvc_root"])
        sys.path.insert(0, str(vendor))
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        import numpy as np
        import torch
        from scipy import signal
        from sounddeck.rvc_models import RvcSettings
        from transformers import HubertConfig
        from infer.hubert import HubertModelWithFinalProj, extract_hubert_features
        from infer.rmvpe import RMVPE

        if tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2]) < (2, 6):
            raise ValueError("RVC 需要 Torch 2.6 或更新版本，请使用新的独立运行时。")
        self.np, self.torch, self.signal, self.Settings = np, torch, signal, RvcSettings
        self.extract_features = extract_hubert_features
        threads = bounded_int(options.get("threads", 4), 1, 16, "线程数")
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        device = options.get("device", "auto")
        if device not in ("auto", "cpu", "cuda", "cuda:0"):
            raise ValueError("RVC 推理设备无效。")
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("CUDA 不可用，请检查显卡运行时或改用 CPU。")
        self.device = torch.device(device)
        self.half = self.device.type == "cuda"
        self.dtype = torch.float16 if self.half else torch.float32
        # cuDNN autotuning re-benchmarks every new clip length and briefly
        # reserves about 2 GB of VRAM; measured speed is the same without it.
        torch.backends.cudnn.benchmark = False
        hubert_dir = Path(options["hubert_dir"]).resolve()
        configuration = json.loads((hubert_dir / "config.json").read_text(encoding="utf-8"))
        if (configuration.get("hidden_size"), configuration.get("num_hidden_layers"),
            configuration.get("num_attention_heads"), configuration.get("classifier_proj_size")) != (768, 12, 12, 256):
            raise ValueError("请选择官方 HuBERT base 的纯权重模型。")
        if (configuration.get("intermediate_size", 3072) != 3072 or configuration.get("conv_dim") != [512] * 7
            or configuration.get("conv_kernel") != [10, 3, 3, 3, 3, 2, 2]
            or configuration.get("conv_stride") != [5, 2, 2, 2, 2, 2, 2]
            or configuration.get("num_conv_pos_embeddings", 128) != 128
            or configuration.get("num_conv_pos_embedding_groups", 16) != 16):
            raise ValueError("HuBERT 网络配置与官方基础模型不匹配。")
        hubert_config = HubertConfig.from_dict(configuration)
        hubert_state = validate_state(safe_load(hubert_dir / "pytorch_model.bin", torch), torch)
        self.hubert = HubertModelWithFinalProj(hubert_config)
        self.hubert.load_state_dict(hubert_state, strict=True)
        self.hubert.eval().to(self.device, dtype=self.dtype)
        del hubert_state
        preprocess = json.loads((hubert_dir / "preprocessor_config.json").read_text(encoding="utf-8"))
        self.normalize_hubert = bool(preprocess.get("do_normalize", False))
        rmvpe_state = validate_state(safe_load(options["rmvpe_path"], torch), torch, inference_batch_counters=True)
        self.rmvpe = RMVPE(options["rmvpe_path"], self.half, device=self.device, state_dict=rmvpe_state)
        del rmvpe_state
        self.net = None
        self.live = None
        self.live_key = None
        self.live_gpu_priority = options.get("live_gpu_priority", True) is not False
        self.model_stamp = None
        self.index_stamp = None
        self.index = self.index_vectors = None
        self.info = {"device": str(self.device), "torch": torch.__version__, "half": self.half,
                     "gpu": torch.cuda.get_device_name(self.device) if self.half else "CPU"}
        self.highpass = signal.butter(5, 48, btype="highpass", fs=16000, output="sos")

    @staticmethod
    def stamp(path):
        path = Path(path).resolve()
        metadata = path.stat()
        return str(path), metadata.st_size, metadata.st_mtime_ns

    def load_model(self, settings):
        np, torch = self.np, self.torch
        model_path, index_path = settings.validate_files()
        if model_path is None:
            raise ValueError("请先启用 RVC 并选择模型。")
        stamp = self.stamp(model_path)
        if stamp != self.model_stamp:
            checkpoint = safe_load(model_path, torch)
            config, clean, version, f0 = validate_checkpoint(checkpoint, torch)
            from infer.module import models
            name = f"SynthesizerTrnMs{256 if version == 'v1' else 768}NSFsid" + ("" if f0 else "_nono")
            net = getattr(models, name)(*config, **({"is_half": self.half} if f0 else {}))
            del net.enc_q
            net.load_state_dict(clean, strict=True)
            net.eval().to(self.device, dtype=self.dtype)
            net.remove_weight_norm()
            self.net, self.model_stamp = net, stamp
            self.version, self.f0, self.rate = version, int(f0), config[-1]
            self.index_stamp = None
            self.index = self.index_vectors = None
            self.info.update({"model": model_path.name, "model_path": str(model_path), "version": version,
                              "f0": bool(f0), "sample_rate": self.rate})
            del checkpoint, clean
        index_stamp = self.stamp(index_path) if index_path and settings.index_rate > 0 else None
        if index_stamp != self.index_stamp:
            if index_stamp:
                if index_stamp[1] > 1024 * 1024 * 1024:
                    raise ValueError("RVC FAISS 索引过大。")
                import faiss
                # faiss opens files through the narrow C runtime and cannot
                # read a path with non-ASCII characters on Windows.
                index = faiss.deserialize_index(np.frombuffer(Path(index_path).read_bytes(), dtype=np.uint8))
                dimension = 256 if self.version == "v1" else 768
                if index.d != dimension or not index.is_trained or not 1 <= index.ntotal <= 500_000:
                    raise ValueError("RVC FAISS 索引与声音模型不匹配。")
                vectors = index.reconstruct_n(0, index.ntotal)
                if vectors.shape != (index.ntotal, dimension) or not np.isfinite(vectors).all():
                    raise ValueError("RVC FAISS 索引包含无效特征。")
                self.index, self.index_vectors = index, vectors
            else:
                self.index = self.index_vectors = None
            self.index_stamp = index_stamp
        self.info["index"] = bool(self.index is not None)
        return self.info

    def _synthesize(self, audio, settings):
        """Infer one bounded window, with reflection to retain end consonants."""
        np, torch = self.np, self.torch
        requested = round(len(audio) * self.rate / 16000)
        if not len(audio) or np.max(np.abs(audio)) < 1e-7:
            return np.zeros(requested, dtype=np.float32)
        pad = 2560  # 160 ms of local edge context, not a second live overlap.
        rounded = math.ceil(len(audio) / 160) * 160
        source = np.pad(audio, (pad, pad + rounded - len(audio) + 320), mode="reflect" if len(audio) > 1 else "edge")
        length = len(source) // 160 - 2
        waveform = torch.from_numpy(np.ascontiguousarray(source)).to(self.device, dtype=self.dtype).unsqueeze(0)
        if self.normalize_hubert:
            waveform = torch.nn.functional.layer_norm(waveform, waveform.shape[1:])
        with torch.inference_mode():
            features = self.extract_features(self.hubert, waveform, self.version)
            original = features.clone() if self.f0 and settings.protect < 0.5 else None
            if self.index is not None and settings.index_rate:
                query = features[0].float().cpu().numpy()
                scores, identifiers = self.index.search(query, min(8, self.index.ntotal))
                valid = identifiers >= 0
                weights = np.where(valid, 1.0 / np.maximum(scores, 1e-6) ** 2, 0)
                total = weights.sum(axis=1, keepdims=True)
                if np.any(total <= 0):
                    raise ValueError("RVC 索引未找到有效近邻。")
                weights /= total
                vectors = self.index_vectors[np.maximum(identifiers, 0)]
                blend = np.sum(vectors * weights[:, :, None], axis=1)
                retrieved = torch.from_numpy(blend).to(self.device, dtype=features.dtype).unsqueeze(0)
                features = retrieved * settings.index_rate + features * (1 - settings.index_rate)
            features = torch.nn.functional.interpolate(features.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
            length = min(length, features.shape[1])
            features = features[:, :length]
            lengths = torch.tensor([length], device=self.device, dtype=torch.long)
            speaker = torch.tensor([0], device=self.device, dtype=torch.long)
            if self.f0:
                continuous = self.rmvpe.infer_from_audio(source.astype(np.float32), thred=0.03)[:length].astype(np.float32)
                if len(continuous) < length:
                    continuous = np.pad(continuous, (0, length - len(continuous)))
                # Preserve unvoiced frames for consonant protection. An entirely
                # silent/unvoiced window must never interpolate an empty array.
                continuous *= 2 ** (settings.semitones / 12)
                mel = 1127 * np.log1p(continuous / 700)
                low, high = 1127 * np.log1p(50 / 700), 1127 * np.log1p(1100 / 700)
                coarse = np.clip(np.rint((mel - low) * 254 / (high - low) + 1), 1, 255).astype(np.int64)
                pitch = torch.from_numpy(coarse).to(self.device).unsqueeze(0)
                pitchf = torch.from_numpy(continuous).to(self.device).unsqueeze(0)
                if original is not None:
                    original = torch.nn.functional.interpolate(original.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)[:, :length]
                    protection = torch.where(pitchf > 0, 1.0, settings.protect).unsqueeze(-1)
                    features = (features * protection + original * (1 - protection)).to(self.dtype)
                result = self.net.infer(features, lengths, pitch, pitchf, speaker)[0]
            else:
                result = self.net.infer(features, lengths, speaker)[0]
            converted = result[0, 0].float().cpu().numpy()
        offset = round(pad * self.rate / 16000)
        converted = converted[offset:offset + requested]
        if len(converted) < requested:
            converted = np.pad(converted, (0, requested - len(converted)))
        return np.ascontiguousarray(converted, dtype=np.float32)

    def stream(self, audio, rate, settings, reset):
        """Convert the next live block; returns the same frame count at ``rate``."""
        self.load_model(settings)
        if self.half and "gpu_priority" not in self.info:
            self.info["gpu_priority"] = raise_gpu_priority() if self.live_gpu_priority else "default"
        key = (rate, len(audio), self.model_stamp)
        if self.live is None or self.live_key != key:
            from sounddeck.rvc_stream import LiveStream
            self.live, self.live_key = LiveStream(self, rate, len(audio)), key
        elif reset:
            self.live.reset()
        result = self.live.process(audio, settings)
        if not self.np.isfinite(result).all():
            self.live.reset()
            raise ValueError("RVC 产生无效音频，请检查模型。")
        return self.np.ascontiguousarray(result, dtype="<f4"), self.live.skipped

    def convert(self, audio, rate, settings):
        np = self.np
        self.load_model(settings)
        source_frames = len(audio)
        divisor = math.gcd(16000, rate)
        source = self.signal.resample_poly(audio, 16000 // divisor, rate // divisor).astype(np.float32)
        source = self.signal.sosfiltfilt(self.highpass, source).astype(np.float32) if len(source) > 32 else source
        duration = round(source_frames * self.rate / rate)
        if len(source) <= 8 * 16000:
            result = self._synthesize(source, settings)
        else:
            # Context overlaps at the same source time. Weighted accumulation
            # avoids clicks while keeping every timestamp exactly once.
            result = np.zeros(round(len(source) * self.rate / 16000), dtype=np.float32)
            weights = np.zeros_like(result)
            hop, overlap = 8 * 16000, 640
            for start in range(0, len(source), hop):
                begin, end = max(0, start - overlap), min(len(source), start + hop + overlap)
                part = self._synthesize(source[begin:end], settings)
                first, last = round(begin * self.rate / 16000), round(end * self.rate / 16000)
                part = part[:last - first]
                fade = np.ones(len(part), dtype=np.float32)
                edge = round(overlap * self.rate / 16000)
                if begin:
                    fade[:edge * 2] = np.linspace(0, 1, min(edge * 2, len(fade)))
                if end < len(source):
                    fade[-edge * 2:] = np.linspace(1, 0, min(edge * 2, len(fade)))
                result[first:first + len(part)] += part * fade
                weights[first:first + len(part)] += fade
            result /= np.maximum(weights, 1e-8)
        if len(result) < duration:
            result = np.pad(result, (0, duration - len(result)))
        result = result[:duration]
        if not np.isfinite(result).all():
            raise ValueError("RVC 产生无效音频，请检查模型。")
        return np.ascontiguousarray(np.clip(result, -1, 1), dtype="<f4")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    arguments = parser.parse_args()
    output = sys.stdout.buffer
    sys.stdout = sys.stderr  # Dependency diagnostics cannot corrupt PCM frames.
    try:
        runtime = Runtime(json.loads(arguments.config))
        write_frame(output, {"id": 0, "ok": True, "info": runtime.info})
    except Exception as error:
        write_frame(output, {"id": 0, "ok": False, "error": str(error)[:2000]})
        return 1
    while True:
        try:
            header, payload = read_frame(sys.stdin.buffer)
        except EOFError:
            return 0
        except Exception:
            return 2
        identifier = header.get("id")
        try:
            bounded_int(identifier, 1, 2 ** 53, "请求编号")
            settings = runtime.Settings.from_dict(header.get("settings", {}))
            if header.get("op") == "load":
                if payload:
                    raise ValueError("载入请求不应包含音频。")
                info = runtime.load_model(settings)
                write_frame(output, {"id": identifier, "ok": True, "info": info})
            elif header.get("op") == "convert":
                rate = bounded_int(header.get("rate"), 8000, 192000, "输入采样率")
                frames = bounded_int(header.get("frames"), 1, MAX_PCM_BYTES // 4, "输入采样数")
                if len(payload) != frames * 4:
                    raise ValueError("RVC 音频 payload 与采样数不匹配。")
                audio = runtime.np.frombuffer(payload, dtype="<f4").copy()
                if not runtime.np.isfinite(audio).all():
                    raise ValueError("RVC 输入包含无效音频。")
                started = time.monotonic()
                result = runtime.convert(audio, rate, settings)
                runtime.info["conversion_seconds"] = time.monotonic() - started
                write_frame(output, {"id": identifier, "ok": True, "rate": runtime.rate,
                                     "frames": len(result), "info": runtime.info}, result.tobytes())
            elif header.get("op") == "stream":
                rate = bounded_int(header.get("rate"), 8000, 192000, "输入采样率")
                frames = bounded_int(header.get("frames"), 1, rate, "输入采样数")
                reset = header.get("reset", False)
                if len(payload) != frames * 4 or not isinstance(reset, bool):
                    raise ValueError("RVC 实时音频 payload 与采样数不匹配。")
                audio = runtime.np.frombuffer(payload, dtype="<f4").astype(runtime.np.float64)
                if not runtime.np.isfinite(audio).all():
                    raise ValueError("RVC 输入包含无效音频。")
                started = time.monotonic()
                result, silent = runtime.stream(audio, rate, settings, reset)
                write_frame(output, {"id": identifier, "ok": True, "rate": rate, "frames": len(result),
                                     "silent": bool(silent), "seconds": time.monotonic() - started,
                                     "info": runtime.info}, result.tobytes())
            else:
                raise ValueError("未知 RVC 请求。")
        except Exception as error:
            write_frame(output, {"id": identifier, "ok": False, "error": str(error)[:2000]})


if __name__ == "__main__":
    raise SystemExit(main())
