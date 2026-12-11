"""Isolated local UVR inference: verified network, restricted model loader.

Uses RVC's HP2/HP5 CascadedASPPNet and 4band_v2 parameters. The small
in-memory adapter replaces obsolete librosa positional calls and optional
resamplers with SciPy, never invoking the old WebUI or its file-writing code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time


UVR_FILES = {
    "infer/lib/uvr5_pack/lib_v5/nets_61968KB.py",
    "infer/lib/uvr5_pack/lib_v5/layers_123821KB.py",
    "infer/lib/uvr5_pack/lib_v5/spec_utils.py",
    "infer/lib/uvr5_pack/lib_v5/model_param_init.py",
    "infer/lib/uvr5_pack/lib_v5/modelparams/4band_v2.json",
}


def verify_uvr(root):
    root = Path(root).resolve()
    manifest = json.loads((root / "SOURCE_UVR.json").read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    if not UVR_FILES.issubset(files):
        raise ValueError("UVR 本地源码清单不完整。")
    for name, entry in files.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("UVR 本地源码路径无效。")
        digest = entry.get("sha256") if isinstance(entry, dict) else entry
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"UVR 本地源码校验失败：{name}")
    return root


class Runtime:
    def __init__(self, options):
        # -I intentionally omits the user's working directory and PYTHONPATH.
        # Only this controlled sibling module and checksum-verified vendor root
        # are added before importing neural-network code.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from rvc_worker import verify_vendor, safe_load, validate_state, bounded_int
        root = verify_uvr(verify_vendor(options["rvc_root"]))
        threads = bounded_int(options.get("threads", 4), 1, 16, "线程数")
        import numpy as np
        import torch
        from scipy import signal, fft
        self.np, self.torch, self.signal, self.fft = np, torch, signal, fft
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(min(threads, 4))
        selected = options.get("device", "auto")
        if selected not in {"auto", "cpu", "cuda", "cuda:0"}:
            raise ValueError("人声分离设备无效。")
        if selected.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("当前人声分离运行时无法使用 CUDA。")
        self.device = "cuda:0" if (selected == "auto" and torch.cuda.is_available()) else ("cpu" if selected == "auto" else selected)
        sys.path.insert(0, str(root))
        from infer.lib.uvr5_pack.lib_v5.nets_61968KB import CascadedASPPNet
        from infer.lib.uvr5_pack.lib_v5.model_param_init import ModelParameters
        from infer.lib.uvr5_pack.lib_v5 import spec_utils
        self.spec_utils = spec_utils
        self.mp = ModelParameters(str(root / "infer/lib/uvr5_pack/lib_v5/modelparams/4band_v2.json"))
        path = Path(options["model_path"]).resolve()
        if path.name not in {"HP2_all_vocals.pth", "HP5_only_main_vocal.pth"}:
            raise ValueError("人声分离仅支持本地 HP2 或 HP5 标准模型。")
        state = validate_state(safe_load(path, torch, max_bytes=128 * 1024 * 1024), torch,
                               max_elements=40_000_000, inference_batch_counters=True)
        model = CascadedASPPNet(self.mp.param["bins"] * 2)
        model.load_state_dict(state, strict=True)
        self.model = model.float().eval().to(self.device)
        self.info = {"model": path.name, "model_path": str(path), "device": self.device,
                     "torch": torch.__version__, "algorithm": "UVR5 / CascadedASPPNet / 4band_v2",
                     "precision": "float32", "model_sample_rate": 44100}
        del state

    def resample(self, wave, source_rate, target_rate, *, fourier=False):
        if source_rate == target_rate:
            return wave
        count = max(1, round(wave.shape[-1] * target_rate / source_rate))
        if fourier:
            result = self.signal.resample(wave, count, axis=-1)
        else:
            divisor = math.gcd(source_rate, target_rate)
            result = self.signal.resample_poly(wave, target_rate // divisor, source_rate // divisor,
                                               axis=-1, window=("kaiser", 8.6))
            result = result[..., :count]
        return self.np.ascontiguousarray(result, dtype=self.np.float32)

    def spectrogram(self, wave, band):
        np = self.np
        n_fft, hop = band["n_fft"], band["hl"]
        window = self.signal.get_window("hann", n_fft, fftbins=True).astype(np.float32)
        centered = np.pad(wave, ((0, 0), (n_fft // 2, n_fft // 2)))
        blocks = np.lib.stride_tricks.sliding_window_view(centered, n_fft, axis=-1)[:, ::hop]
        spectrum = self.fft.rfft(blocks * window, axis=-1)
        return np.asfortranarray(spectrum.transpose(0, 2, 1), dtype=np.complex64)

    def inverse_spectrogram(self, spectrum, band, count):
        np = self.np
        n_fft, hop = band["n_fft"], band["hl"]
        window = self.signal.get_window("hann", n_fft, fftbins=True).astype(np.float32)
        blocks = self.fft.irfft(spectrum.transpose(0, 2, 1), n=n_fft, axis=-1) * window
        length = n_fft + (blocks.shape[1] - 1) * hop
        wave, weights = np.zeros((2, length), dtype=np.float32), np.zeros(length, dtype=np.float32)
        for index in range(blocks.shape[1]):
            start = index * hop
            wave[:, start:start + n_fft] += blocks[:, index]
            weights[start:start + n_fft] += window * window
        wave /= np.maximum(weights, 1e-8)
        wave = wave[:, n_fft // 2:n_fft // 2 + count]
        if wave.shape[-1] < count:
            wave = np.pad(wave, ((0, 0), (0, count - wave.shape[-1])))
        return wave

    def reconstruct(self, spectrum, high_end, frames):
        np, params, helpers = self.np, self.mp.param, self.spec_utils
        bands = params["band"]
        wave, offset = None, 0
        for d in range(1, len(bands) + 1):
            band = bands[d]
            spec = np.zeros((2, band["n_fft"] // 2 + 1, spectrum.shape[-1]), dtype=np.complex64)
            width = band["crop_stop"] - band["crop_start"]
            spec[:, band["crop_start"]:band["crop_stop"]] = spectrum[:, offset:offset + width]
            offset += width
            if d == len(bands):
                high = helpers.mirroring("mirroring", spectrum, high_end, self.mp)
                final_bin = band["n_fft"] // 2
                spec[:, final_bin - high.shape[1]:final_bin] = high
            if band.get("hpf_start", 0) > 0:
                helpers.fft_hp_filter(spec, band["hpf_start"], band["hpf_stop"] - 1)
            if d < len(bands):
                helpers.fft_lp_filter(spec, band["lpf_start"], band["lpf_stop"])
            count = max(1, round(frames * band["sr"] / params["sr"]))
            reconstructed = self.inverse_spectrogram(spec, band, count)
            wave = reconstructed if wave is None else wave + reconstructed
            if d < len(bands):
                wave = self.resample(wave, band["sr"], bands[d + 1]["sr"], fourier=True)
                next_count = max(1, round(frames * bands[d + 1]["sr"] / params["sr"]))
                if wave.shape[-1] < next_count:
                    wave = np.pad(wave, ((0, 0), (0, next_count - wave.shape[-1])))
                wave = wave[..., :next_count]
        return np.ascontiguousarray(wave, dtype=np.float32)

    def separate(self, audio, rate, progress):
        np, params = self.np, self.mp.param
        channels, frames = audio.shape[1], len(audio)
        stereo = audio.T if channels == 2 else np.repeat(audio.T, 2, axis=0)
        source = self.resample(stereo, rate, params["sr"])
        source_frames = source.shape[-1]
        # Leave a complete final STFT hop so synthesis preserves the tail.
        padded = np.pad(source, ((0, 0), (0, max(960, 480 + 480 - source_frames % 480))))
        bands = params["band"]
        spectra, waves = {}, {}
        for d in range(len(bands), 0, -1):
            band = bands[d]
            waves[d] = padded if d == len(bands) else self.resample(waves[d + 1], bands[d + 1]["sr"], band["sr"])
            spectra[d] = self.spectrogram(waves[d], band)
        mixture = self.spec_utils.combine_spectrograms(spectra, self.mp)
        magnitude = np.abs(mixture)
        coefficient = float(magnitude.max())
        if not math.isfinite(coefficient):
            raise ValueError("人声分离频谱包含无效数值。")
        if coefficient <= 1e-12:
            progress(1.0)
            return np.zeros_like(audio), np.zeros_like(audio)
        window, offset = 512, self.model.offset
        roi = window - 2 * offset
        n_frame = mixture.shape[-1]
        n_window = math.ceil(n_frame / roi)
        normalized = np.pad(magnitude / coefficient,
                            ((0, 0), (0, 0), (offset, roi - n_frame % roi + offset)))
        predicted = np.empty((2, mixture.shape[1], n_window * roi), dtype=np.float32)
        aggression = {"value": 0.1, "split_bin": bands[1]["crop_stop"]}
        with self.torch.inference_mode():
            for index in range(n_window):
                start = index * roi
                tensor = self.torch.from_numpy(normalized[None, ..., start:start + window]).to(self.device)
                estimate = self.model.predict(tensor, aggression).float().cpu().numpy()[0]
                predicted[..., start:start + roi] = estimate
                del tensor, estimate
                progress((index + 1) / n_window * 0.85)
        predicted = predicted[..., :n_frame] * coefficient
        accompaniment_spec = predicted * np.exp(1j * np.angle(mixture))
        top = bands[len(bands)]
        high_bins = top["n_fft"] // 2 - top["crop_stop"] + params["pre_filter_stop"] - params["pre_filter_start"]
        high_end = spectra[len(bands)][:, top["n_fft"] // 2 - high_bins:top["n_fft"] // 2, :n_frame]
        accompaniment = self.reconstruct(accompaniment_spec, high_end, padded.shape[-1])[..., :source_frames]
        accompaniment = self.resample(accompaniment, params["sr"], rate)
        if accompaniment.shape[-1] < frames:
            accompaniment = np.pad(accompaniment, ((0, 0), (0, frames - accompaniment.shape[-1])))
        accompaniment = accompaniment[..., :frames]
        # The network predicts accompaniment. Its residual is the vocal stem;
        # taking the residual in the input rate preserves every original sample.
        vocals = stereo - accompaniment
        if channels == 1:
            accompaniment, vocals = accompaniment.mean(axis=0, keepdims=True), vocals.mean(axis=0, keepdims=True)
        if not np.isfinite(accompaniment).all() or not np.isfinite(vocals).all():
            raise ValueError("分离模型产生了无效音频。")
        progress(1.0)
        return np.ascontiguousarray(vocals.T, dtype="<f4"), np.ascontiguousarray(accompaniment.T, dtype="<f4")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    options = json.loads(parser.parse_args().config)
    output = sys.stdout.buffer
    sys.stdout = sys.stderr
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from rvc_worker import read_frame, write_frame, bounded_int, MAX_PCM_BYTES
    try:
        runtime = Runtime(options)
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
            if header.get("op") != "separate":
                raise ValueError("未知人声分离请求。")
            rate = bounded_int(header.get("rate"), 8000, 192000, "采样率")
            frames = bounded_int(header.get("frames"), 1, MAX_PCM_BYTES // 16, "采样数")
            channels = bounded_int(header.get("channels"), 1, 2, "声道数")
            if len(payload) != frames * channels * 4 or frames / rate > 70:
                raise ValueError("人声分离分段长度无效。")
            audio = runtime.np.frombuffer(payload, dtype="<f4").reshape(frames, channels).copy()
            if not runtime.np.isfinite(audio).all():
                raise ValueError("人声分离输入包含无效音频。")
            def progress(value):
                write_frame(output, {"id": identifier, "ok": True, "type": "progress", "progress": float(value)})
            started = time.monotonic()
            vocals, accompaniment = runtime.separate(audio, rate, progress)
            runtime.info["separation_seconds"] = time.monotonic() - started
            result = runtime.np.concatenate((vocals, accompaniment), axis=1)
            write_frame(output, {"id": identifier, "ok": True, "rate": rate, "frames": frames,
                                 "channels": channels, "info": runtime.info}, result.tobytes())
        except Exception as error:
            write_frame(output, {"id": identifier, "ok": False, "error": str(error)[:2000]})


if __name__ == "__main__":
    raise SystemExit(main())
