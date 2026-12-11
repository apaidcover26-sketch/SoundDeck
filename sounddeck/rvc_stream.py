"""Stateful block-by-block RVC conversion for the live microphone.

Imported only inside the isolated RVC worker (it needs Torch). The clip path
converts whole windows; live speech instead keeps rolling state so that each
request only pays for the audio that is actually new:

* HuBERT sees a long rolling context, but the flow and vocoder decode only the
  tail that will be emitted (``skip_head`` / ``return_length``).
* Pitch is cached per frame; RMVPE runs on the recent tail only.
* Consecutive blocks are phase-aligned (SOLA) before the crossfade, so held
  vowels do not dip or flutter at block boundaries.
* A silent tail skips the networks entirely and leaves the GPU to other apps.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy import signal

FRAME_MS = 10
CONTEXT_MS = 1500     # rolling HuBERT context ahead of the decoded tail
CROSSFADE_MS = 50
SEARCH_MS = 10        # SOLA search range
GATE_DB = -60.0       # tail quieter than this is emitted as silence
PITCH_MIRROR_MS = 160 # reflected audio appended for the pitch tracker
F0_MIN, F0_MAX = 50.0, 1100.0
_MEL_MIN = 1127 * math.log(1 + F0_MIN / 700)
_MEL_MAX = 1127 * math.log(1 + F0_MAX / 700)


class Resampler:
    """Windowed-sinc polyphase resampler evaluated as one convolution."""

    def __init__(self, source: int, target: int, device, width: int = 6, rolloff: float = 0.97):
        divisor = math.gcd(source, target)
        self.source, self.target = source // divisor, target // divisor
        self.identity = self.source == self.target
        if self.identity:
            return
        base = min(self.source, self.target) * rolloff
        self.width = math.ceil(width * self.source / base)
        index = torch.arange(-self.width, self.width + self.source, dtype=torch.float64)[None, None] / self.source
        time = torch.arange(0, -self.target, -1, dtype=torch.float64)[:, None, None] / self.target + index
        time = (time * base).clamp(-width, width)
        window = torch.cos(time * math.pi / width / 2) ** 2
        time = time * math.pi
        kernel = torch.where(time == 0, torch.ones_like(time), torch.sin(time) / time)
        self.kernel = (kernel * window * (base / self.source)).float().to(device)

    def __call__(self, audio: torch.Tensor) -> torch.Tensor:
        if self.identity:
            return audio
        length = audio.shape[0]
        padded = F.pad(audio[None, None], (self.width, self.width + self.source))
        result = F.conv1d(padded, self.kernel, stride=self.source).transpose(1, 2).reshape(-1)
        return result[: math.ceil(self.target * length / self.source)]


class LiveStream:
    """Rolling state for one live microphone configuration."""

    def __init__(self, runtime, rate: int, frames: int):
        unit = rate // 100
        if rate % 100 or frames % unit or not 4 <= frames // unit <= 100:
            raise ValueError("实时变声块长必须是 10 毫秒的整数倍（40 毫秒到 1 秒）。")
        self.runtime, self.rate, self.frames = runtime, rate, frames
        device = self.device = runtime.device
        self.n_block = frames // unit
        self.n_fade = CROSSFADE_MS // FRAME_MS
        self.n_search = SEARCH_MS // FRAME_MS
        self.n_extra = CONTEXT_MS // FRAME_MS
        self.n_return = self.n_block + self.n_fade + self.n_search
        self.n_total = self.n_extra + self.n_return
        self.fade_io, self.search_io = self.n_fade * unit, self.n_search * unit
        self.n_margin = 2  # resampler edge guard, in frames
        self.tail = torch.zeros((self.n_block + 2 * self.n_margin) * unit, device=device)
        self.audio16 = torch.zeros(self.n_total * 160, device=device)
        self.pitch = torch.ones(self.n_total, dtype=torch.long, device=device)
        self.pitchf = torch.zeros(self.n_total, device=device)
        self.n_pitch_tail = min(self.n_total, self.n_block + 45)
        self.n_pitch_write = min(self.n_pitch_tail, self.n_block + 5)
        self.to16 = Resampler(rate, 16000, device)
        self.from_model = Resampler(runtime.rate, rate, device)
        ramp = torch.linspace(0, 1, self.fade_io, device=device)
        self.fade_in = torch.sin(0.5 * math.pi * ramp) ** 2
        self.fade_out = 1 - self.fade_in
        self.sola = torch.zeros(self.fade_io, device=device)
        self.ones = torch.ones(1, 1, self.fade_io, device=device)
        self.speaker = torch.tensor([0], device=device, dtype=torch.long)
        self.lengths = torch.tensor([self.n_total], device=device, dtype=torch.long)
        self.highpass = signal.butter(5, 48, btype="highpass", fs=rate, output="sos")
        self.highpass_state = np.zeros((self.highpass.shape[0], 2))
        self.skipped = False
        # Every live call has the same tensor shapes, so the three networks
        # are replayed as CUDA graphs: one launch instead of several hundred
        # small kernels (measured on an RTX 3060: 58 ms -> 15 ms per block).
        # HuBERT/RMVPE graphs are shared by all streams; the synthesizer graph
        # belongs to this stream because it captures the loaded voice model.
        self.shared_graphs = self.voice_graphs = None
        if device.type == "cuda":
            try:
                from tools.cuda_graph import _GraphCache, detect_cuda_graph_support
                if detect_cuda_graph_support(device):
                    if getattr(runtime, "live_graphs", None) is None:
                        runtime.live_graphs = _GraphCache()
                    self.shared_graphs, self.voice_graphs = runtime.live_graphs, _GraphCache()
            except Exception:
                self.shared_graphs = self.voice_graphs = None

    def _run(self, cache, key, function, *inputs):
        """Replay ``function`` as a CUDA graph, or call it directly."""
        if cache is None:
            return function(*inputs)
        try:
            return cache.run((key,), function, inputs)
        except Exception:
            # Never let an accelerator problem silence the microphone.
            self.shared_graphs = self.voice_graphs = None
            return function(*inputs)

    def reset(self):
        for buffer in (self.tail, self.audio16, self.pitchf, self.sola):
            buffer.zero_()
        self.pitch.fill_(1)
        self.highpass_state[:] = 0

    def _features(self, settings):
        runtime = self.runtime
        waveform = self.audio16[None].to(runtime.dtype)
        if runtime.normalize_hubert:
            waveform = F.layer_norm(waveform, waveform.shape[1:])
        features = self._run(self.shared_graphs, f"hubert-{runtime.version}",
                             lambda audio: runtime.extract_features(runtime.hubert, audio, runtime.version), waveform)
        features = torch.cat([features, features[:, -1:]], dim=1)
        original = None
        if runtime.index is not None and settings.index_rate:
            # Retrieval only for frames that will be decoded.
            original = features
            first = max(0, self.n_extra // 2 - 13)
            query = features[0, first:].float().cpu().numpy()
            scores, identifiers = runtime.index.search(query, min(8, runtime.index.ntotal))
            valid = identifiers >= 0
            weights = np.where(valid, 1.0 / np.maximum(scores, 1e-6) ** 2, 0)
            total = weights.sum(axis=1, keepdims=True)
            if np.any(total <= 0):
                raise ValueError("RVC 索引未找到有效近邻。")
            weights /= total
            blend = np.sum(runtime.index_vectors[np.maximum(identifiers, 0)] * weights[:, :, None], axis=1)
            retrieved = torch.from_numpy(blend).to(self.device, dtype=features.dtype)
            features = features.clone()
            features[0, first:] = retrieved * settings.index_rate + features[0, first:] * (1 - settings.index_rate)
        return self._upsample(features), None if original is None else self._upsample(original)

    def _upsample(self, features):
        features = F.interpolate(features.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
        missing = self.n_total - features.shape[1]
        if missing > 0:
            features = torch.cat([features, features[:, -1:].expand(-1, missing, -1)], dim=1)
        return features[:, : self.n_total]

    def _shift_pitch(self):
        block = self.n_block
        self.pitch[:-block] = self.pitch[block:].clone()
        self.pitchf[:-block] = self.pitchf[block:].clone()

    def _update_pitch(self, settings):
        tail, write = self.n_pitch_tail, self.n_pitch_write
        # RMVPE needs audio on both sides of a frame. With nothing after the
        # newest samples it called 71% of the newest voiced frames unvoiced
        # (11% over a whole block), and an unvoiced frame is synthesised as
        # breath: short syllables of fast speech vanished. Mirroring 160 ms
        # past the edge brings first-estimate misses down to 2%.
        audio = self.audio16[-tail * 160:]
        mirror = PITCH_MIRROR_MS // FRAME_MS * 160
        audio = torch.cat([audio, audio[-mirror - 1:-1].flip(0)])
        rmvpe = self.runtime.rmvpe
        if self.shared_graphs is None:
            f0 = rmvpe.infer_from_audio(audio, thred=0.03)
        else:
            # Same steps as RMVPE.infer_from_audio with the network replayed.
            mel = rmvpe.mel_extractor(audio[None].float(), center=True)
            count = mel.shape[-1]
            mel = F.pad(mel, (0, 32 * ((count - 1) // 32 + 1) - count))
            mel = mel.half() if rmvpe.is_half else mel.float()
            hidden = self._run(self.shared_graphs, "rmvpe", lambda value: rmvpe.model(value), mel)
            f0 = rmvpe.decode(hidden[:, :count].squeeze(0).float().cpu().numpy(), thred=0.03)
        f0 = np.asarray(f0[:tail], dtype=np.float32)
        if len(f0) < tail:
            f0 = np.pad(f0, (0, tail - len(f0)))
        f0 = torch.from_numpy(f0[-write:]).to(self.device) * 2 ** (settings.semitones / 12)
        mel = 1127 * torch.log1p(f0 / 700)
        coarse = ((mel - _MEL_MIN) * 254 / (_MEL_MAX - _MEL_MIN) + 1).round().clamp(1, 255)
        self._shift_pitch()
        self.pitch[-write:] = coarse.long()
        self.pitchf[-write:] = f0

    @torch.no_grad()
    def process(self, block: np.ndarray, settings) -> np.ndarray:
        runtime, frames, device = self.runtime, self.frames, self.device
        block, self.highpass_state = signal.sosfilt(self.highpass, block, zi=self.highpass_state)
        new = torch.from_numpy(np.ascontiguousarray(block, dtype=np.float32)).to(device)
        self.tail[:-frames] = self.tail[frames:].clone()
        self.tail[-frames:] = new
        # Resample slightly more than the new block; the extra margin rewrites
        # the samples that were at the right edge of the previous call.
        fresh = self.to16(self.tail)[self.n_margin * 160:]
        shift = self.n_block * 160
        self.audio16[:-shift] = self.audio16[shift:].clone()
        self.audio16[-fresh.shape[0]:] = fresh

        power = self.audio16[-self.n_return * 160:].view(-1, 160).pow(2).mean(1).max()
        self.skipped = 10 * math.log10(float(power) + 1e-12) < GATE_DB
        if self.skipped:
            self._shift_pitch()
            self.pitch[-self.n_block:] = 1
            self.pitchf[-self.n_block:] = 0
            output = torch.zeros(frames, device=device)
            output[: self.fade_io] = self.sola * self.fade_out
            self.sola.zero_()
            return output.cpu().numpy()

        features, original = self._features(settings)
        if runtime.f0:
            self._update_pitch(settings)
            if original is not None and settings.protect < 0.5:
                protection = torch.where(self.pitchf > 0, 1.0, settings.protect)[None, :, None].to(features.dtype)
                features = features * protection + original * (1 - protection)
            result = self._run(
                self.voice_graphs, "voice",
                lambda phone, pitch, pitchf: runtime.net.infer(
                    phone, self.lengths, pitch, pitchf, self.speaker,
                    skip_head=self.n_extra, return_length=self.n_return)[0],
                features.contiguous(), self.pitch[None], self.pitchf[None])
        else:
            result = self._run(
                self.voice_graphs, "voice",
                lambda phone: runtime.net.infer(phone, self.lengths, self.speaker,
                                                skip_head=self.n_extra, return_length=self.n_return)[0],
                features.contiguous())
        audio = self.from_model(result[0, 0].float())
        wanted = frames + self.fade_io + self.search_io
        if audio.shape[0] < wanted:
            audio = F.pad(audio, (0, wanted - audio.shape[0]))

        # SOLA: pick the offset whose start best matches the previous tail.
        head = audio[: self.fade_io + self.search_io][None, None]
        correlation = F.conv1d(head, self.sola[None, None])[0, 0]
        energy = torch.sqrt(F.conv1d(head ** 2, self.ones)[0, 0] + 1e-8)
        offset = int(torch.argmax(correlation / energy))
        audio = audio[offset: offset + frames + self.fade_io].clone()
        audio[: self.fade_io] = audio[: self.fade_io] * self.fade_in + self.sola * self.fade_out
        self.sola = audio[frames:].clone()
        return audio[:frames].clamp(-1, 1).cpu().numpy()
