# SoundDeck

English | [简体中文](README.zh-CN.md)

A local audio toolbox for Windows 10/11 x64: instant replay of whatever your PC is playing, a soundboard with global hotkeys,
subtitle-based clip selection, playback into voice chat, live microphone voice changing (effects or RVC models),
PC-audio relay and vocal separation. Everything runs on your own machine; no audio is uploaded.

![SoundDeck main window](docs/screenshot.png)

> The user interface is currently in Chinese only.

## Features

- **Instant replay**: keeps the last 60 seconds of a playback device in a rolling buffer. Save the last 10 / 30 / 60 s with a button or **Ctrl+Alt+F8**, drop markers with **Ctrl+Alt+F7**. Normal recording (up to 30 min) can run at the same time.
- **Subtitles to find clips**: local speech recognition with faster-whisper (CPU int8, auto language). Click a subtitle line to select that span of audio; search subtitles across the whole library. Import/export SRT. Chinese output is normalized to Simplified Chinese.
- **Clip effects**: reverse, pitch −24…+24 semitones, independent speed 0.5–2×, 20 presets (low, bright, robot, phone, echo, "temple echo", radio, monster, auto-tune style "electro"…), optional loudness matching, WAV export.
- **Soundboard**: favourite clips as cards with categories and global hotkeys (Ctrl+Alt+1…9 by default, or your own), including hold-to-play.
- **Play into voice chat** through a virtual cable (VB-CABLE or VoiceMeeter), optionally mixed with your real microphone, with peak protection and a mono-compatibility mode.
- **Live voice changing**: effects, an RVC voice model, or RVC plus effects on your microphone. RVC runs as streaming inference in a separate process: rolling context, per-frame pitch cache, only the new 160 ms are decoded, SOLA phase alignment, and CUDA Graph replay on NVIDIA GPUs. On an RTX 3060 Laptop GPU one block takes about 22 ms; algorithmic latency is the block length plus about 60 ms. The process can request real-time GPU scheduling priority so games don't starve it.
- **RVC on clips** and **vocal / accompaniment separation** (UVR5 HP2) of a selected span.
- **PC-audio relay**: forward what the PC is playing into voice chat.

## Run from source

1. Install [Python 3.12 x64](https://www.python.org/downloads/windows/).
2. Clone or download this repository and double-click `start.bat`. The first run creates `.venv` and installs the dependencies from PyPI (PySide6, Pedalboard, faster-whisper, …). Alternatively run `install.ps1`, then `.venv\Scripts\python.exe run.py`.
3. The speech-recognition model is downloaded the first time you extract subtitles (tiny/base/small ≈ 75/145/465 MB).

There is no prebuilt download yet: the full portable package with the RVC runtime and models is about 3.7 GB, above GitHub's per-file release limit. See [Build](#build) to make one yourself.

### Optional: RVC voice changing and vocal separation

Both run in a separate Python process that needs PyTorch; they are kept out of the main app environment.

1. Create a second Python 3.12 environment and install [docs/rvc-runtime-requirements.txt](docs/rvc-runtime-requirements.txt). It pins the CUDA 11.8 build of PyTorch (NVIDIA GPU). Without an NVIDIA GPU, install the CPU build of torch instead; real-time speed then depends on your CPU.

   ```powershell
   py -3.12 -m venv rvc-venv
   rvc-venv\Scripts\python.exe -m pip install -r docs\rvc-runtime-requirements.txt
   ```

2. Create an `rvc-assets` folder in the repository root and download the base models from [lj1995/VoiceConversionWebUI](https://huggingface.co/lj1995/VoiceConversionWebUI/tree/main) on Hugging Face:
   - `hubert_base/config.json`, `preprocessor_config.json`, `pytorch_model.bin` → `rvc-assets\hubert_base\`
   - `rmvpe.pt` → `rvc-assets\rmvpe.pt`
   - for vocal separation, `uvr5_weights/HP2_all_vocals.pth` → `rvc-assets\uvr5_weights\HP2_all_vocals.pth`
3. Start SoundDeck, open the **RVC 模型** (RVC model) tab, click **RVC 环境** (RVC environment) and set **新版 Python** to the `python.exe` of the environment from step 1. HuBERT and RMVPE already point at `rvc-assets`.
4. Bring your own voice model (an exported RVC `.pth`, optionally with its `.index`). This repository contains no voice models.

![RVC tab](docs/screenshot-rvc.png)

### Routing into voice chat

Programs can't write into a physical microphone, so you need a virtual audio device: install [VB-CABLE](https://vb-audio.com/Cable/) and pick **CABLE Input** as SoundDeck's voice output and **CABLE Output** as the microphone in your chat app, or use VoiceMeeter (**VoiceMeeter Input** → **VoiceMeeter Output**).

## Data

The library, subtitles, model cache and logs live in the Qt application data folder, usually `%LOCALAPPDATA%/SoundDeck/SoundDeck`.

## Build

`requirements-lock.txt` records the verified versions; `requirements.txt` gives compatible ranges.

- Tests: install pytest, then `python -m pytest tests -q` (0.5.1: 700 passed, 1 skipped).
- Folder build with PyInstaller: `build.ps1` or `python build.py`. Add `--model-dir <dir>` to bundle subtitle models (a folder with `base/` etc.), and `--rvc-runtime <standalone Python runtime> --rvc-assets <rvc-assets>` for the full RVC build. Keep `vendor/rvc` as is.

More details (Chinese): [README.zh-CN.md](README.zh-CN.md), [RVC_GUIDE.md](RVC_GUIDE.md), [FEATURES_GUIDE.md](FEATURES_GUIDE.md), [TESTING.md](TESTING.md).

## License

SoundDeck is licensed under [GPL-3.0-or-later](LICENSE), because it uses Spotify's GPL-3.0 [Pedalboard](https://github.com/spotify/pedalboard). Third-party components keep their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The RVC inference code under `vendor/rvc` comes from [RVC-Project](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) (MIT); its file hashes are checked at start-up, so don't change those files' contents or line endings.
