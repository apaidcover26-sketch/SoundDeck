# Third-party components

SoundDeck uses the following upstream components. Their original copyright,
license, and notice files remain applicable. The packaged application includes
the license files collected from the installed distributions in `licenses/`.
This list is an attribution index, not a replacement for those license texts.

| Component | Purpose | License and source |
| --- | --- | --- |
| PyAudioWPatch | Windows WASAPI loopback capture and audio output | Fork: Apache-2.0, Copyright (c) 2022 S0D3S. [Source and license](https://github.com/s0d3s/PyAudioWPatch/blob/master/LICENSE.txt). The underlying PyAudio and PortAudio retain their own MIT notices. |
| PyAudio | Python bindings underlying PyAudioWPatch | MIT. [Source and license](https://people.csail.mit.edu/hubert/pyaudio/). |
| PortAudio | Native audio device access | MIT. [License](https://github.com/PortAudio/portaudio/blob/master/LICENSE.txt). |
| Pedalboard | Pitch shifting, time stretching, effects and audio file decoding | GPL-3.0, Spotify AB. [Source](https://github.com/spotify/pedalboard), [license](https://github.com/spotify/pedalboard/blob/master/LICENSE), [notice](https://github.com/spotify/pedalboard/blob/master/NOTICE). |
| NumPy | Audio sample arrays | BSD-3-Clause. [License](https://github.com/numpy/numpy/blob/main/LICENSE.txt). Binary wheels also include notices for their bundled numerical libraries. |
| SciPy | Whole-clip sample rate conversion and streaming FIR filter design | BSD-3-Clause. [Source and license](https://github.com/scipy/scipy/blob/main/LICENSE.txt). |
| PySide6, Shiboken6 and Qt | Desktop user interface | Open-source LGPL-3.0 / GPL-3.0 options, with component-specific exceptions and third-party notices. [Qt for Python licenses](https://doc.qt.io/qtforpython-6/licenses.html), [Qt licensing](https://www.qt.io/development/qt-framework/qt-licensing). |
| faster-whisper | Local speech recognition with timestamps | MIT. [Source and license](https://github.com/SYSTRAN/faster-whisper/blob/master/LICENSE). |
| opencc-python-reimplemented / OpenCC | Offline traditional-to-simplified subtitle normalization | Apache-2.0. [Python source and license](https://github.com/yichen0831/opencc-python), [OpenCC dictionaries and upstream license](https://github.com/BYVoid/OpenCC/blob/master/LICENSE). |
| CTranslate2 | CPU inference for local speech recognition | MIT, SYSTRAN and The OpenNMT Authors. [Source and license](https://github.com/OpenNMT/CTranslate2/blob/master/LICENSE). |

## Libraries inside Pedalboard

Pedalboard includes JUCE and its bundled VST3 SDK under GPLv3, Rubber Band and
FFTW under GPLv2-or-later, libmp3lame under LGPLv2 with GPLv3 inclusion, libgsm
under ISC, and public-domain dr_wav. Their notices and licenses are included in
[Pedalboard's upstream license information](https://github.com/spotify/pedalboard#license).
No external VST plug-ins are bundled by SoundDeck.

## Speech recognition dependencies and models

The installed faster-whisper distribution brings additional runtime dependencies,
including PyAV/FFmpeg, Hugging Face Hub, tokenizers and ONNX Runtime. Their exact
versions and license texts are supplied with the installed distributions and
preserved by the build's license collector. PyAV is BSD-3-Clause; bundled FFmpeg
libraries have their own LGPL/GPL notices. [PyAV licensing](https://github.com/PyAV-Org/PyAV/blob/main/LICENSE.txt).

The packaged base Whisper model is included with its MIT license and model
revision. Other optional models are downloaded on first use from the provider
and cached locally. The original
Whisper model and code use MIT licensing. [Whisper license](https://github.com/openai/whisper/blob/main/LICENSE),
[faster-whisper model documentation](https://github.com/SYSTRAN/faster-whisper#model-conversion).

## RVC inference and independent runtime

Selected inference modules from [RVC-Project/Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)
are included under MIT, pinned at `81eed5e8f68b6bed1789f682fe78cdd324495afc`.
`vendor/rvc/LICENSE` and `SOURCE.json` preserve the source revision, hashes and
local patch notes. SoundDeck provides its own subprocess interface and safe
weights-only model loading. No RVC training/WebUI code or voice models are bundled.

The HuBERT and RMVPE foundation assets are provided by
[lj1995/VoiceConversionWebUI](https://huggingface.co/lj1995/VoiceConversionWebUI)
(model repository declares MIT). Asset provenance and SHA-256 are recorded in
`rvc-assets/`. This attribution does not grant rights to imported voice models.

The optional bundled independent runtime includes CPython (PSF license), PyTorch
(BSD-style license plus native dependency notices), Transformers/tokenizers
(Apache-2.0), FAISS (MIT), librosa (ISC), safetensors (Apache-2.0), NumPy/SciPy and
their dependencies. Exact versions and original package licenses are preserved
inside `rvc-runtime`. NVIDIA CUDA libraries included in the PyTorch wheel retain
their vendor licenses. They do not change the project's own GPL-compatible terms.

## Local UVR vocal separation

Selected UVR5 CascadedASPPNet modules and four-band configuration are reused
from an RVC-Project WebUI release under MIT. The exact files and hashes are
recorded separately in `vendor/rvc/SOURCE_UVR.json`; `LICENSE_UVR` preserves the
original license. This set has no verified upstream commit identifier and is
separate from the newer pinned RVC inference revision. SoundDeck supplies a
bounded in-memory worker with SciPy FFT/STFT processing and safe tensor-only
checkpoint loading. The HP2 vocal-separation weight (`HP2_all_vocals.pth`, from
the RVC/UVR5 releases) is not part of this source repository; a packaged build
copies it into `models/rvc/assets/uvr5_weights` with its SHA-256.
No RVC voice models are included.

## Virtual microphone driver

VB-CABLE is a separate product by VB-Audio Software, provided under its own
terms; it is not bundled or modified by SoundDeck. Download and install it from
[VB-Audio's official page](https://vb-audio.com/Cable/).

## Redistribution

Because this application incorporates Pedalboard, redistribute the combined
application under GPLv3-compatible terms with its corresponding source, build
instructions, copyright notices and complete license texts. Preserve the
upstream license files of every shipped runtime dependency. This file does not
grant trademark rights or change the license of any imported audio.
