# 0.5.0 压缩包验证（2026-10-11）

新增电脑声音实时转播、选段人声/伴奏分离、字幕位于 RVC 上方，以及程序底部统一进度条。本次只生成 ZIP，不修改 D 盘安装。

完整回归：677 passed、12 subtests passed，48.36 秒。涵盖共享录音/即时重放/转播采集生命周期、跨采样率 FIR、实时混音和峰值限制、环路拦截、路由切换静音、停止片段不中断转播；UI 中选段快照、双文件与库记录保存回滚、成功/失败/取消后 worker 关闭；未知进度、已知百分比、并行任务和链式任务的进度条生命周期。

真实 HP2 神经模型已在 Torch 2.7.1+cu118、RTX 3060 Laptop 6 GB 和 CPU 上验证。6.952 秒合成中文语音与钢琴/低音/鼓声混合，二者都使用完全相同的左右声道；因此中心声道抵消无法通过此测试。分离人声中的源语音回归系数约 0.943、音乐约 0.052；伴奏中语音约 0.057、音乐约 0.948。此测量只针对已知合成混合，不代表所有音乐的纯度。三段处理含冷启动约 5.14 秒，合成回原音误差 5.96e-8，原始输入不变，306586 帧双声道精确保留。48 kHz 单声道和单帧静音也通过。

实际取消约 0.093 秒；权重使用 weights_only=True，恶意 pickle 检查点拒绝加载。CPU 的 1 秒样本推理约 3.05 秒、含启动约 6.88 秒。工作区 UI 预览在 1190×940 和 990×790 检查，字幕在 RVC 前，进度条是底部最后一个控件。较小窗口可滚动中部编辑区域。

人声分离沿用用户选择的独立 Python 环境，但优先使用当前新版自带的校验 UVR 源码与模型；已有旧 RVC 目录没有 UVR 时仍可工作。没有额外下载或安装依赖，也没有采集、播放或发送私人音频。转播验证使用合成/模拟设备数据；聊天软件最终接收质量仍需按实际虚拟音频路由确认。

编译后的 0.5.0 程序独立启动通过：20 个预设和真正 450→440 Hz 电音、选段收藏、简体字幕、底部进度条、字幕与 RVC 顺序均正确。自带 base 模型字幕识别 1.969 秒，真实 RVC+索引转换含首次启动 94.031 秒，人声分离含启动 5.531 秒。全部 Python、RVC 源码、HuBERT、RMVPE、ASR 和 HP2 来自新便携目录；仅个人音色模型/索引继续从原位置读取。较慢的首次 RVC 加载仍会显示流动进度，之后可复用已载入的模型。ZIP 生成时逐项校验 CRC，并提供 SHA-256 校验文件。

---

# 0.4.2 精简音效验证（2026-10-08）

原100个新增预设精简为12个特色预设，加上8个基础预设共20个；删去91个近似名称，新增怪兽音、贝利亚音、电音，优先显示。贝利亚是低沉金属反派风格 DSP，可另行叠加 RVC 模型。

最终完整回归598 passed、12 subtests passed，35.54秒。包含31项真正自动修音测试：8–192kHz基频吸附、450→440Hz、滑音变离散音符、谐波人声、反相立体声、噪声/静音透传和长片段块接缝。怪兽220→110Hz、贝利亚220→155.6Hz且有32Hz金属边带，在片段和实时处理均验证通过。

电音使用FFT NSDF检测单人基频并通过TD-PSOLA吸附最近的半音阶，跟踪范围55–1100Hz；气音、辅音和无稳定基频部分不强行修音。多人人声/伴奏/强噪声可能影响识别。每2秒块使用80ms上下文、16ms接缝淡化，避免整条录音产生大额工作缓冲。

深于-7半音的实时降调使用准确的高质量引擎，其他特色音效仍使用更快的原生音调处理。源代码12个实时处理器在RVC转换后的合成语音上全部通过，中位45.364ms、最大91.806ms（仅音效处理）。没有采集或播放实际麦克风声音。

旧预设91个名称显式映射到保留效果，避免旧收藏记录导致音频库加载中断；未知名称仍被拒绝。非基础回声预设的播放进度现在扣除相应尾音，保持字幕和选段时间映射。片段、字幕、录制、即时重放和原RVC流程均纳入完整回归。

实时移调/修音预设的窗口接缝改为8ms线性淡化，纯RVC与基础预设保留40ms。实际持续元音对比确认无大幅单采样跳变；315Hz输入怪兽音/电音前40ms与主体RMS比由0.634/0.800改善为0.951/0.952。贝利亚风格仍有其金属调制产生的音量起伏；不把算法音色的起伏误称为全部消除。接缝、引擎、取消相关81项回归通过。

最终已直接安装到本机安装目录，没有生成新压缩包。编译程序和实际安装程序均运行全部12个特色音效的片段/实时处理和20项UI选择，通过真实450→440Hz修音检查。实际安装版RVC模型+索引转换25.125秒（含加载），简体字幕识别1.937秒，推理环境全部指向当前安装目录。

最后的安装源码12个实时处理器全部通过：中位51.922ms、最大98.919ms，按各预设实际8/40ms淡化窗口测量；均使用RVC转换后的合成语音。测量只代表音效处理，不代表采集/模型/语音软件/网络端到端延迟。旧版备份在backups/before-curated-presets-20261008-230059。

---

# 0.4.1 本地安装验证（2026-10-08）

新增 100 种 Pedalboard 音效，保留原有 8 种，片段与实时麦克风均可搜索选择。完整回归 817 passed、12 subtests passed，49.71 秒。全部预设在不同采样率、立体声、实时长度、有限采样、源数据保护和峰值限制下验证通过。

本机安装目录中的最终安装程序实际运行全部100种预设通过；迁移后的模型和索引RVC转换通过（含加载22.484秒），简体字幕识别通过（2.75秒）。旧 RVC-N 已移入回收站，模型路径与推理环境均在当前安装目录中。

用RVC转换后的合成语音测试安装版全部100个实时音效处理器通过，中位58.182毫秒、最大160.023毫秒。此处只测音效处理，不代表麦克风、RVC模型推理、语音软件或网络的端到端延迟。未采集或播放真实音频。片段使用高质量离线升降调；新增预设实时使用更快的原生音调处理，自动补偿插件延迟。Resample缓冲尾部正确排空。

Windows 防护曾阻止读取 Armageddon_v2.3.zip，该文件未迁入；其余379个可读取旧资料文件逐个SHA256校验通过，没有绕过安全防护。

---
# Validation — SoundDeck 0.4.0

Validated on Windows 11 x64 / Python 3.12.14.

- 504 automated tests passed, plus 12 subtests, including the existing effects, subtitles, replay, hotkeys, library, FIR, cache and selection controls, and new RVC model metadata, isolated worker protocol, safe model loading, streaming cancellation, stale completion protection, separate live/clip workers and UI layout checks.
- UI tests check that the removed header button is absent, voice channel settings affect only sent clips, preview/export preserve stereo, settings persist, cached renders invalidate on parameter changes, and waveform reduction runs in a worker. New coverage exercises independent saved sound effects and rebased subtitles/markers, stable shortcut assignment and occupied-key handling, favorite/category changes without losing temporary effects, effect restoration, and global search navigation with stale-result cancellation.
- Soundboard tests exercise actual Qt mouse drag entry, model reordering and notifications, prevention of accidental playback on drop, and disabled reordering while filtering categories. Hotkey tests use synthetic native API responses to check hold release, duplicate/occupied keys, failed rebind preservation, and lifecycle cleanup. Playback loading/render completion is canceled if a hold key is released before playback starts.
- Replay tests check 10/30/60-second snapshots, marker expiry, bounded storage, and a single frozen snapshot of audio and marker offsets. Library tests verify old index migration, strict metadata validation, effect persistence, subtitle cropping, and fast full-library search.
- Selection-end tests check left/Shift-left/right clicks, window-only Alt+], invalid and exactly 20 ms selections, current playback and frozen stopped positions, reverse/loop playback, and echo-tail mapping to the original audio timeline. The moved "收藏选段" button is fully visible at 990×790 without scrolling, and unavailable controls are disabled before audio loads.
- Windows native hotkey registration/message dispatch was exercised in the program's own process.
- The built Windows executable was started independently from the development environment. It loaded Qt, enumerated WASAPI outputs, loaded synthetic audio, selected an audio region using a subtitle, and processed audio effects.
- The built executable also transcribed a 6.952-second synthetic Chinese voice sample using the bundled multilingual base model, CPU int8, with network download unnecessary. It returned two timed subtitles. Recognition included one character error; timestamps and content were usable for locating the segments.
- Packaged startup also validates OpenCC's shipped dictionary data and repeated-render cache reuse, saving a favorite clip with the new temple echo preset and reloading its metadata, global subtitle search, and DSP including a complete echo tail.

## Audio quality and performance measurements

All measurements used synthetic audio on this machine. They measure the specified processing step, not end-to-end playback latency or audio received by another app.

| Check | Result |
| --- | --- |
| Microphone 44.1 → 48 kHz, sine levels at 1/5/10/15 kHz | FIR amplitude error below 0.001 dB; the previous linear interpolation attenuated 15 kHz by about 3.44 dB |
| 48 → 16 kHz, input 10 kHz alias rejection | About 89.42 dB |
| Arbitrary microphone packet boundaries versus one continuous stream | Identical samples including the flushed tail |
| 1 second stereo microphone resampling 44.1 → 48 kHz | Median 22.55 ms of worker CPU wall time; FIR delay about 0.36 ms and retained history 32 frames |
| 8 seconds stereo at 48 kHz, +5 semitones / 1.2× speed | Reprocessing median 1167 ms; first cache render 1356 ms; cache lookup median 0.0012 ms |
| 60 seconds stereo waveform, 1100 display bins | Reduction median 77.0 → 4.5 ms; all new bins match their exact reference peaks |
| 120 seconds stereo waveform scratch/intermediate storage | Previous analytical estimate 65.9 MiB; new scratch at most 8 MiB, excluding input and the small envelope |
| 60 seconds stereo loudness analysis, 48 kHz | Median 45.81 ms; temporary allocations about 2.97 MiB, excluding input |
| Search 50,000 synthetic normalized subtitle cues | Median 9.2–9.6 ms versus about 1.1 seconds with repeated cue conversion; same matches. Measures search only, excluding UI snapshot/table updates |
| Temple echo on 60 seconds stereo, 48 kHz | Hall/reflection stage 142.5 ms; output 62.4 seconds / 22.85 MiB; Python allocation peak 23.86 MiB, excluding source and native allocations. Full first render including high-quality pitch shift about 7.04 seconds |

First-time effects processing still uses the same high-quality DSP. Cache entries are limited to 64 MiB / 4 items; changes to selected samples or effect settings require rendering again. No speedup of voice-app encoding, device startup or network transmission is claimed.

The persistent linked-channel limiter preserves quiet input, bounds overloaded output at 0.98 and recovers smoothly. Engine tests exercise overload, release and phase-cancelled stereo handling.

Optional loudness matching uses gated weighted RMS, not standardized LUFS. It applies a fixed linked-channel gain after effects and before manual gain, with a 12 dB boost limit, a noise gate, and peak headroom. Tests cover quiet/noisy/short/silent clips, stereo phase relationships, dynamics preservation, and the order of effects, normalization and manual gain.

Temple echo keeps a dominant direct voice, lowers pitch by two semitones, adds four discrete reflections and a stateful hall reverb, and fades the final 400 ms of its 2.4-second tail. Synthetic tests verify direct-voice correlation, pitch, echoes and late decay, silent/tiny inputs, mono/stereo at 8–192 kHz, bounded peaks, unchanged inputs, pre-allocation tail budgeting, and independence from DSP chunk boundaries. The ordinary echo retains its original behavior.

Test commands: `python -m pytest tests -q`; `SoundDeck.exe --smoke-test report.json --asr synthetic-sample.wav`.

Device/capture tests after enumeration use synthetic or mocked data. No private microphone speech was needed for validation. Real voice-app behavior depends on that app's selected input device and audio processing settings.

## RVC validation

New independent runtime: official CPython 3.12.10 embedded, Torch 2.7.1+cu118, NumPy 1.26.4 and Transformers 4.49.0. Actual CUDA computation succeeds on RTX 3060 Laptop 6 GB. The runtime also passes with only Windows/System32 in PATH and invalid external PYTHONHOME/PYTHONPATH; prefix and base_prefix both resolve to its own folder.

Actual inference uses a 6.952-second synthesized Chinese sample and an external v2/F0/40 kHz voice model. Plain conversion, optional FAISS retrieval, pitch change, silence, long segmented audio and 0.64-second windows produce finite nonzero speech, bounded peaks and sample-exact durations. Voice models remain external; no microphone or speaker devices are used in these checks.

| RVC check on this machine | Result |
| --- | --- |
| Foundation model start / voice model load | About 9.83 s / 0.50 s |
| First 6.952-second conversion including CUDA warmup | 2.20 s |
| Subsequent 6.952-second conversions | 0.141–0.265 s |
| 0.64-second model windows, 12 iterations | Median 47 ms; maximum 63 ms |
| 13.9-second segmented conversion | 2.42 s, exact duration |
| Paced full software stream, RVC, 48 kHz stereo | 12 hops, 115200 frames, active, zero dropped hops; processing median 59 ms / max 78 ms |
| Paced RVC plus temple echo | 12 hops, 115200 frames, active, zero dropped hops; processing median 196.5 ms / max 212 ms |

Live processing uses 240 ms initial lookahead/buffering plus inference, so the measured software stages suggest roughly 300 ms for RVC alone and 440 ms with temple echo. These estimates exclude device, virtual cable, chat app and network buffering. The combined temple preset approaches the 200 ms hop budget on this machine; use a lighter preset if the interface reports dropped audio. Live model preparation warms a discarded synthetic tone before opening capture.

Both live modes also pass a longer 12-second / 60-hop check with exactly 576000 delivered frames, active status and no dropped hops. The RVC-only processing median was 65 ms; the temple combination median was 200 ms, with a temporary queue delay peaking at 297 ms and then recovering. The independently built executable passes offline ASR and true RVC conversion; its first cold RVC startup/conversion took 85.594 seconds. This first initialization cost differs from steady-state inference.

Lifecycle tests include cancellation of blocked pipe writes, cancel ownership when another request is active, safe rejection of custom pickle objects, detached pending cache renders during replay, and silence on conversion failure. No fallback to unconverted live speech is performed after an RVC failure. Complete training checkpoints with custom classes require exporting standard inference weights.

The 11 supplied voice files were checked individually: 10 standard inference models convert successfully (v1/v2, 40/48 kHz and six optional indices). The one remaining file, a training checkpoint, is intentionally rejected because it contains a custom Python object. Large multi-speaker exports are validated in full, then only speaker 0 is retained for this single-speaker interface. Nonfinite unused rows are still rejected. The frozen repeat startup/conversion passed with exit code 0 in 16.672 seconds. Synthesized source/converted ASR text similarity was 87.5%; this is an intelligibility check, not a listening-quality score.
