"""Local speech recognition and SRT handling, independent of the desktop UI."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
import re
import threading
import time
from typing import Callable, Iterable


@dataclass(frozen=True)
class Subtitle:
    start: float
    end: float
    text: str

    def __post_init__(self) -> None:
        try:
            start, end = float(self.start), float(self.end)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("字幕时间必须是有效数字。") from exc
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            raise ValueError("字幕开始时间必须非负，结束时间必须晚于开始时间。")
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("字幕内容不能为空。")
        text = _normalize_text(self.text)
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        object.__setattr__(self, "text", text)


class TranscriptionError(RuntimeError):
    """A recoverable error suitable for displaying in the desktop UI."""


class TranscriptionCancelled(TranscriptionError):
    """The caller requested cooperative cancellation."""


@lru_cache(maxsize=1)
def _simplified_converter():
    """Load the local character/phrase dictionaries once for all subtitle paths."""
    try:
        from opencc import OpenCC
        return OpenCC("t2s")
    except (ImportError, OSError, ValueError) as exc:
        raise TranscriptionError(
            "简体转换组件尚未安装或无法加载，请重新安装完整应用后重试。"
        ) from exc


def _normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    try:
        return _simplified_converter().convert(text)
    except (OSError, ValueError) as exc:
        raise TranscriptionError(
            "简体转换组件无法读取转换词典，请重新安装完整应用后重试。"
        ) from exc


SUPPORTED_MODELS = ("tiny", "base", "small")
_TIMESTAMP = r"(?P<{prefix}h>\d{{2,}}):(?P<{prefix}m>[0-5]\d):(?P<{prefix}s>[0-5]\d)[,.](?P<{prefix}ms>\d{{3}})"
_TIMELINE = re.compile(
    r"^\s*" + _TIMESTAMP.format(prefix="a") + r"\s*-->\s*"
    + _TIMESTAMP.format(prefix="b") + r"\s*$"
)


def _seconds(match: re.Match[str], prefix: str) -> float:
    total_ms = (
        int(match[prefix + "h"]) * 3_600_000
        + int(match[prefix + "m"]) * 60_000
        + int(match[prefix + "s"]) * 1_000
        + int(match[prefix + "ms"])
    )
    return total_ms / 1_000


def import_srt(path: Path) -> list[Subtitle]:
    """Read UTF-8 (including BOM) or GB18030 SRT and validate every cue.

    Overlapping cues are legal. Cue numbers need not be consecutive, but each
    block must contain a positive cue number, one valid timeline and text.
    """
    raw = Path(path).read_bytes()
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            content = raw.decode("gb18030")
        except UnicodeDecodeError as exc:
            raise ValueError("无法读取字幕编码，请保存为 UTF-8 或 GB18030。") from exc
    content = content.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not content:
        return []
    cues: list[Subtitle] = []
    for block_index, block in enumerate(re.split(r"\n(?:[ \t]*\n)+", content), 1):
        lines = block.split("\n")
        if len(lines) < 3 or not re.fullmatch(r"[0-9]+", lines[0].strip()):
            raise ValueError(f"第 {block_index} 段字幕格式错误：应包含序号、时间和内容。")
        if int(lines[0].strip()) < 1:
            raise ValueError(f"第 {block_index} 段字幕序号必须大于零。")
        timeline = _TIMELINE.fullmatch(lines[1])
        if timeline is None:
            raise ValueError(f"第 {block_index} 段字幕时间格式错误，应为 00:00:00,000 --> 00:00:01,000。")
        try:
            cues.append(Subtitle(_seconds(timeline, "a"), _seconds(timeline, "b"), "\n".join(lines[2:])))
        except ValueError as exc:
            raise ValueError(f"第 {block_index} 段字幕无效：{exc}") from exc
    return cues


def _srt_time(milliseconds: int) -> str:
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, ms = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{ms:03d}"


def export_srt(path: Path, subtitles: Iterable[Subtitle]) -> None:
    """Write a canonical UTF-8 SRT, retaining multiline cue text."""
    blocks: list[str] = []
    for index, cue in enumerate(subtitles, 1):
        cue = Subtitle(cue.start, cue.end, cue.text)
        if re.search(r"\n[ \t]*\n", cue.text):
            raise ValueError(f"第 {index} 段字幕含有空行，请移除空行后导出。")
        start_ms = round(cue.start * 1_000)
        # A valid sub-millisecond segment must still have positive SRT duration.
        end_ms = max(start_ms + 1, round(cue.end * 1_000))
        blocks.append(f"{index}\n{_srt_time(start_ms)} --> {_srt_time(end_ms)}\n{cue.text}")
    Path(path).write_text("\n\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")


def select_range(subtitles: Iterable[Subtitle]) -> tuple[float, float]:
    """Return the span of selected cues, including any gaps between them."""
    selected = list(subtitles)
    if not selected:
        raise ValueError("请先选择至少一条字幕。")
    return min(cue.start for cue in selected), max(cue.end for cue in selected)


def transcribe(
    path: Path,
    model_name: str = "base",
    cache_dir: Path | None = None,
    progress: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
    model_path: Path | None = None,
) -> list[Subtitle]:
    """Recognize multilingual speech locally with CPU int8 faster-whisper.

    ``progress`` receives percentages from 0 to 100 on the calling thread;
    intermediate updates occur at most once a second. First use may download
    the selected model. Cancellation is checked before/after model loading and
    each segment; an active native inference or download finishes first.
    """
    path = Path(path)
    if model_name not in SUPPORTED_MODELS:
        raise ValueError("字幕模型仅支持 tiny、base 和 small。")
    if not path.is_file():
        raise TranscriptionError("找不到要识别的音频文件。")

    def check_cancelled() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise TranscriptionCancelled("字幕识别已取消。")

    check_cancelled()
    try:
        from faster_whisper import WhisperModel
    except (ImportError, OSError) as exc:
        raise TranscriptionError("字幕组件尚未安装或无法加载，请安装应用的字幕依赖后重试。") from exc

    last_update = -math.inf
    last_percent = 0.0

    def report(percent: float, message: str, *, force: bool = False) -> None:
        nonlocal last_update, last_percent
        now = time.monotonic()
        if progress is not None and (force or now - last_update >= 1.0):
            last_percent = max(last_percent, max(0.0, min(100.0, percent)))
            progress(last_percent, message)
            last_update = now

    message = f"正在加载本地 {model_name} 字幕模型，请稍候。" if model_path is not None else f"正在加载 {model_name} 字幕模型；首次使用会下载模型，请稍候。"
    report(0.0, message, force=True)
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        model = WhisperModel(
            str(model_path) if model_path is not None else model_name,
            device="cpu",
            compute_type="int8",
            download_root=str(cache_dir) if cache_dir is not None else None,
        )
    except Exception as exc:
        check_cancelled()
        raise TranscriptionError("字幕模型加载失败。首次使用需要联网下载；请检查网络和模型缓存后重试。") from exc

    segments = None
    try:
        check_cancelled()
        report(0.0, "正在识别语音，自动判断语言。")
        segments, info = model.transcribe(
            str(path), language=None, beam_size=3, vad_filter=True,
        )
        duration = float(getattr(info, "duration", 0.0) or 0.0)
        if not math.isfinite(duration) or duration <= 0:
            duration = 0.0
        result: list[Subtitle] = []
        for segment in segments:
            check_cancelled()
            text = segment.text.strip()
            start, end = float(segment.start), float(segment.end)
            if text and end > start:
                result.append(Subtitle(start, end, text))
            percentage = min(99.0, end / duration * 100.0) if duration else 0.0
            report(percentage, f"正在识别语音，已提取 {len(result)} 条字幕。")
        check_cancelled()
        report(100.0, f"字幕识别完成，共 {len(result)} 条。", force=True)
        return result
    except TranscriptionError:
        raise
    except Exception as exc:
        raise TranscriptionError("字幕识别失败，请确认音频可播放并重新尝试。") from exc
    finally:
        if segments is not None:
            close = getattr(segments, "close", None)
            if close is not None:
                close()
        # Do not retain a large model after the background job finishes.
        del model
