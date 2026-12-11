"""Small, atomic on-disk audio library. Audio files always stay local."""
from __future__ import annotations

import json
import os
import uuid
import math
import shutil
from datetime import datetime
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable


def _number(value: Any, label: str, low: float, high: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label}必须是有限数字。")
    try:
        number = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{label}必须是有限数字。") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label}必须是有限数字。")
    if number < low or high is not None and number > high:
        raise ValueError(f"{label}超出了允许范围。")
    return number


def _effect_metadata(settings: Any) -> dict[str, Any]:
    if not isinstance(settings, dict):
        raise ValueError("音效设置必须是对象。")
    if not settings:
        return {}
    from .effects import PRESETS
    from .preset_catalog import resolve_preset_name
    numeric_ranges = {"semitones": (-24.0, 24.0), "speed": (0.5, 2.0), "gain_db": (-60.0, 18.0)}
    allowed = set(numeric_ranges) | {"reverse", "preset", "normalize"}
    if settings.keys() - allowed:
        raise ValueError("音效设置包含未知参数。")
    validated = dict(settings)
    if "preset" in validated:
        validated["preset"] = resolve_preset_name(validated["preset"])
    for name in ("reverse", "normalize"):
        if name in validated and not isinstance(validated[name], bool):
            raise ValueError("音效开关必须是布尔值。")
    if "preset" in validated and (not isinstance(validated["preset"], str) or validated["preset"] not in PRESETS):
        raise ValueError("未知变音预设。")
    for name, bounds in numeric_ranges.items():
        if name in validated:
            validated[name] = _number(validated[name], "音效参数", *bounds)
    return validated


@dataclass(frozen=True)
class SubtitleMatch:
    clip_id: str
    clip_name: str
    start: float
    end: float
    text: str


def search_subtitle_rows(
    snapshot: Iterable[tuple[str, str, Iterable[dict[str, Any]]]], query: str, limit: int = 200,
    *, normalized: bool = False,
) -> list[SubtitleMatch]:
    """Search existing cues; normalized Clip snapshots bypass repeated conversion."""
    from .subtitles import Subtitle, _normalize_text
    if not isinstance(query, str) or len(query) > 2048:
        raise ValueError("字幕搜索内容必须是最多 2048 字的文字。")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("字幕搜索结果数量必须是非负整数。")
    limit = min(limit, 200)
    if not limit or not query.strip():
        return []
    needle = _normalize_text(query).casefold()
    matches: list[SubtitleMatch] = []
    for clip_id, clip_name, entries in snapshot:
        for entry in entries:
            if normalized:
                # Clip has already validated times and converted text to
                # simplified Chinese while loading/saving its metadata.
                text = entry["text"]
                if needle not in text.casefold():
                    continue
                start, end = float(entry["start"]), float(entry["end"])
            else:
                cue = Subtitle(**entry)
                text, start, end = cue.text, cue.start, cue.end
                if needle not in text.casefold():
                    continue
            matches.append(SubtitleMatch(clip_id, clip_name, start, end, text))
            if len(matches) >= limit:
                return matches
    return matches


def crop_subtitles(entries: Iterable[dict[str, Any]], start: float, end: float) -> list[dict[str, Any]]:
    """Intersect source cues with a saved selection and rebase them to zero."""
    from .subtitles import Subtitle
    start = _number(start, "选段开始时间", 0.0)
    end = _number(end, "选段结束时间", 0.0)
    if end <= start:
        raise ValueError("选段结束时间必须晚于开始时间。")
    result = []
    for entry in entries:
        cue = Subtitle(**entry)
        first, last = max(cue.start, start), min(cue.end, end)
        if last > first:
            result.append(asdict(Subtitle(first - start, last - start, cue.text)))
    return result


@dataclass
class Clip:
    id: str
    name: str
    file: str
    duration: float
    sample_rate: int
    subtitles: list[dict[str, Any]] = field(default_factory=list)
    favorite: bool = False
    category: str = ""
    shortcut: str = ""
    hold: bool = False
    board_order: int = 0
    effects: dict[str, Any] = field(default_factory=dict)
    markers: list[float] = field(default_factory=list)
    source_clip_id: str = ""
    source_start: float = 0.0
    rvc: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        from .subtitles import Subtitle
        if not all(isinstance(value, str) and value.strip() for value in (self.id, self.name, self.file)):
            raise ValueError("音频库记录缺少有效名称或文件名。")
        if len(self.name) > 1024 or Path(self.file).name != self.file:
            raise ValueError("音频库文件名无效。")
        if not isinstance(self.duration, (int, float)) or not math.isfinite(self.duration) or self.duration <= 0:
            raise ValueError("音频库时长无效。")
        if not isinstance(self.sample_rate, int) or not 8000 <= self.sample_rate <= 384000:
            raise ValueError("音频库采样率无效。")
        if not isinstance(self.subtitles, list):
            raise ValueError("音频库字幕格式无效。")
        self.subtitles = [asdict(Subtitle(**entry)) for entry in self.subtitles]
        if not isinstance(self.favorite, bool) or not isinstance(self.hold, bool):
            raise ValueError("收藏和按住播放开关必须是布尔值。")
        for value, label, maximum in ((self.category, "音效分类", 80),
                                      (self.shortcut, "音效快捷键", 80),
                                      (self.source_clip_id, "来源音频编号", 1024)):
            if not isinstance(value, str) or len(value) > maximum:
                raise ValueError(f"{label}文字无效或过长。")
        if isinstance(self.board_order, bool) or not isinstance(self.board_order, int) or self.board_order < 0:
            raise ValueError("音效排列位置必须是非负整数。")
        self.effects = _effect_metadata(self.effects)
        from .rvc_models import RvcSettings
        # External models may have moved; validate metadata without opening them.
        validated_rvc = RvcSettings.from_dict(self.rvc)
        self.rvc = validated_rvc.to_dict() if self.rvc else {}
        if not isinstance(self.markers, list) or len(self.markers) > 100:
            raise ValueError("音频标记必须是最多 100 项的列表。")
        self.markers = sorted({_number(marker, "音频标记时间", 0.0, self.duration)
                               for marker in self.markers})
        self.source_start = _number(self.source_start, "来源选段开始时间", 0.0)


class Library:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.sounds = self.root / "sounds"
        self.sounds.mkdir(parents=True, exist_ok=True)
        self.index = self.root / "library.json"
        self.clips: list[Clip] = []
        self.settings: dict[str, Any] = {}
        self.warning = ""
        if self.index.exists():
            try:
                payload = json.loads(self.index.read_text(encoding="utf-8"))
                if not isinstance(payload, dict) or not isinstance(payload.get("clips", []), list):
                    raise ValueError("音频库索引格式无效。")
                self.settings = payload.get("settings", {})
                if not isinstance(self.settings, dict):
                    raise ValueError("settings must be an object")
                for item in payload.get("clips", []):
                    clip = Clip(**item)
                    if self.path(clip).is_file():
                        self.clips.append(clip)
            except (ValueError, TypeError, OSError, KeyError) as exc:
                self.warning = f"音频库索引无法读取，原始音频保留在：{self.sounds}\n{exc}"
                backup = self.root / f"library-recovery-{datetime.now():%Y%m%d-%H%M%S}.json"
                try:
                    shutil.copy2(self.index, backup)
                except OSError:
                    pass

    def path(self, clip: Clip) -> Path:
        path = (self.sounds / clip.file).resolve()
        if path.parent != self.sounds.resolve():
            raise ValueError("音频路径必须位于本地音频库内。")
        return path

    def new_path(self) -> Path:
        return self.sounds / f"{uuid.uuid4().hex}.wav"

    def add(self, path: Path, name: str, frames: int, rate: int, **metadata: Any) -> Clip:
        if path.resolve().parent != self.sounds.resolve():
            raise ValueError("先将音频保存到本地音频库。")
        allowed = {"subtitles", "favorite", "category", "shortcut", "hold", "board_order", "effects",
                   "markers", "source_clip_id", "source_start", "rvc"}
        if metadata.keys() - allowed:
            raise ValueError("音频库记录包含未知信息。")
        clip = Clip(uuid.uuid4().hex, name, path.name, frames / rate, rate, **metadata)
        self.clips.append(clip)
        self.save()
        return clip

    def save(self) -> None:
        payload = {"version": 3, "settings": self.settings, "clips": [asdict(c) for c in self.clips]}
        tmp = self.index.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.index)

    def search_subtitles(self, query: str, limit: int = 200) -> list[SubtitleMatch]:
        return search_subtitle_rows(
            [(clip.id, clip.name, tuple(clip.subtitles)) for clip in self.clips], query, limit,
            normalized=True,
        )

    def remove(self, clip: Clip) -> None:
        # The UI requires a concrete confirmation before removing a saved clip.
        self.clips.remove(clip)
        self.save()
        self.path(clip).unlink(missing_ok=True)
