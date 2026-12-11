import json
from pathlib import Path

import pytest

from sounddeck.storage import Clip, Library
from sounddeck.subtitles import TranscriptionError
from unittest.mock import patch


def test_saved_metadata_and_subtitles_survive_restart(tmp_path):
    library = Library(tmp_path)
    path = library.new_path()
    path.write_bytes(b"audio placeholder")
    clip = library.add(path, "中文录音", 48000, 48000)
    clip.subtitles = [{"start": 0.2, "end": 0.8, "text": "定位"}]
    library.save()
    restored = Library(tmp_path)
    assert restored.clips[0].subtitles == clip.subtitles
    assert restored.path(restored.clips[0]) == path.resolve()


def test_clip_normalizes_cached_subtitle_text_only():
    clip = Clip(
        id="cached", name="錄音名稱不變", file="cached.wav", duration=5, sample_rate=48000,
        subtitles=[{"start": 1.125, "end": 3.875, "text": "聲音已錄製。English 123"}],
    )
    assert clip.subtitles == [{"start": 1.125, "end": 3.875, "text": "声音已录制。English 123"}]
    assert clip.name == "錄音名稱不變"
    assert (clip.id, clip.file, clip.duration, clip.sample_rate) == ("cached", "cached.wav", 5, 48000)


def test_legacy_library_subtitles_load_and_persist_as_simplified_without_recognition(tmp_path):
    sounds = tmp_path / "sounds"
    sounds.mkdir()
    audio = sounds / "cached.wav"
    audio.write_bytes(b"existing audio unchanged")
    settings = {"model": "base", "selected_device": "English 123", "note": "保留繁體設定"}
    metadata = {
        "id": "legacy", "name": "繁體錄音名稱", "file": "cached.wav", "duration": 5.5,
        "sample_rate": 48000,
    }
    index = tmp_path / "library.json"
    index.write_text(json.dumps({
        "version": 1, "settings": settings,
        "clips": [{**metadata, "subtitles": [
            {"start": 0.125, "end": 2.75, "text": "這段聲音\nEnglish 123"},
            {"start": 3.25, "end": 5.25, "text": "第二條字幕"},
        ]}],
    }, ensure_ascii=False), encoding="utf-8")
    # Loading old cues must not initialize or download a recognition model.
    with patch("sounddeck.subtitles.transcribe", side_effect=AssertionError("must not recognize again")):
        library = Library(tmp_path)
        assert not library.warning
        assert library.clips[0].subtitles == [
            {"start": 0.125, "end": 2.75, "text": "这段声音\nEnglish 123"},
            {"start": 3.25, "end": 5.25, "text": "第二条字幕"},
        ]
        library.save()
        restored = Library(tmp_path)
    payload = json.loads(index.read_text(encoding="utf-8"))
    assert payload["settings"] == settings == restored.settings
    assert {key: payload["clips"][0][key] for key in metadata} == metadata
    assert payload["clips"][0]["subtitles"] == restored.clips[0].subtitles
    assert audio.read_bytes() == b"existing audio unchanged"


def test_missing_simplification_component_does_not_silently_load_traditional_subtitles(tmp_path):
    from sounddeck.subtitles import _simplified_converter
    (tmp_path / "sounds").mkdir()
    (tmp_path / "sounds" / "cached.wav").write_bytes(b"audio")
    index = tmp_path / "library.json"
    original = json.dumps({"clips": [{
        "id": "legacy", "name": "cached", "file": "cached.wav", "duration": 2,
        "sample_rate": 48000, "subtitles": [{"start": 0, "end": 1, "text": "繁體"}],
    }]}, ensure_ascii=False)
    index.write_text(original, encoding="utf-8")
    _simplified_converter.cache_clear()
    try:
        with patch.dict("sys.modules", {"opencc": None}):
            with pytest.raises(TranscriptionError, match="简体转换组件"):
                Library(tmp_path)
    finally:
        _simplified_converter.cache_clear()
    assert index.read_text(encoding="utf-8") == original


@pytest.mark.parametrize("payload", [[], {"clips": "bad"}, {"clips": [{"id": "x", "name": "a", "file": "a.wav", "duration": None, "sample_rate": 48000}]}])
def test_corrupted_index_is_backed_up_and_does_not_crash(tmp_path, payload):
    index = tmp_path / "library.json"
    index.write_text(json.dumps(payload), encoding="utf8")
    library = Library(tmp_path)
    assert library.warning
    assert next(tmp_path.glob("library-recovery-*.json")).read_text(encoding="utf8") == index.read_text(encoding="utf8")


@pytest.mark.parametrize("changes", [{"duration": float("nan")}, {"sample_rate": None}, {"subtitles": "bad"}, {"subtitles": [{"start": 3, "end": 2, "text": "bad"}]}, {"file": "../private.wav"}])
def test_invalid_metadata_rejected(changes):
    values = dict(id="id", name="test", file="a.wav", duration=1, sample_rate=48000)
    values.update(changes)
    with pytest.raises((ValueError, TypeError)):
        Clip(**values)
