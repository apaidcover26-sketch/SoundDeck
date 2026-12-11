"""Library metadata/search/selection tests, without opening or recognizing audio."""

from dataclasses import FrozenInstanceError, asdict
import json
from unittest.mock import patch

import pytest

from sounddeck.storage import Clip, Library, SubtitleMatch, crop_subtitles, search_subtitle_rows


def make_clip(**metadata):
    return Clip("clip-id", "原始錄音名稱", "audio.wav", 10.0, 48000, **metadata)


def test_legacy_six_position_fields_and_new_defaults_remain_compatible():
    cues = [{"start": 0.5, "end": 2.0, "text": "原來的字幕"}]
    clip = Clip("legacy", "中文录音", "legacy.wav", 5, 48000, cues)
    assert clip.subtitles == [{"start": 0.5, "end": 2.0, "text": "原来的字幕"}]
    assert not clip.favorite and not clip.hold
    assert clip.category == clip.shortcut == clip.source_clip_id == ""
    assert clip.effects == {} and clip.markers == []
    assert clip.board_order == 0 and clip.source_start == 0.0
    other = make_clip()
    clip.effects["reverse"] = True
    clip.markers.append(1.0)
    assert other.effects == {} and other.markers == []


def test_all_new_metadata_survives_atomic_save_and_reload(tmp_path):
    library = Library(tmp_path)
    library.settings = {"voice_mode": "mono", "custom_setting": {"preserved": True}}
    path = library.new_path()
    path.write_bytes(b"synthetic audio placeholder")
    metadata = {
        "subtitles": [{"start": 0, "end": 3, "text": "選中的聲音"}],
        "favorite": True, "category": "游戏", "shortcut": "Ctrl+Alt+J", "hold": True,
        "board_order": 5,
        "effects": {"reverse": True, "semitones": -3, "speed": 1.25,
                    "preset": "机器人", "gain_db": -2, "normalize": True},
        "markers": [10, 1.5, 0, 1.5], "source_clip_id": "original-id", "source_start": 40.125,
    }
    with patch("sounddeck.effects.process_audio", side_effect=AssertionError("metadata must not process audio")):
        clip = library.add(path, "收藏的字幕", 480000, 48000, **metadata)
        restored = Library(tmp_path)
    payload = json.loads(library.index.read_text(encoding="utf-8"))
    assert payload["version"] == 3
    assert restored.settings == library.settings
    assert asdict(restored.clips[0]) == asdict(clip)
    assert clip.markers == [0.0, 1.5, 10.0]
    assert clip.subtitles[0]["text"] == "选中的声音"
    assert path.read_bytes() == b"synthetic audio placeholder"
    # Normalization/copying metadata never mutates the source dictionaries.
    assert metadata["markers"] == [10, 1.5, 0, 1.5]
    assert metadata["subtitles"][0]["text"] == "選中的聲音"


def test_version_one_library_upgrade_preserves_settings_and_original_audio(tmp_path):
    sounds = tmp_path / "sounds"
    sounds.mkdir()
    audio = sounds / "old.wav"
    audio.write_bytes(b"original unchanged audio")
    settings = {"output_id": 4, "capture_name": "舊的設定", "voice_mode": "stereo"}
    original = {"id": "old-id", "name": "舊名稱", "file": "old.wav", "duration": 8,
                "sample_rate": 48000,
                "subtitles": [{"start": 1.125, "end": 3.75, "text": "已存的聲音"}]}
    (tmp_path / "library.json").write_text(json.dumps({
        "version": 1, "settings": settings, "clips": [original],
    }, ensure_ascii=False), encoding="utf-8")
    with patch("sounddeck.subtitles.transcribe", side_effect=AssertionError("must not recognize")):
        library = Library(tmp_path)
        assert not library.warning
        assert len(library.clips) == 1
        assert library.clips[0].name == "舊名稱"
        library.save()
        restored = Library(tmp_path)
    assert restored.settings == settings
    assert restored.clips[0].subtitles == [{"start": 1.125, "end": 3.75, "text": "已存的声音"}]
    assert (restored.clips[0].id, restored.clips[0].file, restored.clips[0].duration,
            restored.clips[0].sample_rate) == ("old-id", "old.wav", 8, 48000)
    assert audio.read_bytes() == b"original unchanged audio"


@pytest.mark.parametrize("metadata", [
    {"favorite": 1}, {"hold": "yes"}, {"category": None}, {"category": "a" * 81},
    {"shortcut": ["F1"]}, {"shortcut": "a" * 81}, {"source_clip_id": 1},
    {"source_clip_id": "a" * 1025}, {"board_order": True}, {"board_order": -1},
    {"board_order": 1.5}, {"effects": []}, {"effects": {"unknown": True}},
    {"effects": {"reverse": "true"}}, {"effects": {"normalize": 1}},
    {"effects": {"preset": "unknown"}}, {"effects": {"preset": []}},
    {"effects": {"semitones": 25}}, {"effects": {"semitones": -25}},
    {"effects": {"speed": 0.49}}, {"effects": {"speed": 2.01}},
    {"effects": {"gain_db": -61}}, {"effects": {"gain_db": 19}},
    {"effects": {"gain_db": float("inf")}}, {"effects": {"gain_db": True}},
    {"effects": {"speed": "1.0"}}, {"effects": {"semitones": float("nan")}},
    {"markers": (1.0,)}, {"markers": [0] * 101}, {"markers": [-0.001]},
    {"markers": [10.001]}, {"markers": [float("nan")]}, {"markers": [True]},
    {"source_start": -1}, {"source_start": float("inf")}, {"source_start": "0"},
])
def test_invalid_feature_metadata_is_rejected(metadata):
    with pytest.raises(ValueError):
        make_clip(**metadata)


@pytest.mark.parametrize("effects", [
    {"reverse": False, "normalize": True}, {"preset": "广播"},
    {"semitones": -24, "speed": 0.5, "gain_db": -60},
    {"semitones": 24, "speed": 2, "gain_db": 18},
])
def test_valid_effect_settings_can_be_partial_without_audio_processing(effects):
    with patch("sounddeck.effects.process_audio", side_effect=AssertionError("must not process")):
        assert make_clip(effects=effects).effects == effects


def test_library_add_rejects_unknown_metadata_before_mutating_index(tmp_path):
    library = Library(tmp_path)
    path = library.new_path()
    path.write_bytes(b"synthetic")
    with pytest.raises(ValueError, match="未知信息"):
        library.add(path, "test", 48000, 48000, typo=True)
    assert not library.clips and not library.index.exists()
    assert path.read_bytes() == b"synthetic"


def test_search_finds_simplified_traditional_and_casefolded_existing_cues():
    snapshot = [
        ("first", "繁體名稱", ({"start": 1.25, "end": 3.5, "text": "我真服了這個聲音 English"},)),
        ("second", "第二条", ({"start": 8, "end": 9, "text": "另一个声音 ENGLISH"},)),
    ]
    with patch("sounddeck.subtitles.transcribe", side_effect=AssertionError("must not recognize")):
        simplified = search_subtitle_rows(snapshot, "声音")
        traditional = search_subtitle_rows(snapshot, "聲音")
        english = search_subtitle_rows(snapshot, "english")
    assert simplified == traditional == english
    assert simplified == [
        SubtitleMatch("first", "繁體名稱", 1.25, 3.5, "我真服了这个声音 English"),
        SubtitleMatch("second", "第二条", 8.0, 9.0, "另一个声音 ENGLISH"),
    ]
    assert search_subtitle_rows(snapshot, "服了这个") == simplified[:1]
    assert snapshot[0][2][0]["text"] == "我真服了這個聲音 English"
    with pytest.raises(FrozenInstanceError):
        simplified[0].start = 0


def test_subtitle_search_is_bounded_and_empty_queries_need_no_recognition():
    snapshot = [("clip", "test", tuple({"start": i, "end": i + 1, "text": "匹配"}
                                       for i in range(250)))]
    assert len(search_subtitle_rows(snapshot, "匹配")) == 200
    assert len(search_subtitle_rows(snapshot, "匹配", 1000)) == 200
    assert len(search_subtitle_rows(snapshot, "匹配", 3)) == 3
    with patch("sounddeck.subtitles._normalize_text", side_effect=AssertionError("empty query")):
        assert search_subtitle_rows(snapshot, " \n ") == []
        assert search_subtitle_rows(snapshot, "匹配", 0) == []
    assert search_subtitle_rows(snapshot, "不存在") == []


@pytest.mark.parametrize("query", ["声音", "聲音", "english", "没有匹配"])
def test_normalized_search_matches_default_for_validated_clip_snapshot(query):
    clips = [make_clip(subtitles=[
        {"start": 1, "end": 2, "text": "這個聲音 English"},
        {"start": 2, "end": 3, "text": "另一个声音"},
    ])]
    snapshot = [(clip.id, clip.name, tuple(clip.subtitles)) for clip in clips]
    expected = search_subtitle_rows(snapshot, query)
    assert search_subtitle_rows(snapshot, query, normalized=True) == expected


def test_normalized_search_converts_query_only_and_skips_per_row_validation():
    snapshot = [("clip", "test", tuple({"start": i, "end": i + 1,
                                        "text": "已经简体的声音 English"}
                                       for i in range(1000)))]
    from sounddeck.subtitles import _normalize_text
    with patch("sounddeck.subtitles.Subtitle", side_effect=AssertionError("already validated")), \
         patch("sounddeck.subtitles._normalize_text", wraps=_normalize_text) as conversion:
        matches = search_subtitle_rows(snapshot, "聲音", 3, normalized=True)
        assert len(matches) == 3
        assert conversion.call_count == 1
        conversion.assert_called_once_with("聲音")
        assert search_subtitle_rows(snapshot, "missing", normalized=True) == []
        assert conversion.call_count == 2


def test_library_search_wrapper_uses_normalized_snapshot_without_revalidation(tmp_path):
    library = Library(tmp_path)
    path = library.new_path()
    path.write_bytes(b"not decoded")
    library.add(path, "收藏", 480000, 48000,
                subtitles=[{"start": 2, "end": 4, "text": "這段台詞"}])
    with patch("sounddeck.subtitles.Subtitle", side_effect=AssertionError("already validated")):
        assert library.search_subtitles("这段")[0].text == "这段台词"


@pytest.mark.parametrize("query,limit", [(None, 200), ("a" * 2049, 200), ("word", -1),
                                         ("word", 2.0), ("word", True)])
def test_search_query_and_limit_are_validated(query, limit):
    with pytest.raises(ValueError):
        search_subtitle_rows([], query, limit)


def test_library_search_wrapper_uses_only_stored_subtitles(tmp_path):
    library = Library(tmp_path)
    path = library.new_path()
    path.write_bytes(b"not decoded")
    clip = library.add(path, "收藏", 480000, 48000,
                       subtitles=[{"start": 2, "end": 4, "text": "這段台詞"}])
    with patch("sounddeck.effects.load_audio", side_effect=AssertionError("must not decode")):
        assert library.search_subtitles("这段") == [SubtitleMatch(clip.id, "收藏", 2, 4, "这段台词")]


def test_crop_subtitles_intersects_rebases_and_preserves_simplified_text():
    entries = [
        {"start": 0, "end": 1, "text": "前面"},
        {"start": 1, "end": 3, "text": "跨過開始"},
        {"start": 3, "end": 4, "text": "內部台詞"},
        {"start": 4, "end": 6, "text": "跨過結束"},
        {"start": 5, "end": 7, "text": "後面"},
    ]
    assert crop_subtitles(entries, 2, 5) == [
        {"start": 0.0, "end": 1.0, "text": "跨过开始"},
        {"start": 1.0, "end": 2.0, "text": "内部台词"},
        {"start": 2.0, "end": 3.0, "text": "跨过结束"},
    ]
    assert entries[1]["text"] == "跨過開始"
    assert crop_subtitles(entries, 7, 8) == []


@pytest.mark.parametrize("start,end", [(-1, 2), (2, 2), (3, 2), (float("nan"), 5),
                                       (0, float("inf")), ("0", 5), (True, 5)])
def test_crop_subtitle_selection_range_is_validated(start, end):
    with pytest.raises(ValueError):
        crop_subtitles([], start, end)
