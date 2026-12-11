"""Audible pitch separation and migration of saved retired effects."""
import json

import numpy as np
import pytest

from sounddeck.effects import EffectSettings, PRESETS, process_audio
from sounddeck.preset_aliases import PRESET_ALIASES
from sounddeck.preset_catalog import CATALOG
from sounddeck.storage import Library


def dominant_frequency(audio, rate):
    data = audio[rate // 3:rate, 0]
    spectrum = np.abs(np.fft.rfft(data * np.hanning(len(data))))
    frequencies = np.fft.rfftfreq(len(data), 1 / rate)
    return frequencies[np.argmax(spectrum)]


@pytest.mark.parametrize("realtime", [False, True])
def test_monster_and_belial_have_distinct_low_voice_and_metallic_sidebands(realtime):
    rate = 48000
    source = (0.25 * np.sin(np.arange(rate * 2) * 2 * np.pi * 220 / rate)).astype(np.float32)[:, None]
    monster = process_audio(source, rate, EffectSettings(preset="怪兽音"), include_tail=False, realtime=realtime)
    belial = process_audio(source, rate, EffectSettings(preset="贝利亚音"), include_tail=False, realtime=realtime)
    assert len(monster) == len(belial) == len(source)
    assert abs(dominant_frequency(monster, rate) - 110) < 4
    assert abs(dominant_frequency(belial, rate) - 220 / np.sqrt(2)) < 4
    # The metallic carrier introduces a clear sideband at 32 Hz from the voice.
    data = belial[rate // 2:rate * 3 // 2, 0]
    power = np.abs(np.fft.rfft(data * np.hanning(len(data))))
    assert np.max(power[120:130]) > np.max(power[153:159]) * 0.05
    assert not np.allclose(monster, belial)


@pytest.mark.parametrize("realtime", [False, True])
def test_electronic_pipeline_really_snaps_an_off_key_note(realtime):
    rate = 48000
    source = (0.25 * np.sin(np.arange(rate * 2) * 2 * np.pi * 450 / rate)).astype(np.float32)[:, None]
    result = process_audio(source, rate, EffectSettings(preset="电音"), include_tail=False, realtime=realtime)
    assert len(result) == len(source)
    assert abs(dominant_frequency(result, rate) - 440) < 3
    np.testing.assert_allclose(source[:, 0], 0.25 * np.sin(np.arange(rate * 2) * 2 * np.pi * 450 / rate), atol=1e-7)


def test_retired_names_are_mapped_and_are_absent_from_selectors():
    assert len(PRESET_ALIASES) == 91
    for old, target in PRESET_ALIASES.items():
        assert old not in PRESETS
        assert target in PRESETS
        assert EffectSettings(preset=old).preset == target
    assert CATALOG["电音"].processor == "autotune"
    with pytest.raises(ValueError, match="未知变音"):
        process_audio(np.zeros((1000, 1), np.float32), 8000, EffectSettings(preset="随意不存在的名称"))


def test_legacy_library_loads_all_clips_and_preserves_other_settings(tmp_path):
    sounds = tmp_path / "sounds"
    sounds.mkdir()
    entries = []
    for index, name in enumerate(("温暖男声", "数字幽灵", "新闻播报")):
        filename = f"old-{index}.wav"
        (sounds / filename).write_bytes(b"old recording")
        entries.append(dict(id=str(index), name=name, file=filename, duration=2,
                            sample_rate=48000, favorite=True,
                            effects=dict(preset=name, semitones=2, normalize=True)))
    path = tmp_path / "library.json"
    path.write_text(json.dumps(dict(version=3, settings=dict(output=17), clips=entries), ensure_ascii=False), encoding="utf-8")
    library = Library(tmp_path)
    assert not library.warning
    assert len(library.clips) == 3
    assert library.settings == dict(output=17)
    for clip, old in zip(library.clips, entries):
        assert clip.effects == dict(preset=PRESET_ALIASES[old["name"]], semitones=2.0, normalize=True)
        assert clip.favorite
        assert library.path(clip).read_bytes() == b"old recording"
    library.save()
    assert len(Library(tmp_path).clips) == 3
