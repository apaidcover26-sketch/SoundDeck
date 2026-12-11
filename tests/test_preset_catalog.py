"""Verify data-only effect loading, meaningful delay behavior and bounded allocation."""
import json

import numpy as np
import pytest

from sounddeck import effects
from sounddeck.preset_catalog import CATALOG, load_catalog, render_preset
from test_app import qt_application


def write_catalog(tmp_path, **changes):
    item = dict(name="测试回声", category="空间", pitch=0,
                tail_seconds=0.5, history_seconds=0.6,
                plugins=[dict(type="Delay", parameters=dict(delay_seconds=0.1, feedback=0.3, mix=0.4))])
    item.update(changes)
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(dict(version=1, presets=[item]), ensure_ascii=False), encoding="utf-8")
    return path


def test_delay_retains_stereo_and_tail_without_mutating_source(tmp_path):
    preset = load_catalog(write_catalog(tmp_path))["测试回声"]
    source = np.zeros((2400, 2), np.float32)
    source[1200] = (0.5, -0.25)
    original = source.copy()
    result = render_preset(source, 48000, preset)
    assert result.shape == (26400, 2)
    assert np.max(np.abs(result[2400:])) > 0.01
    np.testing.assert_allclose(result[:, 1], -result[:, 0] * 0.5, atol=1e-7)
    np.testing.assert_array_equal(source, original)
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(result[-1], [0, 0])


@pytest.mark.parametrize("changes", [
    dict(name="原声"), dict(pitch=float("nan")), dict(tail_seconds=600),
    dict(history_seconds=20), dict(preserve_formants="yes"),
    dict(processor="load_external_plugin"), dict(processor=[]),
    dict(plugins=[dict(type="VST3Plugin", parameters=dict(path="anything"))]),
    dict(plugins=[dict(type="Delay", parameters=dict(feedback=1))]),
    dict(plugins=[dict(type="Delay", parameters=dict(unknown=1))]),
])
def test_rejects_unsafe_parameters(tmp_path, changes):
    with pytest.raises(ValueError):
        load_catalog(write_catalog(tmp_path, **changes))


def test_preset_pipeline_preserves_volume_controls_and_duration_limits(tmp_path, monkeypatch):
    catalog = load_catalog(write_catalog(tmp_path))
    monkeypatch.setattr(effects, "CATALOG", catalog)
    monkeypatch.setattr(effects, "PRESETS", effects.BUILTIN_PRESETS + tuple(catalog))
    source = np.sin(np.arange(4800) * 2 * np.pi * 500 / 48000).astype(np.float32)[:, None] * 0.5
    loud = effects.process_audio(source, 48000, effects.EffectSettings(preset="测试回声"))
    quiet = effects.process_audio(source, 48000, effects.EffectSettings(preset="测试回声", gain_db=-6))
    np.testing.assert_allclose(quiet, loud * (10 ** (-6 / 20)), atol=1e-6)
    assert len(loud) == 28800
    monkeypatch.setattr(effects, "MAX_DURATION_SECONDS", 0.4)
    with pytest.raises(ValueError, match="30 分钟"):
        effects.process_audio(source, 48000, effects.EffectSettings(preset="测试回声"))


def test_curated_catalog_is_small_and_prioritizes_requested_effects():
    assert len(CATALOG) == 12
    assert len({(item.pitch, item.preserve_formants, item.tail_seconds, item.plugins, item.processor) for item in CATALOG.values()}) == 12
    assert len(effects.PRESETS) == 20
    assert effects.PRESETS[:4] == ("原声", "怪兽音", "贝利亚音", "电音")
    assert "温暖男声" not in effects.PRESETS


@pytest.mark.parametrize("sample_rate", [8000, 48000])
@pytest.mark.parametrize("name", list(CATALOG))
def test_each_preset_preserves_live_length_and_is_bounded(name, sample_rate):
    times = np.arange(round(sample_rate * 0.35)) / sample_rate
    source = np.column_stack((np.sin(times * 2 * np.pi * 440), np.sin(times * 2 * np.pi * 660))).astype(np.float32) * 0.3
    original = source.copy()
    result = effects.process_audio(source, sample_rate, effects.EffectSettings(preset=name), include_tail=False, realtime=True)
    assert abs(len(result) - len(source)) <= 2
    assert result.shape[1] == 2
    assert np.isfinite(result).all()
    assert np.max(np.abs(result)) <= 1
    assert np.max(np.abs(result)) > 1e-6
    np.testing.assert_array_equal(source, original)


def test_search_commits_only_known_names(qt_application):
    from sounddeck.preset_ui import PresetComboBox
    widget = PresetComboBox()
    widget.addItems(effects.PRESETS)
    widget.setCurrentText("小黄鸭")
    assert widget.currentText() == "小黄鸭"
    widget.setEditText("不存在的预设")
    assert widget.currentText() == "小黄鸭"
    widget._commit()
    assert widget.lineEdit().text() == "小黄鸭"
    widget.close()


def test_live_pitch_actually_raises_frequency_without_changing_duration():
    rate = 48000
    source = np.sin(np.arange(rate * 2) * 2 * np.pi * 440 / rate).astype(np.float32)[:, None] * 0.3
    result = effects.process_audio(source, rate, effects.EffectSettings(preset="小黄鸭"), include_tail=False, realtime=True)
    assert len(result) == len(source)
    data = result[rate // 2:rate * 3 // 2, 0]
    spectrum = np.abs(np.fft.rfft(data * np.hanning(len(data))))
    frequency = np.fft.rfftfreq(len(data), 1 / rate)[np.argmax(spectrum)]
    # The realtime shifter has some spectral spread; bound its error to 25 cents.
    assert abs(12 * np.log2(frequency / (440 * 2 ** (10 / 12)))) < 0.25
