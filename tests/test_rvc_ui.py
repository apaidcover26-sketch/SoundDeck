"""RVC desktop flows with synthetic audio and no microphone/model execution."""
from __future__ import annotations

from threading import get_ident

import numpy as np
import pytest

from sounddeck import app as desktop
from sounddeck import rvc_ui
from sounddeck.effects import EffectSettings, load_audio, process_audio
from sounddeck.rvc_models import ModelInfo, RvcSettings
from test_app import (
    FakeAudioEngine, FakeHotkeys, RATE, defer_jobs, drain_until, finish_job,
    qt_application, seed_clip, select_loaded,
)


class VoiceEngine(FakeAudioEngine):
    def __init__(self):
        super().__init__()
        self.processor = None
        self.processor_calls = []
        self.mic_voice_state = "warming"
        self.mic_voice_error = ""
        self.mic_voice_dropped_chunks = 0

    def set_mic_processor(self, processor):
        self.processor = processor
        self.processor_calls.append(processor)

    def start_output(self, output, microphone, gain=1.0):
        if microphone is not None and self.processor is not None:
            assert not self.processor.closed
        super().start_output(output, microphone, gain)


class Processor:
    def __init__(self, mode, rvc, effects):
        self.mode, self.rvc, self.effects = mode, rvc, effects
        self.info = {"device": "cuda:0" if mode != "effects" else "音效"}
        self.closed = False

    def close(self):
        self.closed = True


class VoiceService:
    def __init__(self, runtime_dict=None):
        self.runtime = runtime_dict or {"device": "auto", "threads": 4}
        self.renders = []
        self.preparations = []
        self.processors = []
        self.fail = ""
        self.closed = False
        self.render_cancellations = 0

    def runtime_fingerprint(self):
        return tuple(sorted(self.runtime.items()))

    def render(self, audio, rate, rvc, effects, cancel=None, runtime_fingerprint=None):
        if cancel is not None and cancel.is_set():
            raise ValueError("处理已取消。")
        self.renders.append((audio.copy(), rate, rvc, effects, get_ident()))
        # A distinguishable fake model transformation; DSP still follows it.
        return process_audio(audio * 0.5, rate, effects), rate

    def prepare_live(self, mode, rvc, effects, cancel=None):
        self.preparations.append((mode, rvc, effects, cancel, get_ident()))
        if self.fail:
            raise ValueError(self.fail)
        processor = Processor(mode, rvc, effects)
        self.processors.append(processor)
        return processor

    def configure(self, values):
        self.runtime = dict(values)

    def cancel_render(self):
        self.render_cancellations += 1

    def close(self):
        for processor in self.processors:
            processor.close()
        self.closed = True


@pytest.fixture
def voice_window(tmp_path, monkeypatch, qt_application):
    model = tmp_path / "声音.pth"
    index = tmp_path / "声音.index"
    model.write_bytes(b"synthetic model metadata")
    index.write_bytes(b"synthetic index metadata")
    monkeypatch.setattr(rvc_ui, "discover_models", lambda directory: [ModelInfo(str(model), "测试声音", model.stat().st_size, str(index))])
    monkeypatch.setattr(desktop, "RvcService", VoiceService)
    monkeypatch.setattr(desktop, "AudioEngine", VoiceEngine)
    monkeypatch.setattr(desktop, "Hotkeys", FakeHotkeys)
    monkeypatch.setattr(desktop.QMessageBox, "warning", lambda *args, **kwargs: 0)
    monkeypatch.setattr(desktop.QMessageBox, "information", lambda *args, **kwargs: 0)
    created = desktop.MainWindow(tmp_path / "library", enable_capture=False)
    created.timer.stop()
    qt_application.processEvents()
    yield created
    created.pool.waitForDone(5_000)
    qt_application.processEvents()
    created.close()
    created.deleteLater()
    qt_application.processEvents()


def choose_model(window):
    window.rvc_model.setCurrentIndex(1)
    window.rvc_pitch.setValue(3)
    window.rvc_index_rate.setValue(0.7)
    return window._rvc_settings(enabled=True)


def test_no_live_voice_capture_or_model_load_on_start(voice_window):
    window = voice_window
    assert window.live_mode.currentData() == "off"
    assert not window.mix_mic.isChecked()
    assert not window.rvc_enabled.isChecked()
    assert not window.engine.route_calls
    assert not window.rvc_service.preparations
    assert any("240" in label.text() for label in window.findChildren(desktop.QLabel))


def test_model_selection_suggests_index_and_blank_model_clears_it(voice_window):
    choose_model(voice_window)
    assert voice_window.rvc_index.text().endswith("声音.index")
    voice_window.rvc_model.setCurrentIndex(0)
    assert voice_window.rvc_index.text() == ""


def test_clip_render_freezes_rvc_settings_and_cache_tracks_model(voice_window, qt_application):
    window = voice_window
    clip, _ = seed_clip(window)
    select_loaded(window, clip, qt_application)
    chosen = choose_model(window)
    window.rvc_enabled.setChecked(True)
    window.start_spin.setValue(0.2)
    window.end_spin.setValue(1.2)
    source = window.audio[round(0.2 * RATE):round(1.2 * RATE)].copy()
    render = window._render_function()
    window.rvc_pitch.setValue(-4)
    result, rate = render()
    assert rate == RATE
    np.testing.assert_allclose(result, process_audio(source * 0.5, RATE, EffectSettings()), atol=1e-7)
    assert window.rvc_service.renders[0][2] == chosen
    render()
    assert len(window.rvc_service.renders) == 1
    window._render_function()()
    assert len(window.rvc_service.renders) == 2
    model = window.rvc_model.currentData()
    with open(model, "ab") as stream:
        stream.write(b"changed")
    window._render_function()()
    assert len(window.rvc_service.renders) == 3


def test_saving_selected_sound_preserves_raw_samples_and_rvc_metadata(voice_window, monkeypatch, qt_application):
    window = voice_window
    clip, _ = seed_clip(window)
    select_loaded(window, clip, qt_application)
    chosen = choose_model(window)
    window.rvc_enabled.setChecked(True)
    window.start_spin.setValue(0.4)
    window.end_spin.setValue(1.1)
    raw = window.audio[round(0.4 * RATE):round(1.1 * RATE)].copy()
    window.preset.setCurrentText("机器人")
    monkeypatch.setattr(desktop.QInputDialog, "getText", lambda *args, **kwargs: ("选段 RVC", True))
    window._save_sound_effect()
    drain_until(qt_application, lambda: len(window.library.clips) == 2 and not window.jobs)
    saved = next(saved for saved in window.library.clips if saved.id != clip.id)
    assert saved.favorite and saved.rvc == chosen.to_dict()
    assert saved.effects["preset"] == "机器人"
    audio, rate = load_audio(window.library.path(saved))
    np.testing.assert_allclose(audio, raw, atol=4e-5)
    assert not window.rvc_service.renders
    assert window._rvc_settings() == chosen


def test_remember_and_select_clip_restores_rvc_without_enabling_live(voice_window, qt_application):
    window = voice_window
    clip, _ = seed_clip(window)
    select_loaded(window, clip, qt_application)
    chosen = choose_model(window)
    window.rvc_enabled.setChecked(True)
    window._remember_clip_effects()
    window._reset_effects()
    window._restore_effects(clip)
    assert window._rvc_settings() == chosen
    assert window.live_mode.currentData() == "off"
    assert not window.rvc_service.preparations


def test_live_prepare_runs_in_background_and_installs_before_mic_route(voice_window, qt_application):
    window = voice_window
    chosen = choose_model(window)
    window.live_mode.setCurrentIndex(window.live_mode.findData("rvc"))
    drain_until(qt_application, lambda: window.live_processor is not None and not window.jobs)
    preparation = window.rvc_service.preparations[0]
    assert preparation[1] == chosen
    assert preparation[4] != get_ident()
    assert window.engine.processor is window.live_processor
    assert window.mix_mic.isChecked()
    assert window.engine.route_calls[-1][1] == 30


def test_live_effects_work_without_model_and_use_independent_controls(voice_window, qt_application):
    window = voice_window
    window.preset.setCurrentText("电话")
    window.pitch.setValue(12)
    window.reverse.setChecked(True)
    window.live_preset.setCurrentText("佛祖回声")
    window.live_pitch.setValue(-2)
    window.live_mode.setCurrentIndex(window.live_mode.findData("effects"))
    drain_until(qt_application, lambda: window.live_processor is not None and not window.jobs)
    assert window.live_processor.mode == "effects"
    assert window.live_processor.effects == EffectSettings(preset="佛祖回声", semitones=-2)
    assert not window.live_processor.rvc.enabled


def test_pending_model_load_cannot_open_raw_microphone(voice_window, monkeypatch):
    window = voice_window
    pending = defer_jobs(window, monkeypatch)
    choose_model(window)
    window.live_mode.setCurrentIndex(window.live_mode.findData("rvc"))
    assert window.live_loading and len(pending) == 1
    window.mix_mic.setChecked(True)
    assert not window.mix_mic.isChecked()
    assert not window.engine.route_calls
    assert "静音" in window.status.text()
    finish_job(pending)
    assert window.engine.processor is not None


def test_cancelled_model_load_never_opens_route_or_installs_stale_processor(voice_window, monkeypatch):
    window = voice_window
    pending = defer_jobs(window, monkeypatch)
    choose_model(window)
    window.live_mode.setCurrentIndex(window.live_mode.findData("rvc"))
    window.live_mode.setCurrentIndex(0)
    finish_job(pending)
    assert window.rvc_service.processors[0].closed
    assert window.live_processor is None
    assert window.engine.processor is None
    assert not window.engine.route_calls


def test_failed_load_keeps_microphone_silent_and_reports_error(voice_window, monkeypatch):
    window = voice_window
    pending = defer_jobs(window, monkeypatch)
    window.mix_mic.setChecked(True)
    window.engine.route_calls.clear()
    window.rvc_service.fail = "模型无法读取"
    window.live_mode.setCurrentIndex(window.live_mode.findData("rvc"))
    finish_job(pending)
    assert not window.mix_mic.isChecked()
    assert window.engine.processor is None
    assert window.live_processor is None
    assert not window.engine.route_calls
    assert "模型无法读取" in window.live_status.text()
    window.mix_mic.setChecked(True)
    assert not window.mix_mic.isChecked()
    assert not window.engine.route_calls


def test_newer_live_request_wins_when_older_completion_arrives(voice_window, monkeypatch):
    window = voice_window
    pending = defer_jobs(window, monkeypatch)
    choose_model(window)
    window.live_mode.setCurrentIndex(window.live_mode.findData("rvc"))
    window.rvc_pitch.setValue(-5)
    window._apply_live_voice()
    finish_job(pending, 1)
    newer = window.live_processor
    assert newer.rvc.semitones == -5
    finish_job(pending)
    assert window.live_processor is newer
    assert window.rvc_service.processors[-1].closed
    assert window.engine.processor is newer


def test_selecting_another_clip_does_not_change_active_live_voice(voice_window, qt_application):
    window = voice_window
    choose_model(window)
    window.live_mode.setCurrentIndex(window.live_mode.findData("both"))
    drain_until(qt_application, lambda: window.live_processor is not None and not window.jobs)
    processor, snapshot = window.live_processor, window.live_snapshot
    clip, _ = seed_clip(window)
    clip.rvc = RvcSettings(semitones=-9).to_dict()
    select_loaded(window, clip, qt_application)
    assert window.live_processor is processor
    assert window.live_snapshot == snapshot
    assert window.rvc_pitch.value() == -9
    assert len(window.rvc_service.preparations) == 1


def test_status_displays_stream_error_and_overload(voice_window, qt_application):
    window = voice_window
    window.live_mode.setCurrentIndex(window.live_mode.findData("effects"))
    drain_until(qt_application, lambda: window.live_processor is not None and not window.jobs)
    window.engine.mic_voice_state = "overloaded"
    window.engine.mic_voice_dropped_chunks = 7
    window._tick_live_voice()
    assert "7" in window.live_status.text() and "过时" in window.live_status.text()
    window.engine.mic_voice_state = "error"
    window.engine.mic_voice_error = "GPU 内存不足"
    window._tick_live_voice()
    assert "已静音" in window.live_status.text() and "GPU 内存不足" in window.live_status.text()


def test_close_releases_service_and_live_processor(voice_window, qt_application):
    window = voice_window
    window.live_mode.setCurrentIndex(window.live_mode.findData("effects"))
    drain_until(qt_application, lambda: window.live_processor is not None and not window.jobs)
    window.close()
    assert window.rvc_service.closed
    assert window.live_processor.closed


def test_stop_cancels_queued_rvc_render_without_opening_output(voice_window, monkeypatch, qt_application):
    window = voice_window
    clip, _ = seed_clip(window)
    select_loaded(window, clip, qt_application)
    choose_model(window)
    window.rvc_enabled.setChecked(True)
    pending = defer_jobs(window, monkeypatch)
    window._play(False)
    token = window.render_cancel
    window._stop()
    assert token.is_set()
    assert window.rvc_service.render_cancellations >= 2
    finish_job(pending)
    assert not window.engine.play_calls


def test_minimum_window_keeps_live_controls_and_save_selection_accessible(voice_window, qt_application):
    window = voice_window
    window.resize(990, 790)
    window.show()
    qt_application.processEvents()
    assert window.height() <= 790
    assert window.live_mode.isVisible() and window.live_apply.isVisible()
    assert window.save_sound_button.isVisible()
    viewport = window.save_sound_button.parentWidget().parentWidget()
    save_center = window.save_sound_button.mapToGlobal(window.save_sound_button.rect().center())
    assert viewport.rect().contains(viewport.mapFromGlobal(save_center))
    live_center = window.live_apply.mapTo(window, window.live_apply.rect().center())
    assert window.rect().contains(live_center)


def test_default_window_shows_primary_play_and_save_controls(voice_window, qt_application):
    window = voice_window
    window.resize(1190, 940)
    window.show()
    qt_application.processEvents()
    for button in (window.save_sound_button, window.play_button, window.preview_button, window.export_button):
        viewport = button.parentWidget().parentWidget()
        center = button.mapToGlobal(button.rect().center())
        assert viewport.rect().contains(viewport.mapFromGlobal(center))
