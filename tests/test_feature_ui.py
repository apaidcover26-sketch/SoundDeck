"""Hardware-free desktop integration for computer relay and vocal separation."""
from __future__ import annotations

import sys
from threading import Event, get_ident
from types import ModuleType

import numpy as np
import pytest
from PySide6.QtGui import QCloseEvent

from sounddeck import app as desktop
from sounddeck.effects import load_audio
from sounddeck.storage import Library
from sounddeck.subtitles import Subtitle
from test_app import (
    FakeAudioEngine, FakeHotkeys, RATE, defer_jobs, drain_until, finish_job,
    qt_application, seed_clip, select_loaded,
)
from test_rvc_ui import choose_model, voice_window


class RelayEngine(FakeAudioEngine):
    def __init__(self):
        super().__init__()
        self.system_relay_enabled = False
        self.system_relay_peak = 0.0
        self.system_relay_error = ""
        self.relay_calls = []
        self.relay_gain = 1.0
        self.relay_failure = ""

    def start_system_relay(self, source, gain=1.0):
        assert self.route_calls, "The output must start before relay capture"
        if self.relay_failure:
            raise ValueError(self.relay_failure)
        if source == self.loopback_for_output(self.route_calls[-1][0]):
            raise ValueError("电脑声音来源不能与语音输出相同")
        self.system_relay_enabled = True
        self.relay_gain = gain
        self.relay_calls.append((source, gain))

    def stop_system_relay(self):
        self.system_relay_enabled = False

    def set_system_relay_gain(self, gain):
        self.relay_gain = gain


@pytest.fixture
def feature_window(tmp_path, monkeypatch, qt_application):
    monkeypatch.setattr(desktop, "AudioEngine", RelayEngine)
    monkeypatch.setattr(desktop, "Hotkeys", FakeHotkeys)
    monkeypatch.setattr(desktop.QMessageBox, "warning", lambda *args, **kwargs: 0)
    monkeypatch.setattr(desktop.QMessageBox, "information", lambda *args, **kwargs: 0)
    created = desktop.MainWindow(tmp_path, enable_capture=False)
    created.timer.stop()
    created.show()
    qt_application.processEvents()
    yield created
    created.pool.waitForDone(5_000)
    qt_application.processEvents()
    created.close()
    created.deleteLater()
    qt_application.processEvents()


@pytest.fixture
def fake_separation(monkeypatch):
    calls = []
    failure = []

    class Service:
        def __init__(self, runtime):
            self.runtime = dict(runtime)
            self.closed = False

        def separate(self, audio, rate, *, cancel, progress):
            calls.append((audio.copy(), rate, cancel, self.runtime, get_ident(), self))
            progress(0.5, "正在分离")
            if failure:
                raise ValueError(failure[0])
            return audio * 0.25, audio * 0.75, rate

        def close(self):
            self.closed = True

    module = ModuleType("sounddeck.separation")
    module.SeparationService = Service
    monkeypatch.setitem(sys.modules, "sounddeck.separation", module)
    return calls, failure


def test_relay_starts_only_after_explicit_action_even_with_saved_enable(feature_window, qt_application):
    window = feature_window
    window.library.settings["system_relay_enabled"] = True
    window.library.save()
    reopened = desktop.MainWindow(window.library.root, enable_capture=False)
    reopened.timer.stop()
    try:
        assert not reopened.system_relay_toggle.isChecked()
        assert not reopened.engine.system_relay_enabled
        assert reopened.engine.route_calls == []
    finally:
        reopened.close()
        reopened.deleteLater()
        qt_application.processEvents()


def test_relay_uses_selected_source_and_gain_and_survives_clip_stop(feature_window):
    window = feature_window
    window.system_relay_gain.setValue(75)
    window.system_relay_toggle.setChecked(True)
    assert window.engine.relay_calls == [(110, 0.75)]
    assert window.engine.route_calls == [(20, None, 1.0)]
    window._stop()
    assert window.engine.system_relay_enabled
    window._enable_capture = True
    window.replay_toggle.setChecked(False)
    assert window.engine.system_relay_enabled
    window.system_relay_gain.setValue(40)
    assert window.engine.relay_gain == 0.4
    assert window.system_relay_gain_label.text() == "40%"
    window.system_relay_toggle.setChecked(False)
    assert not window.engine.system_relay_enabled


@pytest.mark.parametrize("change", ["source", "output", "refresh"])
def test_device_changes_disable_relay_and_require_explicit_restart(feature_window, change):
    window = feature_window
    window.system_relay_toggle.setChecked(True)
    if change == "source":
        window.source_combo.setCurrentIndex(1)
    elif change == "output":
        window.output_combo.setCurrentIndex(0)
    else:
        window._refresh_devices()
    assert not window.system_relay_toggle.isChecked()
    assert not window.engine.system_relay_enabled
    assert len(window.engine.relay_calls) == 1


def test_relay_capture_failure_disables_ui_and_preserves_error(feature_window):
    window = feature_window
    window.system_relay_toggle.setChecked(True)
    window.engine.system_relay_enabled = False
    window.engine.system_relay_error = "声音来源已断开"
    window._tick()
    assert not window.system_relay_toggle.isChecked()
    assert "声音来源已断开" in window.status.text()


def test_relay_start_failure_returns_to_off(feature_window):
    window = feature_window
    window.engine.relay_failure = "来源已被占用"
    window.system_relay_toggle.setChecked(True)
    assert not window.system_relay_toggle.isChecked()
    assert "来源已被占用" in window.status.text()


def test_voicemeeter_monitor_hint_appears_only_while_relay_is_active(feature_window):
    window = feature_window
    window.output_combo.setItemText(1, "VoiceMeeter Input")
    window._route_hint()
    assert "VoiceMeeter Output" in window.route_hint.text()
    assert "A1" not in window.route_hint.text()
    window.system_relay_toggle.setChecked(True)
    assert "A1" in window.route_hint.text() and "B1 / B2" in window.route_hint.text()
    window.system_relay_toggle.setChecked(False)
    assert "A1" not in window.route_hint.text()


def test_subtitle_table_is_above_rvc_and_save_controls_remain_accessible(feature_window):
    window = feature_window
    # Since 0.5.1 the editor is tabbed: subtitles come before the RVC editor,
    # and the save control stays above the tabs where every page can reach it.
    tabs = window.edit_tabs
    page_of = lambda widget: next(i for i in range(tabs.count()) if tabs.widget(i).isAncestorOf(widget))
    assert page_of(window.subtitles) < page_of(window.rvc_enabled)
    assert not tabs.isAncestorOf(window.save_sound_button)
    assert window.save_sound_button.geometry().top() < tabs.geometry().top()
    window.resize(990, 790)
    assert window.width() == 990
    assert not window.separation_button.isEnabled()


def test_separation_runs_off_gui_thread_and_saves_two_original_range_clips(
    feature_window, fake_separation, qt_application,
):
    window = feature_window
    calls, _ = fake_separation
    clip, _ = seed_clip(window, "原曲")
    clip.subtitles = [{"start": 0.1, "end": 1.0, "text": "原声字幕"}]
    select_loaded(window, clip, qt_application)
    original = window.library.path(clip).read_bytes()
    source = window.audio
    window.start_spin.setValue(0.4)
    window.end_spin.setValue(1.2)
    raw = source[round(0.4 * RATE):round(1.2 * RATE)].copy()
    window.reverse.setChecked(True)
    window.pitch.setValue(12)
    window.rvc_enabled.setChecked(True)
    window._separate_vocals()
    assert window.separation_running
    assert not window.separation_button.isEnabled()
    assert window.cancel_separation_button.isEnabled()
    drain_until(qt_application, lambda: not window.jobs)
    assert calls[0][4] != get_ident()
    assert calls[0][5].closed
    np.testing.assert_array_equal(calls[0][0], raw)
    assert window.library.path(clip).read_bytes() == original
    assert window.audio is source and window.clip.id == clip.id
    assert window.start_spin.value() == 0.4 and window.end_spin.value() == 1.2
    stems = [item for item in window.library.clips if item.id != clip.id]
    assert [item.name for item in stems] == ["原曲 · 人声", "原曲 · 伴奏"]
    for stem, ratio in zip(stems, (0.25, 0.75)):
        audio, rate = load_audio(window.library.path(stem))
        assert rate == RATE
        np.testing.assert_allclose(audio, raw * ratio, atol=2e-7)
        assert stem.source_clip_id == clip.id and stem.source_start == 0.4
        assert stem.effects == {} and stem.rvc == {}
    assert stems[0].subtitles == [{"start": 0.0, "end": 0.6, "text": "原声字幕"}]
    assert stems[1].subtitles == []
    assert window.separation_button.isEnabled() and not window.cancel_separation_button.isEnabled()


def test_separation_snapshot_survives_switching_to_another_clip(
    feature_window, fake_separation, monkeypatch, qt_application,
):
    window = feature_window
    calls, _ = fake_separation
    origin, _ = seed_clip(window, "源片段")
    next_clip, _ = seed_clip(window, "另一个片段", frequency=110)
    select_loaded(window, origin, qt_application)
    raw = window.audio.copy()
    pending = defer_jobs(window, monkeypatch)
    window._separate_vocals()
    window._populate_library(selected=next_clip.id)
    finish_job(pending, 1)
    next_audio = window.audio
    assert window.clip.id == next_clip.id
    assert not window.separation_button.isEnabled()
    finish_job(pending)
    np.testing.assert_array_equal(calls[0][0], raw)
    assert window.audio is next_audio and window.clip.id == next_clip.id
    assert all(item.source_clip_id == origin.id for item in window.library.clips[2:])


def test_cancelled_separation_creates_no_clips_or_files(
    feature_window, fake_separation, monkeypatch, qt_application,
):
    window = feature_window
    clip, _ = seed_clip(window)
    select_loaded(window, clip, qt_application)
    before = list(window.library.sounds.iterdir())
    pending = defer_jobs(window, monkeypatch)
    window._separate_vocals()
    window._cancel_separation()
    finish_job(pending)
    assert len(window.library.clips) == 1
    assert list(window.library.sounds.iterdir()) == before
    assert "已取消" in window.separation_status.text()
    assert not window.separation_running and window.separation_button.isEnabled()
    assert fake_separation[0][0][5].closed


def test_separation_progress_uses_fraction_and_ignores_cancelled_updates(feature_window):
    window = feature_window
    window.separation_running = True
    window._separation_progress(0.5, "正在分离")
    assert window.separation_status.text() == "正在分离 · 50%"
    window._cancel_separation()
    window._separation_progress(0.9, "即将完成")
    assert window.separation_status.text() == "正在取消人声 / 伴奏分离……"
    window.separation_running = False


def test_failed_separation_is_retryable_without_changing_original(
    feature_window, fake_separation, qt_application,
):
    window = feature_window
    _, failure = fake_separation
    failure.append("分离模型缺失")
    clip, _ = seed_clip(window)
    select_loaded(window, clip, qt_application)
    window._separate_vocals()
    drain_until(qt_application, lambda: not window.jobs)
    assert len(window.library.clips) == 1
    assert "分离模型缺失" in window.status.text()
    assert window.separation_button.isEnabled()
    assert fake_separation[0][0][5].closed


def test_failed_second_stem_save_removes_partial_files_and_library_entries(
    feature_window, fake_separation, monkeypatch, qt_application,
):
    window = feature_window
    clip, _ = seed_clip(window)
    select_loaded(window, clip, qt_application)
    original = window.library.path(clip).read_bytes()
    save = desktop.save_audio
    saves = []

    def fail_second(path, audio, rate):
        saves.append(path)
        if len(saves) == 2:
            path.write_bytes(b"partial")
            raise OSError("磁盘空间不足")
        save(path, audio, rate)

    monkeypatch.setattr(desktop, "save_audio", fail_second)
    window._separate_vocals()
    drain_until(qt_application, lambda: not window.jobs)
    assert len(window.library.clips) == 1
    assert len(Library(window.library.root).clips) == 1
    assert all(not path.exists() for path in saves)
    assert window.library.path(clip).read_bytes() == original
    assert "磁盘空间不足" in window.status.text()
    assert window.separation_button.isEnabled()


def test_failed_second_stem_registration_rolls_back_the_pair(
    feature_window, fake_separation, monkeypatch, qt_application,
):
    window = feature_window
    clip, _ = seed_clip(window)
    select_loaded(window, clip, qt_application)
    add = window.library.add
    additions = []

    def fail_second(*args, **kwargs):
        result = add(*args, **kwargs)
        additions.append(result)
        if len(additions) == 2:
            raise OSError("索引保存失败")
        return result

    monkeypatch.setattr(window.library, "add", fail_second)
    window._separate_vocals()
    drain_until(qt_application, lambda: not window.jobs)
    assert len(window.library.clips) == 1
    assert len(Library(window.library.root).clips) == 1
    assert all(not window.library.path(item).exists() for item in additions)
    assert window.library.path(clip).exists()


def test_close_requests_model_cancellation_before_waiting_for_worker(feature_window):
    window = feature_window
    window.jobs["pending-test"] = (None, None)
    event = QCloseEvent()
    window.closeEvent(event)
    assert window.separation_cancel.is_set()
    assert window.asr_cancel.is_set()
    assert not event.isAccepted()
    window.jobs.clear()


def test_loading_progress_is_the_last_widget_and_tracks_any_background_job(feature_window, qt_application):
    window = feature_window
    layout = window.centralWidget().layout()
    assert layout.itemAt(layout.count() - 1).widget() is window.loading_progress
    assert layout.itemAt(layout.count() - 2).widget() is window.status
    release = Event()
    completed = []
    window._run(lambda: release.wait(3), lambda result, error: completed.append(error))
    try:
        assert window.loading_progress.isVisible()
        assert window.loading_progress.minimum() == window.loading_progress.maximum() == 0
    finally:
        release.set()
    drain_until(qt_application, lambda: not window.jobs)
    assert completed == [""]
    assert not window.loading_progress.isVisible()
    assert window.loading_progress.value() == 0


def test_progress_is_indeterminate_for_concurrent_jobs_and_restores_known_fraction(feature_window, qt_application):
    window = feature_window
    first_release, second_release = Event(), Event()
    first = window._run(lambda: first_release.wait(3), lambda *args: None)
    first.signals.progress.emit(0.4, "正在分离")
    assert window.loading_progress.maximum() == 100
    assert window.loading_progress.value() == 40
    second = window._run(lambda: second_release.wait(3), lambda *args: None)
    try:
        assert window.loading_progress.maximum() == 0
        second_release.set()
        drain_until(qt_application, lambda: second.key not in window.jobs)
        assert window.loading_progress.value() == 40
        assert window.loading_progress.maximum() == 100
    finally:
        first_release.set()
        second_release.set()
    drain_until(qt_application, lambda: not window.jobs)
    assert not window.job_progress
    assert not window.loading_progress.isVisible()


def test_loading_progress_cleans_up_failed_workers(feature_window, qt_application):
    window = feature_window
    errors = []

    def fail():
        raise ValueError("处理失败")

    window._run(fail, lambda result, error: errors.append(error))
    assert window.loading_progress.isVisible()
    drain_until(qt_application, lambda: not window.jobs)
    assert errors == ["处理失败"]
    assert not window.loading_progress.isVisible()


def test_loading_progress_stays_active_when_completion_starts_another_job(feature_window, qt_application):
    window = feature_window
    release = Event()
    children = []

    def done(*args):
        children.append(window._run(lambda: release.wait(3), lambda *args: None))

    window._run(lambda: "first", done)
    try:
        drain_until(qt_application, lambda: bool(children))
        assert window.loading_progress.isVisible()
        assert window.loading_progress.maximum() == 0
    finally:
        release.set()
    drain_until(qt_application, lambda: not window.jobs)
    assert not window.loading_progress.isVisible()


def test_audio_loading_and_clip_rendering_show_the_global_progress_bar(feature_window, qt_application):
    window = feature_window
    clip, _ = seed_clip(window)
    window._populate_library(selected=clip.id)
    assert window.loading_progress.isVisible()
    assert window.loading_progress.maximum() == 0
    drain_until(qt_application, lambda: window.audio is not None and not window.jobs)
    assert not window.loading_progress.isVisible()
    window._play(preview=True)
    assert window.loading_progress.isVisible()
    assert window.loading_progress.maximum() == 0
    drain_until(qt_application, lambda: not window.jobs)
    assert not window.loading_progress.isVisible()


def test_subtitle_progress_updates_the_bottom_bar_from_worker(feature_window, monkeypatch, qt_application):
    window = feature_window
    clip, _ = seed_clip(window)
    select_loaded(window, clip, qt_application)
    release = Event()

    def transcribe(*args, progress, **kwargs):
        progress(42, "正在识别字幕")
        release.wait(3)
        return [Subtitle(0.1, 0.5, "字幕")]

    monkeypatch.setattr(desktop, "transcribe", transcribe)
    window._transcribe()
    try:
        assert window.loading_progress.isVisible()
        drain_until(qt_application, lambda: window.loading_progress.maximum() == 100)
        assert window.loading_progress.value() == 42
        assert "正在识别字幕" in window.loading_progress.format()
    finally:
        release.set()
    drain_until(qt_application, lambda: not window.jobs)
    assert not window.loading_progress.isVisible()


def test_separation_progress_updates_the_bottom_bar_from_worker(
    feature_window, fake_separation, monkeypatch, qt_application,
):
    window = feature_window
    clip, _ = seed_clip(window)
    select_loaded(window, clip, qt_application)
    service = sys.modules["sounddeck.separation"].SeparationService
    separate = service.separate
    release = Event()

    def blocked(self, *args, **kwargs):
        result = separate(self, *args, **kwargs)
        release.wait(3)
        return result

    monkeypatch.setattr(service, "separate", blocked)
    window._separate_vocals()
    try:
        assert window.loading_progress.isVisible()
        drain_until(qt_application, lambda: window.loading_progress.maximum() == 100)
        assert window.loading_progress.value() == 50
        assert "正在分离" in window.loading_progress.format()
        window._cancel_separation()
    finally:
        release.set()
    drain_until(qt_application, lambda: not window.jobs)
    assert not window.loading_progress.isVisible()
    assert len(window.library.clips) == 1


def test_rvc_model_loading_shows_indeterminate_bottom_progress(voice_window, monkeypatch, qt_application):
    window = voice_window
    window.show()
    qt_application.processEvents()
    choose_model(window)
    prepare = window.rvc_service.prepare_live
    release = Event()

    def blocked(*args, **kwargs):
        release.wait(3)
        return prepare(*args, **kwargs)

    monkeypatch.setattr(window.rvc_service, "prepare_live", blocked)
    window.live_mode.setCurrentIndex(window.live_mode.findData("rvc"))
    window._apply_live_voice()
    try:
        assert window.loading_progress.isVisible()
        assert window.loading_progress.maximum() == 0
    finally:
        release.set()
    drain_until(qt_application, lambda: not window.jobs)
    assert not window.loading_progress.isVisible()
