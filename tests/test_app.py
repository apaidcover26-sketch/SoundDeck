"""Desktop integration checks with Qt's event loop and a hardware-free engine."""

from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
from types import SimpleNamespace
import time
from threading import get_ident

import numpy as np
import pytest
from PySide6.QtCore import QObject, QPoint, Qt, Signal
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from sounddeck import app as desktop
from sounddeck.effects import EffectSettings, load_audio, process_audio, save_audio
from sounddeck.engine import Device
from sounddeck.subtitles import Subtitle


RATE = 8_000


class FakeHotkeys(QObject):
    activated = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.errors = []
        self.bindings = []
        self.closed = False

    def bind(self, action, key, label):
        self.bindings.append((action, key, label))

    def close(self):
        self.closed = True


class FakeAudioEngine:
    def __init__(self):
        self.recording = False
        self.replay_enabled = False
        self.replay_seconds = 0.0
        self.record_seconds = 0.0
        self.output_peak = 0.0
        self.last_error = ""
        self.playing = False
        self.route_calls = []
        self.output_stops = 0
        self.play_calls = []
        self.clip_stops = 0
        self.closed = False
        self.snapshot_calls = 0
        self.saved_snapshots = []
        self.current_snapshot = (np.full((RATE, 1), 0.15, dtype=np.float32), RATE)

    def outputs(self):
        return [
            Device(10, "扬声器 / 耳机", 2, 48_000, False),
            Device(20, "CABLE Input (VB-Audio Virtual Cable)", 2, 48_000, False),
        ]

    def microphones(self):
        return [
            Device(30, "真人麦克风", 1, 48_000, False),
            Device(40, "CABLE Output", 2, 48_000, False),
        ]

    def default_output_id(self):
        return 10

    def default_input_id(self):
        return 30

    def loopback_for_output(self, identifier):
        return {10: 110, 20: 120}.get(identifier)

    def start_output(self, output, microphone, gain=1.0):
        self.route_calls.append((output, microphone, gain))
        self.playing = False

    def stop_output(self):
        self.output_stops += 1
        self.playing = False

    def set_mic_gain(self, value):
        self.mic_gain = value

    def play_clip(self, audio, rate, loop=False):
        self.play_calls.append((np.array(audio, copy=True), rate, loop))
        self.playing = True

    def stop_clip(self):
        self.clip_stops += 1
        self.playing = False

    def start_replay(self, source, seconds):
        self.replay_enabled = True
        self.capture_source = source

    def stop_replay(self):
        self.replay_enabled = False

    def snapshot_replay(self):
        self.snapshot_calls += 1
        audio, rate = self.current_snapshot
        return audio.copy(), rate

    def save_replay(self, path, snapshot=None):
        self.saved_snapshots.append(snapshot)
        audio, rate = snapshot
        save_audio(path, audio, rate)
        return path

    def close(self):
        self.closed = True


@pytest.fixture(scope="session")
def qt_application():
    application = QApplication.instance() or QApplication([])
    # Qt's Windows offscreen platform does not enumerate native fonts. Load
    # them explicitly so visual review has the same readable text as desktop.
    for filename in ("msyh.ttc", "msyhbd.ttc", "segoeui.ttf", "segoeuib.ttf", "seguisym.ttf"):
        font_file = Path("C:/Windows/Fonts") / filename
        if font_file.is_file():
            QFontDatabase.addApplicationFont(str(font_file))
    application.setStyle("Fusion")
    application.setStyleSheet(desktop.STYLE)
    application.setFont(QFont("Microsoft YaHei UI", 10))
    return application


def drain_until(application, predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        application.processEvents()
        QTest.qWait(5)
    application.processEvents()
    assert predicate(), "The desktop operation did not finish within the test deadline"


@pytest.fixture
def window(tmp_path, monkeypatch, qt_application):
    monkeypatch.setattr(desktop, "AudioEngine", FakeAudioEngine)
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


def seed_clip(window, name="测试片段", seconds=3.0, frequency=330.0):
    positions = np.arange(round(seconds * RATE)) / RATE
    data = (0.3 * np.sin(2 * np.pi * frequency * positions)).astype(np.float32)[:, None]
    path = window.library.new_path()
    save_audio(path, data, RATE)
    return window.library.add(path, name, len(data), RATE), data


def select_loaded(window, clip, application):
    window._populate_library(selected=clip.id)
    drain_until(application, lambda: window.audio is not None and not window.jobs)


def defer_jobs(window, monkeypatch):
    pending = []

    def run(function, callback, progress=None):
        pending.append((function, callback, progress))
        return SimpleNamespace(signals=desktop.JobSignals())

    monkeypatch.setattr(window, "_run", run)
    return pending


def finish_job(pending, index=0):
    function, callback, _ = pending.pop(index)
    try:
        result = function()
    except Exception as error:
        callback(None, str(error))
    else:
        callback(result, "")


def test_initial_device_choices_prefer_physical_capture_and_virtual_output(window):
    assert window.source_combo.currentData() == 110
    assert window.output_combo.currentData() == 20
    assert window.mic_combo.currentData() == 30
    assert window.mic_combo.count() == 1
    assert window.engine.output_stops == 0
    assert window.engine.route_calls == []
    assert not window.preview_button.isEnabled()
    assert not window.engine.replay_enabled
    assert window.voice_mode.currentData() == "stereo"


def test_requested_header_connection_button_is_removed(window):
    assert "连接语音软件" not in [button.text() for button in window.findChildren(QPushButton)]


def test_voice_channel_choice_is_saved_and_restored(window, qt_application):
    window.voice_mode.setCurrentIndex(window.voice_mode.findData("right"))
    assert window.library.settings["voice_mode"] == "right"
    reopened = desktop.MainWindow(window.library.root, enable_capture=False)
    reopened.timer.stop()
    try:
        assert reopened.voice_mode.currentData() == "right"
    finally:
        reopened.close()
        reopened.deleteLater()
        qt_application.processEvents()


def test_background_completion_is_dispatched_on_the_gui_thread(window, qt_application):
    gui_thread = get_ident()
    completed = []
    window._run(get_ident, lambda result, error: completed.append((result, get_ident(), error)))
    drain_until(qt_application, lambda: bool(completed))
    worker_thread, callback_thread, error = completed[0]
    assert worker_thread != gui_thread
    assert callback_thread == gui_thread
    assert error == ""
    assert not window.jobs


def test_waveform_envelope_is_computed_once_in_worker_and_reused_on_gui(window, monkeypatch, qt_application):
    clip, _ = seed_clip(window)
    gui_thread = get_ident()
    envelope_calls = []
    wave_calls = []
    original_envelope = desktop.waveform_envelope
    original_set_audio = window.wave.set_audio

    def envelope(audio):
        assert get_ident() != gui_thread, "Waveform reduction must not block the GUI thread"
        peaks = original_envelope(audio)
        envelope_calls.append((get_ident(), peaks))
        return peaks

    def set_audio(audio, rate, peaks=None):
        wave_calls.append((get_ident(), peaks))
        original_set_audio(audio, rate, peaks)

    monkeypatch.setattr(desktop, "waveform_envelope", envelope)
    monkeypatch.setattr(window.wave, "set_audio", set_audio)
    select_loaded(window, clip, qt_application)
    assert len(envelope_calls) == len(wave_calls) == 1
    assert wave_calls[0][0] == gui_thread
    assert wave_calls[0][1] is envelope_calls[0][1]
    assert window.wave.peaks is envelope_calls[0][1]


def test_subtitle_click_and_shift_selection_choose_original_audio_ranges(window, qt_application):
    clip, _ = seed_clip(window)
    clip.subtitles = [
        {"start": 0.25, "end": 0.75, "text": "第一句话"},
        {"start": 1.1, "end": 1.65, "text": "第二句话"},
        {"start": 2.0, "end": 2.6, "text": "第三句话"},
    ]
    select_loaded(window, clip, qt_application)
    rect = window.subtitles.visualItemRect(window.subtitles.item(1, 2))
    QTest.mouseClick(window.subtitles.viewport(), Qt.LeftButton, Qt.NoModifier, rect.center())
    assert window.start_spin.value() == pytest.approx(1.1)
    assert window.end_spin.value() == pytest.approx(1.65)
    rect = window.subtitles.visualItemRect(window.subtitles.item(2, 2))
    QTest.mouseClick(window.subtitles.viewport(), Qt.LeftButton, Qt.ShiftModifier, rect.center())
    assert window.start_spin.value() == pytest.approx(1.1)
    assert window.end_spin.value() == pytest.approx(2.6)
    assert window.wave.start == pytest.approx(1.1)
    assert window.wave.end == pytest.approx(2.6)


def test_hidden_subtitle_rows_do_not_expand_selected_range(window, qt_application):
    clip, _ = seed_clip(window)
    clip.subtitles = [
        {"start": 0.1, "end": 0.5, "text": "保留"},
        {"start": 2.0, "end": 2.5, "text": "隐藏"},
    ]
    select_loaded(window, clip, qt_application)
    window.subtitles.selectAll()
    window.subtitle_search.setText("保留")
    window._subtitle_selection()
    assert window.start_spin.value() == pytest.approx(0.1)
    assert window.end_spin.value() == pytest.approx(0.5)


def test_older_async_load_cannot_replace_a_newer_selection(window, monkeypatch):
    first, _ = seed_clip(window, "先选的片段")
    second, second_audio = seed_clip(window, "后选的片段", seconds=1.5, frequency=550)
    pending = defer_jobs(window, monkeypatch)
    window._populate_library(selected=first.id)
    window._populate_library(selected=second.id)
    assert len(pending) == 2
    finish_job(pending, 1)
    assert window.clip.id == second.id
    np.testing.assert_allclose(window.audio, second_audio, atol=2e-7)
    finish_job(pending, 0)
    assert window.clip.id == second.id
    assert window.clip_title.text() == second.name
    assert window.wave.duration == pytest.approx(1.5)
    np.testing.assert_allclose(window.audio, second_audio, atol=2e-7)


def test_play_pipeline_freezes_clip_range_effects_and_loop_at_click(window, monkeypatch, qt_application):
    clip, _ = seed_clip(window)
    select_loaded(window, clip, qt_application)
    window.start_spin.setValue(0.4)
    window.end_spin.setValue(1.6)
    window.reverse.setChecked(True)
    window.pitch.setValue(5)
    window.speed.setValue(1.5)
    window.gain.setValue(-6)
    window.loop.setChecked(True)
    source = window.audio[round(0.4 * RATE):round(1.6 * RATE)].copy()
    expected = process_audio(source, RATE, EffectSettings(reverse=True, semitones=5, speed=1.5, gain_db=-6))
    pending = defer_jobs(window, monkeypatch)
    window._play(preview=False)
    window.start_spin.setValue(0.8)
    window.end_spin.setValue(2.2)
    window.reverse.setChecked(False)
    window.pitch.setValue(-9)
    window.speed.setValue(0.5)
    window.gain.setValue(6)
    window.loop.setChecked(False)
    finish_job(pending)
    rendered, rate, loop = window.engine.play_calls[-1]
    assert rate == RATE
    assert loop is True
    np.testing.assert_allclose(rendered, expected, atol=1e-6)
    assert window.route == (20, None)


def test_stopped_processing_job_cannot_restart_playback(window, monkeypatch, qt_application):
    clip, _ = seed_clip(window)
    select_loaded(window, clip, qt_application)
    pending = defer_jobs(window, monkeypatch)
    window._play(False)
    window._stop()
    finish_job(pending)
    assert window.engine.play_calls == []
    assert window.started_at == 0


def test_reverse_playback_cursor_uses_saved_range_and_direction(window, monkeypatch, qt_application):
    clip, _ = seed_clip(window)
    select_loaded(window, clip, qt_application)
    window.start_spin.setValue(0.5)
    window.end_spin.setValue(2.5)
    window.reverse.setChecked(True)
    pending = defer_jobs(window, monkeypatch)
    window._play(False)
    window.start_spin.setValue(1.0)
    window.end_spin.setValue(3.0)
    window.reverse.setChecked(False)
    finish_job(pending)
    assert window.wave.cursor == pytest.approx(2.5)
    monkeypatch.setattr(desktop.time, "monotonic", lambda: window.started_at + window.played_duration * 0.25)
    window._tick()
    assert window.wave.cursor == pytest.approx(2.0)


def test_loop_cursor_uses_loop_state_at_play_click(window, monkeypatch, qt_application):
    clip, _ = seed_clip(window)
    select_loaded(window, clip, qt_application)
    window.start_spin.setValue(0.5)
    window.end_spin.setValue(2.5)
    window.loop.setChecked(True)
    pending = defer_jobs(window, monkeypatch)
    window._play(False)
    window.loop.setChecked(False)
    finish_job(pending)
    monkeypatch.setattr(desktop.time, "monotonic", lambda: window.started_at + window.played_duration * 1.25)
    window._tick()
    assert window.wave.cursor == pytest.approx(1.0)


def test_preview_and_stop_keep_the_live_microphone_route(window, monkeypatch, qt_application):
    clip, _ = seed_clip(window)
    select_loaded(window, clip, qt_application)
    window.mix_mic.setChecked(True)
    assert window.route == (20, 30)
    voice_routes = list(window.engine.route_calls)
    voice_stops = window.engine.output_stops
    pending = defer_jobs(window, monkeypatch)
    window._play(preview=True)
    finish_job(pending)
    assert window.route == (20, 30)
    assert window.preview_engine is not window.engine
    assert window.preview_engine.route_calls[-1] == (10, None, 1.0)
    assert window.preview_engine.playing
    assert not window.engine.play_calls
    assert window.engine.route_calls == voice_routes
    assert window.engine.output_stops == voice_stops
    window._stop()
    assert window.route == (20, 30)
    assert window.engine.route_calls == voice_routes
    assert not window.preview_engine.playing
    window.mix_mic.setChecked(False)
    assert window.route is None
    assert window.engine.output_stops >= 2


@pytest.mark.parametrize("mode", ["stereo", "mono", "left", "right"])
def test_voice_channel_mode_only_changes_send_and_is_frozen_at_click(window, monkeypatch, qt_application, tmp_path, mode):
    positions = np.arange(RATE) / RATE
    source = np.column_stack((
        0.2 * np.sin(2 * np.pi * 330 * positions),
        0.5 * np.sin(2 * np.pi * 550 * positions),
    )).astype(np.float32)
    path = window.library.new_path()
    save_audio(path, source, RATE)
    clip = window.library.add(path, "立体声音频", len(source), RATE)
    select_loaded(window, clip, qt_application)
    expected_original = process_audio(window.audio, RATE, EffectSettings())
    if mode == "stereo":
        expected_sent = expected_original
    elif mode == "mono":
        expected_sent = np.repeat(expected_original.mean(axis=1, keepdims=True), 2, axis=1)
    else:
        selected_channel = 0 if mode == "left" else 1
        expected_sent = np.repeat(expected_original[:, selected_channel:selected_channel + 1], 2, axis=1)
    pending = defer_jobs(window, monkeypatch)
    window.voice_mode.setCurrentIndex(window.voice_mode.findData(mode))
    window._play(preview=False)
    # A choice changed while queued applies to the next play, not this job.
    changed_mode = "right" if mode == "left" else "left"
    window.voice_mode.setCurrentIndex(window.voice_mode.findData(changed_mode))
    finish_job(pending)
    np.testing.assert_allclose(window.engine.play_calls[-1][0], expected_sent, atol=2e-7)

    window._play(preview=True)
    finish_job(pending)
    np.testing.assert_allclose(window.preview_engine.play_calls[-1][0], expected_original, atol=2e-7)

    destination = tmp_path / f"original-{mode}.wav"
    monkeypatch.setattr(desktop.QFileDialog, "getSaveFileName", lambda *args: (str(destination), "WAV"))
    window._export()
    finish_job(pending)
    exported, rate = load_audio(destination)
    assert rate == RATE
    np.testing.assert_allclose(exported, expected_original, atol=2e-7)
    assert window.render_cache.misses == 1
    assert window.render_cache.hits == 2


def test_repeated_render_uses_cache_and_parameter_changes_recalculate(window, monkeypatch, qt_application):
    clip, _ = seed_clip(window, seconds=0.5)
    select_loaded(window, clip, qt_application)
    calls = []
    original_process = desktop.process_audio

    def process(audio, rate, settings):
        calls.append((audio.shape, settings))
        return original_process(audio, rate, settings)

    monkeypatch.setattr("sounddeck.rvc_service.process_audio", process)
    first, rate = window._render_function()()
    repeated, repeated_rate = window._render_function()()
    assert first is repeated
    assert rate == repeated_rate == RATE
    assert len(calls) == 1
    # Selecting the same immutable library clip also retains the cached render.
    select_loaded(window, clip, qt_application)
    assert window._render_function()()[0] is first
    assert len(calls) == 1
    changes = (
        lambda: window.pitch.setValue(2),
        lambda: window.speed.setValue(1.1),
        lambda: window.reverse.setChecked(True),
        lambda: window.preset.setCurrentText("电话"),
        lambda: window.gain.setValue(-3),
        lambda: window.start_spin.setValue(0.1),
        lambda: window.end_spin.setValue(0.4),
    )
    for expected_calls, change in enumerate(changes, start=2):
        change()
        rendered, _ = window._render_function()()
        assert len(calls) == expected_calls
        assert window._render_function()()[0] is rendered
        assert len(calls) == expected_calls


def test_overload_hint_reports_attenuation_and_clears_when_levels_recover(window):
    window.engine.limiter_gain = 0.5
    window._tick()
    assert "6.0 dB" in window.mix_warning.text()
    assert "调低片段或麦克风音量" in window.mix_warning.text()
    window.engine.limiter_gain = 1.0
    window._tick()
    assert window.mix_warning.text() == ""


def test_replay_snapshot_is_captured_at_hotkey_time_before_worker_runs(window, monkeypatch):
    pending = defer_jobs(window, monkeypatch)
    window.engine.replay_enabled = True
    old_audio, rate = window.engine.current_snapshot
    window._on_hotkey("replay")
    assert window.engine.snapshot_calls == 1
    assert window.engine.saved_snapshots == []
    assert not window.replay_button.isEnabled()
    window.engine.current_snapshot = (np.full((RATE * 2, 1), 0.8, dtype=np.float32), RATE)
    finish_job(pending)
    saved = window.engine.saved_snapshots[-1]
    np.testing.assert_array_equal(saved[0], old_audio)
    assert saved[1] == rate
    assert window.replay_button.isEnabled()
    assert len(window.library.clips) == 1
    assert window.library.clips[0].duration == pytest.approx(1)
    decoded, decoded_rate = load_audio(window.library.path(window.library.clips[0]))
    assert decoded_rate == RATE
    np.testing.assert_allclose(decoded, old_audio, atol=2e-7)
    finish_job(pending)  # The saved library entry is loaded as another async job.
    assert window.audio.shape == old_audio.shape


def test_transcription_worker_can_begin_before_run_returns(window, monkeypatch, qt_application):
    clip, _ = seed_clip(window)
    select_loaded(window, clip, qt_application)
    calls = []
    failure = []

    def transcribe(path, **kwargs):
        calls.append((path, kwargs))
        kwargs["progress"](40, "测试进度")
        return [Subtitle(0.2, 0.8, "识别结果")]

    def inline_run(function, callback, progress=None):
        # The worker is allowed to begin before _run returns the Job instance.
        try:
            result = function()
        except Exception as error:
            failure.append(error)
        else:
            callback(result, "")
        return SimpleNamespace(signals=desktop.JobSignals())

    monkeypatch.setattr(desktop, "transcribe", transcribe)
    monkeypatch.setattr(window, "_run", inline_run)
    window._transcribe()
    assert failure == []
    assert len(calls) == 1
    assert clip.subtitles == [{"start": 0.2, "end": 0.8, "text": "识别结果"}]
    assert not window.asr_running
    assert window.transcribe_button.isEnabled()


def test_offscreen_desktop_layout_renders_to_review_image(window, qt_application):
    clip, _ = seed_clip(window, "即时重放 · 游戏声音", seconds=8)
    clip.subtitles = [
        {"start": 0.5, "end": 2.0, "text": "保存刚刚听到的电脑声音。"},
        {"start": 2.1, "end": 4.2, "text": "点击字幕，选择需要播放的片段。"},
        {"start": 4.5, "end": 7.0, "text": "可以倒放、升降调，再播放到语音。"},
    ]
    select_loaded(window, clip, qt_application)
    rect = window.subtitles.visualItemRect(window.subtitles.item(1, 2))
    QTest.mouseClick(window.subtitles.viewport(), Qt.LeftButton, Qt.NoModifier, rect.center())
    window.mix_mic.setChecked(True)
    window.engine.replay_enabled = True
    window.engine.replay_seconds = 47.0
    window._tick()
    window._status("已载入游戏声音 · 点击字幕选段，或使用快捷键保存最近一分钟。")
    qt_application.processEvents()
    path = Path(__file__).resolve().parents[3] / "work" / "ui.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    assert window.grab().save(str(path), "PNG")
    assert path.stat().st_size > 10_000


def test_editor_widgets_do_not_overlap_at_initial_window_size(window, qt_application):
    qt_application.processEvents()
    panel = window.wave.parentWidget()
    wave_bottom = window.wave.mapTo(panel, QPoint(0, window.wave.height())).y()
    range_top = window.start_spin.mapTo(panel, QPoint(0, 0)).y()
    assert wave_bottom <= range_top, f"Waveform ends at {wave_bottom}, range controls start at {range_top}"
    # Subtitles live on their own tab since 0.5.1; a hidden page has no layout yet.
    window.edit_tabs.setCurrentWidget(next(window.edit_tabs.widget(i) for i in range(window.edit_tabs.count())
                                           if window.edit_tabs.widget(i).isAncestorOf(window.subtitles)))
    qt_application.processEvents()
    table_bottom = window.subtitles.mapTo(panel, QPoint(0, window.subtitles.height())).y()
    status_top = window.asr_status.mapTo(panel, QPoint(0, 0)).y()
    assert table_bottom <= status_top, f"Subtitle table ends at {table_bottom}, status begins at {status_top}"
