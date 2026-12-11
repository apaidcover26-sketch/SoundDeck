"""User-flow regression checks for saving, finding and triggering sound effects.

Every clip is synthesized and every device/key backend is fake. These tests
never record or play physical devices and never register system hotkeys.
"""

from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Signal, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QPushButton

from sounddeck import app as desktop
from sounddeck.effects import EffectSettings, load_audio, save_audio
from sounddeck.hotkeys import DEFAULT_MODIFIERS
from sounddeck.storage import Library
from test_app import (
    FakeAudioEngine, FakeHotkeys, RATE, defer_jobs, drain_until, finish_job,
    qt_application, seed_clip, select_loaded,
)


class FeatureHotkeys(FakeHotkeys):
    released = Signal(str)

    def clear(self):
        self.bindings.clear()
        self.errors.clear()

    def bind(self, action, key, label, modifiers=DEFAULT_MODIFIERS, hold=False):
        self.unbind(action)
        super().bind(action, key, label)
        return True

    def unbind(self, action):
        self.bindings[:] = [entry for entry in self.bindings if entry[0] != action]
        return True


class FeatureAudioEngine(FakeAudioEngine):
    def __init__(self):
        super().__init__()
        self.snapshot_lengths = []
        self.replay_mark_positions = []

    def snapshot_replay_with_marks(self, seconds):
        self.snapshot_calls += 1
        self.snapshot_lengths.append(seconds)
        audio, rate = self.current_snapshot
        first = max(0, len(audio) - round(seconds * rate))
        marks = [mark - first / rate for mark in self.replay_mark_positions
                 if first / rate <= mark <= len(audio) / rate]
        return (audio[first:].copy(), rate), marks

    def mark_replay(self):
        audio, rate = self.current_snapshot
        self.replay_mark_positions.append(len(audio) / rate)
        return SimpleNamespace(sequence=len(self.replay_mark_positions))


@pytest.fixture
def feature_window(tmp_path, monkeypatch, qt_application):
    monkeypatch.setattr(desktop, "AudioEngine", FeatureAudioEngine)
    monkeypatch.setattr(desktop, "Hotkeys", FeatureHotkeys)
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


def test_subtitle_selection_saves_raw_crop_and_restores_effect_settings(feature_window, monkeypatch, qt_application):
    window = feature_window
    source_clip, _ = seed_clip(window)
    source_clip.subtitles = [{"start": 0.3, "end": 1.4, "text": "这句存成音效"}]
    select_loaded(window, source_clip, qt_application)
    window.subtitles.selectRow(0)
    window._subtitle_selection()
    source = window.audio[round(0.3 * RATE):round(1.4 * RATE)].copy()
    window.reverse.setChecked(True)
    window.pitch.setValue(4)
    window.speed.setValue(1.25)
    window.preset.setCurrentText("电话")
    window.gain.setValue(-4)
    window.normalize.setChecked(True)
    suggested = []

    def accept_name(*args, **kwargs):
        suggested.append(kwargs.get("text", args[4] if len(args) > 4 else ""))
        return "收藏的这句话", True

    monkeypatch.setattr(desktop.QInputDialog, "getText", accept_name)
    window._save_sound_effect()
    drain_until(qt_application, lambda: len(window.library.clips) == 2 and not window.jobs)
    saved = next(clip for clip in window.library.clips if clip.id != source_clip.id)
    assert suggested == ["这句存成音效"]
    assert saved.name == "收藏的这句话"
    assert saved.favorite
    assert saved.duration == pytest.approx(1.1)
    decoded, rate = load_audio(window.library.path(saved))
    assert rate == RATE
    # Store the reversible source slice, rather than permanently burning effects
    # into the WAV and applying them for a second time on the next play.
    np.testing.assert_allclose(decoded, source, atol=2e-7)
    expected_settings = EffectSettings(reverse=True, semitones=4, speed=1.25,
                                       preset="电话", gain_db=-4, normalize=True)
    assert saved.effects == asdict(expected_settings)
    select_loaded(window, source_clip, qt_application)
    select_loaded(window, saved, qt_application)
    assert window.reverse.isChecked()
    assert window.pitch.value() == 4
    assert window.speed.value() == pytest.approx(1.25)
    assert window.preset.currentText() == "电话"
    assert window.gain.value() == -4
    assert window.normalize.isChecked()
    reloaded = Library(window.library.root)
    persisted = next(clip for clip in reloaded.clips if clip.id == saved.id)
    assert persisted.effects == saved.effects
    assert persisted.favorite


def test_cancelling_sound_effect_name_creates_no_clip_or_audio_file(feature_window, monkeypatch, qt_application):
    window = feature_window
    clip, _ = seed_clip(window)
    select_loaded(window, clip, qt_application)
    before_files = set(window.library.sounds.iterdir())
    monkeypatch.setattr(desktop.QInputDialog, "getText", lambda *args, **kwargs: ("", False))
    window._save_sound_effect()
    assert window.library.clips == [clip]
    assert set(window.library.sounds.iterdir()) == before_files
    assert not window.jobs


def test_favorite_button_updates_board_and_persists(feature_window, qt_application):
    window = feature_window
    clip, _ = seed_clip(window)
    select_loaded(window, clip, qt_application)
    assert not clip.favorite
    window.favorite_button.click()
    assert clip.favorite
    assert window.board.count() == 1
    assert Library(window.library.root).clips[0].favorite
    window.favorite_button.click()
    assert not clip.favorite
    assert window.board.count() == 0
    assert not Library(window.library.root).clips[0].favorite


def test_normalization_checkbox_changes_render_and_cache_key(feature_window, monkeypatch, qt_application):
    window = feature_window
    clip, _ = seed_clip(window, seconds=0.7)
    select_loaded(window, clip, qt_application)
    process_calls = []
    original_process = desktop.process_audio

    def record_process(audio, rate, settings):
        process_calls.append(settings)
        return original_process(audio, rate, settings)

    monkeypatch.setattr("sounddeck.rvc_service.process_audio", record_process)
    original, _ = window._render_function()()
    assert window._render_function()()[0] is original
    window.normalize.setChecked(True)
    normalized, _ = window._render_function()()
    assert normalized is not original
    assert not np.allclose(normalized, original)
    assert window._render_function()()[0] is normalized
    assert len(process_calls) == 2
    assert not process_calls[0].normalize
    assert process_calls[1].normalize


def test_global_subtitle_search_finds_matches_in_different_recordings(feature_window, qt_application):
    window = feature_window
    first, _ = seed_clip(window, "第一段录音")
    second, _ = seed_clip(window, "第二段录音")
    other, _ = seed_clip(window, "无匹配录音")
    first.subtitles = [{"start": 0.4, "end": 1.1, "text": "我真服了这件事"}]
    second.subtitles = [{"start": 1.4, "end": 2.2, "text": "今天又说我真服了"}]
    other.subtitles = [{"start": 0.2, "end": 0.8, "text": "另一句话"}]
    window.global_search.setText("我真服了")
    window._search_all_subtitles()
    drain_until(qt_application, lambda: window.global_results.rowCount() == 2 and not window.jobs)
    names = {window.global_results.item(row, 0).text() for row in range(2)}
    texts = {window.global_results.item(row, 2).text() for row in range(2)}
    assert names == {first.name, second.name}
    assert texts == {first.subtitles[0]["text"], second.subtitles[0]["text"]}


def test_late_search_results_cannot_overwrite_a_new_query(feature_window, monkeypatch):
    window = feature_window
    first, _ = seed_clip(window, "苹果录音")
    second, _ = seed_clip(window, "香蕉录音")
    first.subtitles = [{"start": 0.2, "end": 0.6, "text": "苹果"}]
    second.subtitles = [{"start": 1.1, "end": 1.7, "text": "香蕉"}]
    pending = defer_jobs(window, monkeypatch)
    window.global_search.setText("苹果")
    window._search_all_subtitles()
    window.global_search.setText("香蕉")
    window._search_all_subtitles()
    assert len(pending) == 2
    finish_job(pending, 1)
    assert window.global_results.rowCount() == 1
    assert window.global_results.item(0, 0).text() == second.name
    finish_job(pending, 0)
    assert window.global_results.rowCount() == 1
    assert window.global_results.item(0, 0).text() == second.name


def test_search_result_click_locates_the_cue_and_double_click_previews_locally(feature_window, qt_application):
    window = feature_window
    first, _ = seed_clip(window, "当前录音")
    second, _ = seed_clip(window, "搜索命中的录音")
    second.subtitles = [{"start": 0.8, "end": 1.6, "text": "这句用来搜索"}]
    select_loaded(window, first, qt_application)
    window.global_search.setText("用来搜索")
    window._search_all_subtitles()
    drain_until(qt_application, lambda: window.global_results.rowCount() == 1 and not window.jobs)
    window.global_results.itemClicked.emit(window.global_results.item(0, 2))
    drain_until(qt_application, lambda: window.clip.id == second.id and window.audio is not None
                and window.start_spin.value() == pytest.approx(0.8) and not window.jobs)
    assert window.start_spin.value() == pytest.approx(0.8)
    assert window.end_spin.value() == pytest.approx(1.6)
    assert not window.engine.play_calls
    window.global_results.itemDoubleClicked.emit(window.global_results.item(0, 2))
    drain_until(qt_application, lambda: window.preview_engine is not None and bool(window.preview_engine.play_calls))
    assert not window.engine.play_calls
    assert window.preview_engine.route_calls[-1][0] == 10
    rendered, rate, loop = window.preview_engine.play_calls[-1]
    assert len(rendered) == round((1.6 - 0.8) * RATE)
    assert rate == RATE
    assert not loop


def test_latest_controls_preserve_requested_simplified_and_header_preferences(feature_window):
    window = feature_window
    assert "连接语音软件" not in [button.text() for button in window.findChildren(QPushButton)]
    assert [window.replay_length.itemData(index) for index in range(window.replay_length.count())] == [10, 30, 60]
    assert window.library_tabs.count() == 3


@pytest.mark.parametrize("seconds", [10, 30, 60])
def test_replay_length_saves_press_time_snapshot_and_relative_markers(feature_window, monkeypatch, seconds):
    window = feature_window
    pending = defer_jobs(window, monkeypatch)
    window.engine.replay_enabled = True
    window.engine.current_snapshot = (np.full((RATE * 60, 1), 0.15, dtype=np.float32), RATE)
    window.engine.replay_mark_positions = [2.0, 35.0, 55.0, 60.0]
    window.replay_length.setCurrentIndex(window.replay_length.findData(seconds))
    window._save_replay()
    assert window.engine.snapshot_lengths == [seconds]
    assert window.engine.snapshot_calls == 1
    assert window.engine.saved_snapshots == []
    # Audio arriving after the click must never replace the captured history.
    window.engine.current_snapshot = (np.full((RATE * 60, 1), 0.8, dtype=np.float32), RATE)
    window.engine.replay_mark_positions = []
    finish_job(pending)
    clip = window.library.clips[0]
    assert clip.duration == pytest.approx(seconds)
    assert clip.markers == [position - (60 - seconds) for position in (2.0, 35.0, 55.0, 60.0)
                            if position >= 60 - seconds]
    persisted = Library(window.library.root).clips[0]
    assert persisted.markers == clip.markers
    audio, rate = load_audio(window.library.path(clip))
    assert rate == RATE
    assert audio.shape == (RATE * seconds, 1)
    np.testing.assert_allclose(audio, 0.15, atol=2e-7)
    assert not window.engine.recording
    assert window.library.settings.get("replay_length", 60) == seconds
    while pending:
        finish_job(pending)


def test_replay_marker_is_saved_and_jumps_to_the_same_audio_position(feature_window, monkeypatch):
    window = feature_window
    pending = defer_jobs(window, monkeypatch)
    window.engine.replay_enabled = True
    window.engine.current_snapshot = (np.full((RATE * 5, 1), 0.15, dtype=np.float32), RATE)
    window._mark_replay()
    assert window.engine.replay_mark_positions == [5.0]
    window.engine.current_snapshot = (np.full((RATE * 10, 1), 0.15, dtype=np.float32), RATE)
    window._save_replay(10)
    while pending:
        finish_job(pending)
    assert window.clip.markers == [5.0]
    mark_index = window.marker_combo.findData(5.0)
    assert mark_index >= 0
    window.marker_combo.setCurrentIndex(mark_index)
    assert window.start_spin.value() == pytest.approx(2.0)
    assert window.end_spin.value() == pytest.approx(7.0)
    assert window.wave.cursor == pytest.approx(5.0)


def test_custom_clip_shortcut_category_and_hold_are_persisted(feature_window):
    window = feature_window
    # Opt in to the registration path while retaining the fully fake backend.
    window._enable_capture = True
    clip, _ = seed_clip(window)
    window._apply_clip_options(clip, category="游戏台词", shortcut="Ctrl+Alt+K", hold=True, favorite=True)
    persisted = Library(window.library.root).clips[0]
    assert persisted.category == "游戏台词"
    assert persisted.shortcut == "Ctrl+Alt+K"
    assert persisted.hold
    assert persisted.favorite
    assert any(binding[0] == "sound:" + clip.id for binding in window.hotkeys.bindings)


def test_duplicate_clip_shortcut_does_not_replace_existing_options(feature_window):
    window = feature_window
    first, _ = seed_clip(window, "已绑定音效")
    second, _ = seed_clip(window, "准备设置的音效")
    window._apply_clip_options(first, category="原分类", shortcut="Ctrl+Alt+K", hold=False, favorite=True)
    before = asdict(second)
    with pytest.raises(ValueError):
        window._apply_clip_options(second, category="新分类", shortcut="Ctrl+Alt+K", hold=True, favorite=True)
    assert asdict(second) == before
    assert first.shortcut == "Ctrl+Alt+K"
    persisted = Library(window.library.root)
    assert next(clip for clip in persisted.clips if clip.id == second.id).shortcut == ""


def test_busy_system_shortcut_preserves_previous_working_clip_settings(feature_window, monkeypatch):
    window = feature_window
    window._enable_capture = True
    clip, _ = seed_clip(window)
    window._apply_clip_options(clip, category="原分类", shortcut="Ctrl+Alt+K", hold=False, favorite=True)
    previous = asdict(clip)
    previous_bindings = list(window.hotkeys.bindings)
    monkeypatch.setattr(window.hotkeys, "bind", lambda *args, **kwargs: False)
    with pytest.raises(ValueError, match="占用"):
        window._apply_clip_options(clip, category="新分类", shortcut="Ctrl+Alt+L", hold=True, favorite=False)
    assert asdict(clip) == previous
    assert window.hotkeys.bindings == previous_bindings
    assert asdict(Library(window.library.root).clips[0]) == previous


@pytest.mark.parametrize("shortcut", ["Ctrl+Alt+F7", "Ctrl+Alt+F8", "Ctrl+Alt+F9"])
def test_function_keys_reserved_for_replay_and_stop_cannot_be_overridden(feature_window, shortcut):
    window = feature_window
    clip, _ = seed_clip(window)
    previous = asdict(clip)
    with pytest.raises(ValueError):
        window._apply_clip_options(clip, shortcut=shortcut, hold=True, favorite=True)
    assert asdict(clip) == previous


def test_reordered_sound_board_stays_in_that_order_after_reopening(feature_window):
    window = feature_window
    first, _ = seed_clip(window, "第一音效")
    second, _ = seed_clip(window, "第二音效")
    window._apply_clip_options(first, favorite=True)
    window._apply_clip_options(second, favorite=True)
    assert window.board.count() == 2
    second_item = window.board.takeItem(1)
    window.board.insertItem(0, second_item)
    window._board_reordered()
    persisted = Library(window.library.root)
    ordered = sorted((clip for clip in persisted.clips if clip.favorite), key=lambda clip: clip.board_order)
    assert [clip.id for clip in ordered] == [second.id, first.id]
    window._refresh_board()
    assert [window.board.item(index).data(Qt.UserRole) for index in range(2)] == [second.id, first.id]


def test_clip_id_hotkey_stays_with_the_same_sound_after_library_reordering(feature_window, qt_application):
    window = feature_window
    first, first_audio = seed_clip(window, "固定的音效", seconds=1.0, frequency=330)
    second, _ = seed_clip(window, "另一音效", seconds=2.0, frequency=550)
    first.shortcut = "Ctrl+Alt+1"
    select_loaded(window, second, qt_application)
    window.library.clips[:] = [second, first]
    window.library.save()
    # The registered action stores the immutable identifier, not its row index.
    window.hotkeys.activated.emit("sound:" + first.id)
    drain_until(qt_application, lambda: bool(window.engine.play_calls))
    assert window.clip.id == first.id
    assert window.start_spin.value() == 0.0
    assert window.end_spin.value() == pytest.approx(first.duration)
    rendered, rate, loop = window.engine.play_calls[-1]
    assert rendered.shape == first_audio.shape
    assert rate == RATE
    assert not loop


@pytest.mark.parametrize("phase", ["load", "render"])
def test_hold_release_cancels_audio_still_loading_or_rendering(feature_window, monkeypatch, qt_application, phase):
    window = feature_window
    clip, _ = seed_clip(window)
    clip.hold = True
    clip.shortcut = "Ctrl+Alt+1"
    select_loaded(window, clip, qt_application)
    pending = defer_jobs(window, monkeypatch)
    action = "sound:" + clip.id
    window.hotkeys.activated.emit(action)
    assert pending
    if phase == "render" and len(pending) == 1:
        # Finish the load if activation reloads the library selection, then
        # release while processing the effect; either phase must be stoppable.
        if window.audio is None:
            finish_job(pending)
    window.hotkeys.released.emit(action)
    while pending:
        finish_job(pending)
    QTest.qWait(120)
    while pending:
        finish_job(pending)
    qt_application.processEvents()
    assert not window.engine.play_calls
    assert window.started_at == 0


def test_hold_release_stops_the_started_sound(feature_window, qt_application):
    window = feature_window
    clip, _ = seed_clip(window)
    clip.hold = True
    clip.shortcut = "Ctrl+Alt+1"
    select_loaded(window, clip, qt_application)
    action = "sound:" + clip.id
    window.hotkeys.activated.emit(action)
    drain_until(qt_application, lambda: bool(window.engine.play_calls))
    assert window.engine.playing
    window.hotkeys.released.emit(action)
    assert not window.engine.playing
    assert window.engine.clip_stops >= 1


def test_migrated_and_new_shortcuts_keep_their_clip_ids_and_reuse_only_a_deleted_slot(feature_window, monkeypatch):
    window = feature_window
    window._enable_capture = True
    defer_jobs(window, monkeypatch)
    first, _ = seed_clip(window, "旧音效一")
    second, _ = seed_clip(window, "旧音效二")
    window.library.settings.pop("stable_shortcuts", None)
    window._initialize_clip_shortcuts()
    window._bind_clip_hotkeys()
    assert (first.shortcut, second.shortcut) == ("Ctrl+Alt+1", "Ctrl+Alt+2")
    original_keys = {clip.id: clip.shortcut for clip in window.library.clips}
    window.library.clips.reverse()
    window._initialize_clip_shortcuts()
    assert {clip.id: clip.shortcut for clip in window.library.clips} == original_keys

    def add_result(name):
        data = np.full((RATE, 1), 0.1, dtype=np.float32)
        path = window.library.new_path()
        save_audio(path, data, RATE)
        return window._add_result((path, name, data, RATE))

    third = add_result("新导入音效")
    assert third.shortcut == "Ctrl+Alt+3"
    window.library.remove(second)
    window.hotkeys.unbind("sound:" + second.id)
    fourth = add_result("复用空位的音效")
    assert fourth.shortcut == "Ctrl+Alt+2"
    assert first.shortcut == "Ctrl+Alt+1"
    assert third.shortcut == "Ctrl+Alt+3"
    registered_actions = {binding[0] for binding in window.hotkeys.bindings}
    assert {"sound:" + clip.id for clip in (first, third, fourth)} <= registered_actions
    persisted = {clip.id: clip.shortcut for clip in Library(window.library.root).clips}
    assert persisted == {first.id: "Ctrl+Alt+1", third.id: "Ctrl+Alt+3", fourth.id: "Ctrl+Alt+2"}


def test_automatic_shortcut_skips_busy_keys_and_leaves_metadata_empty_if_all_fail(feature_window, monkeypatch):
    window = feature_window
    window._enable_capture = True
    first, _ = seed_clip(window, "尝试自动分配")
    original_bind = window.hotkeys.bind
    attempts = []

    def first_key_busy(action, key, label, modifiers=DEFAULT_MODIFIERS, hold=False):
        attempts.append(label)
        if label == "Ctrl+Alt+1":
            return False
        return original_bind(action, key, label, modifiers, hold)

    monkeypatch.setattr(window.hotkeys, "bind", first_key_busy)
    window._assign_free_shortcut(first)
    assert attempts == ["Ctrl+Alt+1", "Ctrl+Alt+2"]
    assert first.shortcut == "Ctrl+Alt+2"
    assert Library(window.library.root).clips[0].shortcut == "Ctrl+Alt+2"
    second, _ = seed_clip(window, "没有可用快捷键")
    attempts.clear()

    def all_keys_busy(action, key, label, **kwargs):
        attempts.append(label)
        return False

    monkeypatch.setattr(window.hotkeys, "bind", all_keys_busy)
    window._assign_free_shortcut(second)
    assert second.shortcut == ""
    assert "Ctrl+Alt+2" not in attempts
    assert len(attempts) == 8
    persisted = {clip.id: clip.shortcut for clip in Library(window.library.root).clips}
    assert persisted == {first.id: "Ctrl+Alt+2", second.id: ""}


def test_favorite_and_category_edits_preserve_current_effects_until_remembered(feature_window, qt_application):
    window = feature_window
    first, _ = seed_clip(window, "正在调音的音效")
    second, _ = seed_clip(window, "用来切换的音效")
    select_loaded(window, first, qt_application)
    window.reverse.setChecked(True)
    window.pitch.setValue(3)
    window.speed.setValue(1.3)
    window.preset.setCurrentText("电话")
    window.gain.setValue(-5)
    window.normalize.setChecked(True)
    desired = asdict(window._effect_settings())
    audio_reference = window.audio
    version = window.selection_version
    window._toggle_favorite()
    window._apply_clip_options(first, category="聊天台词", shortcut="", hold=False)
    assert window.audio is audio_reference
    assert window.selection_version == version
    assert asdict(window._effect_settings()) == desired
    assert not window.jobs
    window._remember_clip_effects()
    persisted = next(clip for clip in Library(window.library.root).clips if clip.id == first.id)
    assert persisted.effects == desired
    assert persisted.category == "聊天台词"
    assert persisted.favorite
    select_loaded(window, second, qt_application)
    select_loaded(window, first, qt_application)
    assert asdict(window._effect_settings()) == desired
