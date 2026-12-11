"""Selection controls follow actual playback, including finite echo tails.

The Qt window uses synthetic clips and the existing fake device/key backends.
No physical recording, playback or system hotkey registration takes place.
"""

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QPushButton, QScrollArea

from sounddeck import app as desktop
from test_app import drain_until, qt_application, seed_clip, select_loaded
from test_features_v03 import feature_window


def test_waveform_left_shift_left_and_right_click_have_separate_selection_actions(feature_window, qt_application):
    window = feature_window
    clip, _ = seed_clip(window, seconds=4)
    select_loaded(window, clip, qt_application)
    window.start_spin.setValue(0.2)
    window.end_spin.setValue(3.9)
    start_seek = QSignalSpy(window.wave.seek)
    end_seek = QSignalSpy(window.wave.end_seek)
    QTest.mouseClick(window.wave, Qt.LeftButton, Qt.NoModifier,
                     QPoint(window.wave.width() // 4, window.wave.height() // 2))
    assert start_seek.count() == 1
    assert end_seek.count() == 0
    assert window.start_spin.value() == pytest.approx(1.0, abs=0.02)
    assert window.end_spin.value() == pytest.approx(3.9)
    start = window.start_spin.value()
    QTest.mouseClick(window.wave, Qt.LeftButton, Qt.ShiftModifier,
                     QPoint(3 * window.wave.width() // 4, window.wave.height() // 2))
    assert start_seek.count() == 1
    assert end_seek.count() == 1
    assert window.start_spin.value() == start
    assert window.end_spin.value() == pytest.approx(3.0, abs=0.02)
    before = (window.start_spin.value(), window.end_spin.value())
    QTest.mouseClick(window.wave, Qt.RightButton, Qt.NoModifier,
                     QPoint(window.wave.width() // 2, window.wave.height() // 2))
    assert start_seek.count() == end_seek.count() == 1
    assert (window.start_spin.value(), window.end_spin.value()) == before


def test_invalid_selection_end_leaves_both_endpoints_untouched(feature_window, qt_application):
    window = feature_window
    assert not window._set_selection_end(1.0)
    clip, _ = seed_clip(window, seconds=4)
    select_loaded(window, clip, qt_application)
    window.start_spin.setValue(1.0)
    window.end_spin.setValue(3.0)
    before = (window.start_spin.value(), window.end_spin.value())
    for invalid in (0.2, 1.0, 1.01):
        assert not window._set_selection_end(invalid)
        assert (window.start_spin.value(), window.end_spin.value()) == before
    assert window._set_selection_end(1.02)
    assert window.start_spin.value() == before[0]
    assert window.end_spin.value() == pytest.approx(1.02)
    assert window._set_selection_end(2.4)
    assert window.start_spin.value() == before[0]
    assert window.end_spin.value() == pytest.approx(2.4)


def test_window_end_shortcut_and_button_are_disabled_until_audio_loads(feature_window, qt_application):
    window = feature_window
    assert not window.end_here_button.isEnabled()
    assert not window.end_shortcut.isEnabled()
    assert window.end_shortcut.context() == Qt.WindowShortcut
    assert window.end_shortcut.key().toString() == "Alt+]"
    clip, _ = seed_clip(window)
    select_loaded(window, clip, qt_application)
    assert window.end_here_button.isEnabled()
    assert window.end_shortcut.isEnabled()
    window.start_spin.setValue(0.2)
    window.wave.cursor = 1.7
    window.end_shortcut.activated.emit()
    assert window.start_spin.value() == pytest.approx(0.2)
    assert window.end_spin.value() == pytest.approx(1.7)


@pytest.mark.parametrize("preset,reverse,loop", [
    ("回声", False, False), ("佛祖回声", True, False),
    ("回声", True, True), ("佛祖回声", False, True),
    ("贝利亚音", False, False), ("电音", True, True), ("教堂空间", False, True),
])
def test_echo_playback_progress_reaches_source_end_before_tail_and_handles_reverse_loop(
    feature_window, monkeypatch, qt_application, preset, reverse, loop,
):
    window = feature_window
    clip, _ = seed_clip(window, seconds=4)
    select_loaded(window, clip, qt_application)
    window.start_spin.setValue(1.0)
    window.end_spin.setValue(3.0)
    window.speed.setValue(1.5)
    window.preset.setCurrentText(preset)
    window.reverse.setChecked(reverse)
    window.loop.setChecked(loop)
    window._play(False)
    drain_until(qt_application, lambda: bool(window.engine.play_calls))
    body = window.playback_body_duration
    from sounddeck.preset_catalog import CATALOG
    tail = CATALOG[preset].tail_seconds if preset in CATALOG else 1.2 if preset == "回声" else 2.4
    assert body == pytest.approx(2.0 / 1.5, abs=0.002)
    assert window.played_duration == pytest.approx(body + tail, abs=0.002)
    elapsed = [body * 0.5]
    monkeypatch.setattr(desktop.time, "monotonic", lambda: window.started_at + elapsed[0])
    assert window._current_playback_position() == pytest.approx(2.0, abs=0.01)
    window._tick()
    assert window.wave.cursor == pytest.approx(2.0, abs=0.01)
    elapsed[0] = body + tail * 0.5
    endpoint = 1.0 if reverse else 3.0
    assert window._current_playback_position() == pytest.approx(endpoint, abs=0.01)
    if loop:
        elapsed[0] = window.played_duration + body * 0.25
        expected = 2.5 if reverse else 1.5
        assert window._current_playback_position() == pytest.approx(expected, abs=0.01)


def test_end_at_cursor_uses_click_time_progress_and_stopped_cursor_stays_frozen(feature_window, monkeypatch, qt_application):
    window = feature_window
    clip, _ = seed_clip(window, seconds=4)
    select_loaded(window, clip, qt_application)
    window.start_spin.setValue(0.5)
    window.end_spin.setValue(3.5)
    window._play(False)
    drain_until(qt_application, lambda: bool(window.engine.play_calls))
    clicked_at = window.started_at + window.playback_body_duration * 0.5
    monkeypatch.setattr(desktop.time, "monotonic", lambda: clicked_at)
    window.wave.cursor = 0.6  # The last timer update is intentionally stale.
    window._end_at_cursor()
    assert window.start_spin.value() == pytest.approx(0.5)
    assert window.end_spin.value() == pytest.approx(2.0, abs=0.01)
    window._stop()
    assert window.wave.cursor == pytest.approx(2.0, abs=0.01)
    monkeypatch.setattr(desktop.time, "monotonic", lambda: clicked_at + 20.0)
    window.end_spin.setValue(3.5)
    window._end_at_cursor()
    assert window.end_spin.value() == pytest.approx(2.0, abs=0.01)


def test_save_selection_control_is_visible_without_scrolling_at_minimum_size(feature_window, qt_application):
    window = feature_window
    window.resize(990, 790)
    clip, _ = seed_clip(window, seconds=4)
    select_loaded(window, clip, qt_application)
    qt_application.processEvents()
    buttons = [button for button in window.findChildren(QPushButton) if button.text() == "收藏选段"]
    assert len(buttons) == 1
    button = buttons[0]
    assert button.isEnabled()
    assert button.isVisible()
    scroll = next(area for area in window.findChildren(QScrollArea)
                  if area.widget() and area.widget().isAncestorOf(button))
    assert scroll.verticalScrollBar().value() == 0
    viewport = scroll.viewport()
    top_left = button.mapTo(viewport, QPoint(0, 0))
    bottom_right = button.mapTo(viewport, QPoint(button.width() - 1, button.height() - 1))
    assert viewport.rect().contains(top_left)
    assert viewport.rect().contains(bottom_right)
