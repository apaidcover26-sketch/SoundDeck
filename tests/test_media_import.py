"""Importing the sound of video files and extra audio formats, by dialog or drag and drop."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from fractions import Fraction
from pathlib import Path
from time import monotonic

import av
import numpy as np
import pytest
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import QApplication

from sounddeck import app as desktop
from sounddeck.effects import SUPPORTED_EXTENSIONS, load_audio


def make_media(path: Path, seconds=1.5, rate=44100, layout="stereo", video=True, audio=True):
    """Write a small real file with FFmpeg: a 440 Hz tone, optionally with a video track."""
    with av.open(str(path), "w") as container:
        sound = container.add_stream("aac", rate=rate, layout=layout) if audio else None
        picture = None
        if video:
            picture = container.add_stream("mpeg4", rate=10)
            picture.width, picture.height, picture.pix_fmt = 64, 48, "yuv420p"
            for index in range(int(seconds * 10)):
                frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), index * 10 % 255, np.uint8), format="rgb24")
                for packet in picture.encode(frame):
                    container.mux(packet)
            for packet in picture.encode():
                container.mux(packet)
        if sound is not None:
            channels = 1 if layout == "mono" else (6 if layout == "5.1" else 2)
            total = int(seconds * rate)
            tone = (0.4 * np.sin(2 * np.pi * 440 * np.arange(total) / rate)).astype(np.float32)
            for start in range(0, total, 1024):
                block = np.repeat(tone[None, start:start + 1024], channels, axis=0)
                frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(block), format="fltp", layout=layout)
                frame.sample_rate = rate
                frame.pts = start
                frame.time_base = Fraction(1, rate)
                for packet in sound.encode(frame):
                    container.mux(packet)
            for packet in sound.encode():
                container.mux(packet)
    return path


def test_video_sound_track_is_decoded_like_audio(tmp_path):
    audio, rate = load_audio(make_media(tmp_path / "clip.mp4"))
    assert rate == 44100 and audio.shape[1] == 2 and audio.dtype == np.float32
    assert abs(len(audio) / rate - 1.5) < 0.1
    middle = audio[len(audio) // 4: 3 * len(audio) // 4, 0]
    spectrum = np.abs(np.fft.rfft(middle))
    assert abs(np.argmax(spectrum) * rate / len(middle) - 440) < 5
    assert 0.2 < np.abs(middle).max() <= 1.0


@pytest.mark.parametrize("layout, channels", [("mono", 1), ("5.1", 2)])
def test_channel_layouts_become_mono_or_stereo(tmp_path, layout, channels):
    audio, _ = load_audio(make_media(tmp_path / "clip.mkv", layout=layout))
    assert audio.shape[1] == channels


def test_audio_only_container_formats(tmp_path):
    audio, rate = load_audio(make_media(tmp_path / "song.m4a", video=False))
    assert rate == 44100 and len(audio) > rate


def test_video_without_sound_is_explained(tmp_path):
    with pytest.raises(ValueError, match="没有声音"):
        load_audio(make_media(tmp_path / "silent.mp4", audio=False))


def test_unreadable_and_unknown_files_are_rejected(tmp_path):
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video at all" * 100)
    with pytest.raises(ValueError):
        load_audio(broken)
    with pytest.raises(ValueError, match="支持"):
        load_audio(tmp_path / "notes.txt")
    assert {".mp4", ".mkv", ".mov", ".m4a", ".wav"} <= SUPPORTED_EXTENSIONS


@pytest.fixture(scope="module")
def qt_application():
    application = QApplication.instance() or QApplication([])
    application.setStyleSheet(desktop.STYLE)
    return application


@pytest.fixture
def window(tmp_path, qt_application, monkeypatch):
    class NoAudio:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("no audio in tests")

    monkeypatch.setattr(desktop, "AudioEngine", NoAudio)
    created = desktop.MainWindow(tmp_path / "data", enable_capture=False)
    created.resize(1190, 940)
    created.show()
    qt_application.processEvents()
    yield created
    created.close()


def drag_files(window, target, paths):
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(path)) for path in paths])
    point = QPointF(target.rect().center())
    enter = QDragEnterEvent(point.toPoint(), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    QApplication.sendEvent(target, enter)
    drop = QDropEvent(point, Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    QApplication.sendEvent(target, drop)
    return enter, drop


def wait_for(qt_application, predicate, timeout=20):
    deadline = monotonic() + timeout
    while not predicate():
        if monotonic() > deadline:
            raise AssertionError("import did not finish")
        qt_application.processEvents()


def test_dropping_a_video_anywhere_imports_and_selects_it(window, tmp_path, qt_application):
    video = make_media(tmp_path / "队友名场面.mp4")
    note = tmp_path / "readme.txt"
    note.write_text("x")
    # Dropped on the search box: the window takes it instead of the box
    # inserting the path as text.
    enter, drop = drag_files(window, window.search, [video, note])
    assert enter.isAccepted() and drop.isAccepted()
    assert window.search.text() == ""
    assert not window.drop_overlay.isVisible()
    assert "跳过" in window.status.text()
    wait_for(qt_application, lambda: window.clip is not None and window.audio is not None)
    assert window.clip.name == "队友名场面"
    assert abs(window.clip.duration - 1.5) < 0.1
    assert window.list.currentItem().data(Qt.UserRole) == window.clip.id
    assert window.library.path(window.clip).suffix == ".wav"


def test_drag_of_unsupported_files_is_left_alone(window, tmp_path, qt_application):
    note = tmp_path / "readme.txt"
    note.write_text("x")
    enter, _ = drag_files(window, window.wave, [note])
    assert not enter.isAccepted()
    assert not window.drop_overlay.isVisible()
    qt_application.processEvents()
    assert not window.library.clips


def test_overlay_shows_while_dragging(window, tmp_path, qt_application):
    video = make_media(tmp_path / "a.mp4", seconds=0.5)
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(video)), QUrl.fromLocalFile(str(video))])
    enter = QDragEnterEvent(window.wave.rect().center(), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    QApplication.sendEvent(window.wave, enter)
    assert window.drop_overlay.isVisible()
    assert "2 个文件" in window.drop_overlay.text
    assert window.drop_overlay.geometry() == window.rect()
