"""Program preferences, the settings dialog and how the window applies them."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QApplication

from sounddeck import app as desktop
from sounddeck.rvc_backend import RVCConfig
from sounddeck.rvc_service import RvcService, default_runtime
from sounddeck.settings_ui import AppSettings, SettingsDialog, make_app_icon
from sounddeck.storage import Library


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
    created = desktop.MainWindow(tmp_path, enable_capture=False)
    yield created
    created.close()


def test_saved_preferences_survive_bad_or_missing_values():
    assert AppSettings.from_dict(None) == AppSettings()
    restored = AppSettings.from_dict({"gpu_priority": False, "live_hop_ms": 240, "close_to_tray": "yes",
                                      "tray_icon": 1, "unknown": True})
    assert restored == AppSettings(gpu_priority=False, live_hop_ms=240)
    # Only block lengths the worker accepts are kept.
    assert AppSettings.from_dict({"live_hop_ms": 150}).live_hop_ms == 160
    assert AppSettings.from_dict(AppSettings(start_in_tray=True).to_dict()).start_in_tray


def test_dialog_returns_choices_and_tray_options_need_the_icon(qt_application):
    dialog = SettingsDialog(AppSettings(close_to_tray=True, minimize_to_tray=True))
    assert dialog.gpu_priority.isChecked() and dialog.live_hop.currentData() == 160
    dialog.gpu_priority.setChecked(False)
    dialog.live_hop.setCurrentIndex(dialog.live_hop.findData(320))
    chosen = dialog.result_settings()
    assert (chosen.gpu_priority, chosen.live_hop_ms, chosen.close_to_tray) == (False, 320, True)
    dialog.tray_icon.setChecked(False)
    assert not dialog.close_to_tray.isEnabled()
    hidden = dialog.result_settings()
    assert not (hidden.tray_icon or hidden.close_to_tray or hidden.minimize_to_tray or hidden.start_in_tray)


def test_icon_is_drawn_at_tray_and_taskbar_sizes(qt_application):
    icon = make_app_icon()
    assert not icon.isNull()
    assert {16, 32, 256} <= {size.width() for size in icon.availableSizes()}


def test_gpu_priority_switch_reaches_the_worker_configuration():
    assert default_runtime()["live_gpu_priority"] is True
    service = RvcService({"live_gpu_priority": False}, backend_factory=lambda config: None)
    try:
        assert RVCConfig(**service.runtime).to_dict()["live_gpu_priority"] is False
    finally:
        service.close()
    with pytest.raises(ValueError):
        RvcService({"live_gpu_priority": "no"}, backend_factory=lambda config: None)


def test_window_applies_and_persists_settings(window, tmp_path, monkeypatch):
    assert window.app_settings == AppSettings()
    assert window.rvc_service.runtime["live_gpu_priority"] is True
    assert window.rvc_service.live_hop_seconds == pytest.approx(0.16)
    assert window.tray is None  # no tray for windows built without capture

    chosen = AppSettings(gpu_priority=False, live_hop_ms=240, tray_icon=False)

    class Accepting:
        def __init__(self, settings, parent=None):
            pass

        def exec(self):
            return desktop.QDialog.Accepted

        def result_settings(self):
            return chosen

    monkeypatch.setattr(desktop, "SettingsDialog", Accepting)
    window._open_settings()
    assert window.app_settings == chosen
    assert window.rvc_service.runtime["live_gpu_priority"] is False
    assert window.rvc_service.live_hop_seconds == pytest.approx(0.24)
    assert Library(tmp_path).settings["app"] == chosen.to_dict()


def test_live_block_length_follows_the_setting():
    class Streaming:
        info = {}

        def __init__(self, config):
            self.blocks = []

        def load_model(self, settings, cancel=None):
            return self.info

        def stream(self, block, rate, settings, cancel=None, *, reset=False):
            self.blocks.append(len(block))
            return block[:, None], {"silent": False, "seconds": 0.01}

        def close(self):
            pass

    from sounddeck.effects import EffectSettings
    from sounddeck.rvc_models import RvcSettings
    service = RvcService(backend_factory=Streaming)
    try:
        service.live_hop_seconds = 0.24
        live = service.prepare_live("rvc", RvcSettings(model_path="voice.pth"), EffectSettings())
        assert live.stream_hop_seconds == pytest.approx(0.24)
        assert set(live.backend.blocks) == {round(0.24 * 48000)}
        service.live_hop_seconds = 5  # nonsense keeps the default
        assert service.prepare_live("rvc", RvcSettings(model_path="voice.pth"), EffectSettings()).stream_hop_seconds == 0.16
    finally:
        service.close()


def test_close_without_a_tray_still_shuts_down(window):
    window.app_settings = AppSettings(close_to_tray=True)
    event = QCloseEvent()
    window.closeEvent(event)
    # No tray icon exists here, so hiding would leave no way back to the window.
    assert event.isAccepted() and window._closing
