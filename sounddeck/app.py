from __future__ import annotations

import logging
import math
import sys
import time
import uuid
import threading
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QObject, QRunnable, QSize, QStandardPaths, Qt, QThreadPool, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QCursor, QFont, QFontMetrics, QKeySequence, QPainter, QPainterPath, QPen, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout, QHeaderView,
    QInputDialog, QKeySequenceEdit, QLabel, QLineEdit, QListView, QListWidget,
    QListWidgetItem, QMainWindow, QMessageBox, QProgressBar, QPushButton,
    QScrollArea, QSlider, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from .effects import IMPORT_FILTER, PRESETS, SUPPORTED_EXTENSIONS, EffectSettings, load_audio, process_audio, save_audio
from .preset_ui import PresetComboBox
from .preset_catalog import CATALOG
from .engine import AudioEngine, voice_compatible_clip
from .hotkeys import Hotkeys, parse_shortcut, format_shortcut
from .render_cache import RenderCache, waveform_envelope
from .rvc_models import RvcSettings
from .rvc_service import RvcService
from .rvc_ui import RvcUiMixin
from .settings_ui import AppSettings, SettingsDialog, Tray, make_app_icon
from .soundboard import SoundboardList
from .storage import Clip, Library, crop_subtitles, search_subtitle_rows
from .subtitles import Subtitle, export_srt, import_srt, transcribe
from . import __version__


STYLE = """
QMainWindow, QWidget { background:#0b0d14; color:#e8eaf6; font-family:'Microsoft YaHei UI','Segoe UI Symbol'; font-size:13px; }
QDialog { background:#11131d; }
QFrame#panel { background:#131623; border:1px solid #222741; border-radius:14px; }
QFrame#panel QLabel, QFrame#panel QCheckBox { background:transparent; }
QFrame#divider { background:#222741; border:none; max-height:1px; min-height:1px; }
QDialog QLabel, QDialog QCheckBox { background:transparent; }
QLabel#title { font-size:21px; font-weight:700; letter-spacing:1px; color:#ffffff; background:transparent; }
QLabel#version { color:#c4b5fd; background:#231d47; border-radius:9px; padding:2px 9px; font-size:11px; font-weight:600; }
QLabel#muted { color:#8b93b0; }
QLabel#hint { color:#6b7391; font-size:12px; }
QLabel#section { color:#ffffff; font-size:15px; font-weight:600; }
QLabel#group { color:#a9a2ff; font-size:12px; font-weight:700; letter-spacing:1px; }
QLabel#badge { color:#b8c4ff; background:#1b1f3f; border-radius:9px; padding:6px 11px; }
QLabel#status { color:#8b93b0; padding:0 4px; }
QLabel#live { color:#c9d1f5; }
QPushButton { background:#1b1f31; border:1px solid #2b3150; border-radius:8px; padding:7px 14px; min-height:18px; }
QPushButton:hover { background:#252a42; border-color:#414a78; }
QPushButton:pressed { background:#161a29; }
QPushButton:focus { border-color:#8b7bff; }
QPushButton:disabled { color:#555c78; background:#131623; border-color:#1e2238; }
QPushButton#primary { background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #8b5cf6,stop:1 #38a8ff); color:#ffffff; font-weight:700; border:none; padding:8px 15px; }
QPushButton#primary:hover { background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #a17dff,stop:1 #5cbaff); }
QPushButton#primary:pressed { background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #7447e0,stop:1 #2b8fe0); }
QPushButton#primary:disabled { background:#23264a; color:#6a6f98; }
QPushButton#record { color:#ff8f9f; border-color:#5c3046; background:#281a26; }
QPushButton#record:hover { background:#38212f; border-color:#8a4560; }
QPushButton#ghost { background:transparent; border:1px solid #2b3150; color:#b8c0e0; }
QPushButton#ghost:hover { background:#1b1f31; color:#ffffff; }
QComboBox, QLineEdit, QDoubleSpinBox { background:#0a0c13; border:1px solid #262b47; border-radius:8px; padding:6px 9px; min-height:18px; selection-background-color:#4b3fb0; }
QComboBox:hover, QLineEdit:hover, QDoubleSpinBox:hover { border-color:#414a78; }
QComboBox:focus, QLineEdit:focus, QDoubleSpinBox:focus { border-color:#8b7bff; }
QComboBox:disabled, QLineEdit:disabled, QDoubleSpinBox:disabled { color:#555c78; background:#10121c; border-color:#1c2034; }
QWidget#page, QTabWidget QStackedWidget { background:transparent; }
QComboBox QAbstractItemView { background:#131623; border:1px solid #2b3150; selection-background-color:#2f2a6b; outline:none; padding:4px; }
QListWidget, QTableWidget { background:#0d0f18; border:1px solid #222741; border-radius:10px; outline:none; gridline-color:#191d30; alternate-background-color:#10131e; }
QListWidget::item { padding:10px 12px; border-bottom:1px solid #191d30; }
QListWidget::item:hover, QTableWidget::item:hover { background:#171b2c; }
QListWidget::item:selected, QTableWidget::item:selected { background:#2f2a6b; color:#ffffff; }
QTableWidget::item { padding:4px 6px; }
QHeaderView::section { background:#131623; color:#8b93b0; padding:7px 8px; border:none; border-bottom:1px solid #222741; font-weight:600; }
QTableCornerButton::section { background:#131623; border:none; }
QSlider::groove:horizontal { height:4px; background:#262b47; border-radius:2px; }
QSlider::sub-page:horizontal { background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #8b5cf6,stop:1 #38a8ff); border-radius:2px; }
QSlider::handle:horizontal { width:14px; height:14px; margin:-5px 0; border-radius:7px; background:#ffffff; border:none; }
QSlider::handle:horizontal:hover { background:#d9d4ff; }
QProgressBar { border:none; background:#0a0c13; border-radius:5px; text-align:center; height:10px; color:#e8eaf6; }
QProgressBar::chunk { background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #8b5cf6,stop:1 #38a8ff); border-radius:5px; }
QCheckBox { spacing:8px; }
QCheckBox::indicator { width:16px; height:16px; border:1px solid #414a78; border-radius:5px; background:#0a0c13; }
QCheckBox::indicator:hover { border-color:#8b7bff; }
QCheckBox::indicator:checked { background:qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #8b5cf6,stop:1 #38a8ff); border:1px solid #8b7bff; }
QCheckBox:disabled { color:#555c78; }
QToolTip { color:#e8eaf6; background:#1b1f31; border:1px solid #414a78; border-radius:6px; padding:5px 8px; }
QSplitter::handle { background:#0b0d14; width:10px; }
QTabWidget::pane { border:none; }
QTabBar { background:transparent; }
QTabBar::tab { background:transparent; color:#8b93b0; padding:7px 14px; margin-right:4px; border-radius:8px; }
QTabBar::tab:hover { color:#ffffff; background:#1b1f31; }
QTabBar::tab:selected { color:#ffffff; background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #8b5cf6,stop:1 #38a8ff); font-weight:700; }
QScrollArea { background:transparent; border:none; }
QScrollBar:vertical { background:transparent; width:10px; margin:2px; }
QScrollBar::handle:vertical { background:#2b3150; border-radius:4px; min-height:32px; }
QScrollBar::handle:vertical:hover { background:#414a78; }
QScrollBar:horizontal { background:transparent; height:10px; margin:2px; }
QScrollBar::handle:horizontal { background:#2b3150; border-radius:4px; min-width:32px; }
QScrollBar::handle:horizontal:hover { background:#414a78; }
QScrollBar::add-line, QScrollBar::sub-line { width:0; height:0; }
QScrollBar::add-page, QScrollBar::sub-page { background:transparent; }
QMenu { background:#131623; border:1px solid #2b3150; border-radius:8px; padding:5px; }
QMenu::item { padding:6px 22px; border-radius:5px; }
QMenu::item:selected { background:#2f2a6b; }
QMenu::separator { height:1px; background:#222741; margin:4px 8px; }
"""


def clock_text(seconds: float) -> str:
    value = max(0, int(seconds))
    return f"{value // 60:02d}:{value % 60:02d}"


class JobSignals(QObject):
    finished = Signal(str, object, str)
    progress = Signal(float, str)


class Job(QRunnable):
    def __init__(self, key: str, function):
        super().__init__()
        self.key, self.function = key, function
        self.signals = JobSignals()

    def run(self):
        try:
            self.signals.finished.emit(self.key, self.function(), "")
        except Exception as exc:
            logging.exception("Background task failed")
            self.signals.finished.emit(self.key, None, str(exc))


class DropOverlay(QWidget):
    """Translucent layer over the window while files are dragged onto it."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.text = ""
        self.detail = ""
        self.hide()

    def show_for(self, count, skipped=0):
        self.text = f"松开即可导入 {count} 个文件" if count > 1 else "松开即可导入"
        self.detail = "视频只取声音，导入后自动选中"
        if skipped:
            self.detail += f"；另有 {skipped} 个不支持的文件会跳过"
        self.setGeometry(self.parentWidget().rect())
        self.raise_()
        self.show()
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(11, 13, 20, 236))
        frame = self.rect().adjusted(18, 18, -18, -18)
        pen = QPen(QColor("#8b7bff"), 2.5, Qt.DashLine)
        painter.setPen(pen)
        painter.drawRoundedRect(frame, 18, 18)
        title = QFont(self.font())
        title.setPointSize(20)
        title.setBold(True)
        painter.setFont(title)
        painter.setPen(QColor("#ffffff"))
        upper = frame.adjusted(0, 0, 0, -frame.height() // 2 + 6)
        painter.drawText(upper, Qt.AlignHCenter | Qt.AlignBottom, self.text)
        small = QFont(self.font())
        small.setPointSize(11)
        painter.setFont(small)
        painter.setPen(QColor("#b8c0e0"))
        lower = frame.adjusted(0, frame.height() // 2 + 10, 0, 0)
        painter.drawText(lower, Qt.AlignHCenter | Qt.AlignTop, self.detail)


class Waveform(QWidget):
    seek = Signal(float)
    end_seek = Signal(float)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(118)
        self.peaks = np.array([], dtype=np.float32)
        self.duration = 0.0
        self.start, self.end = 0.0, 0.0
        self.cursor = 0.0
        self.markers = []

    def set_audio(self, audio, rate, peaks=None):
        self.duration = len(audio) / rate
        self.peaks = waveform_envelope(audio) if peaks is None else peaks
        self.cursor = 0.0
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#0a0c13"))
        w, h = self.width(), self.height()
        if not len(self.peaks) or self.duration <= 0:
            painter.setPen(QColor("#6b7391"))
            painter.drawText(self.rect(), Qt.AlignCenter, "导入音频，或保存最近一分钟")
            return
        left, right = w * self.start / self.duration, w * self.end / self.duration
        painter.fillRect(int(left), 0, max(1, int(right - left)), h, QColor("#22265a"))
        painter.setPen(QPen(QColor("#8f8cff"), 1.2))
        path = QPainterPath()
        for i, peak in enumerate(self.peaks):
            x = i * w / len(self.peaks)
            amplitude = float(peak) * (h / 2 - 10)
            path.moveTo(x, h / 2 - amplitude)
            path.lineTo(x, h / 2 + amplitude)
        painter.drawPath(path)
        painter.setPen(QPen(QColor("#c4b5fd"), 2))
        painter.drawLine(int(left), 0, int(left), h)
        painter.drawLine(int(right), 0, int(right), h)
        painter.setPen(QPen(QColor("#ffc77b"), 1, Qt.DashLine))
        for marker in self.markers:
            marker_x = int(w * marker / self.duration)
            painter.drawLine(marker_x, 0, marker_x, h)
        painter.setPen(QPen(QColor("#f5e3aa"), 2))
        x = int(w * min(self.cursor, self.duration) / self.duration)
        painter.drawLine(x, 0, x, h)

    def mousePressEvent(self, event):
        if self.duration > 0 and event.button() == Qt.LeftButton:
            seconds = max(0.0, min(1.0, event.position().x() / max(1, self.width()))) * self.duration
            if event.modifiers() & Qt.ShiftModifier:
                self.end_seek.emit(seconds)
            else:
                self.seek.emit(seconds)
            event.accept()


class MainWindow(QMainWindow, RvcUiMixin):
    def __init__(self, data_root: Path | None = None, enable_capture: bool = True):
        super().__init__()
        self.setWindowTitle(f"SoundDeck {__version__} · 录音 / 即时重放 / 音效板")
        self.resize(1190, 940)
        self.setMinimumSize(990, 790)
        root = data_root or Path(QStandardPaths.writableLocation(QStandardPaths.AppLocalDataLocation))
        self.library = Library(root)
        self.render_cache = RenderCache()
        self._initialize_clip_shortcuts()
        self.engine = None
        self.preview_engine = None
        self.preview_route = None
        self.active_engine = None
        self.clip: Clip | None = None
        self.audio = None
        self.rate = 48000
        self.jobs = {}
        self.job_progress = {}
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(3)
        self.selection_version = 0
        self.play_version = 0
        self.render_cancel = threading.Event()
        self.held_action = None
        self.search_version = 0
        self._rebuilding_board = False
        self.route = None
        self.started_at = 0.0
        self.played_duration = 0.0
        self.playback_body_duration = 0.0
        self.playback_start = 0.0
        self.playback_end = 0.0
        self.playback_reverse = False
        self.playback_loop = False
        self.seen_error = ""
        self.asr_running = False
        self.asr_job_key = None
        self.asr_cancel = threading.Event()
        self.asr_signals = JobSignals()
        self.asr_signals.progress.connect(self._asr_progress)
        self.separation_running = False
        self.separation_job_key = None
        self.separation_cancel = threading.Event()
        self.separation_signals = JobSignals()
        self.separation_signals.progress.connect(self._separation_progress)
        self._closing = False
        self._quitting = False
        self._enable_capture = enable_capture
        self.app_settings = AppSettings.from_dict(self.library.settings.get("app"))
        self.tray = None
        self.setWindowIcon(make_app_icon())
        try:
            self.rvc_service = RvcService(self._rvc_runtime_values())
        except ValueError:
            logging.exception("Saved RVC runtime is invalid; restoring defaults")
            self.rvc_service = RvcService({"live_gpu_priority": self.app_settings.gpu_priority})
        self.rvc_service.live_hop_seconds = self.app_settings.live_hop_ms / 1000
        self._initialize_rvc_ui()
        self._build_ui()
        # Drag audio or video files anywhere onto the window to import them.
        self.drop_overlay = DropOverlay(self)
        self.setAcceptDrops(True)
        QApplication.instance().installEventFilter(self)
        try:
            self.engine = AudioEngine()
            self._refresh_devices()
        except Exception as exc:
            self._status(f"音频设备初始化失败：{exc}")
        self._populate_library()
        self.hotkeys = Hotkeys(self)
        if enable_capture:
            self.hotkeys.bind("replay", 0x77, "Ctrl+Alt+F8")
            self.hotkeys.bind("stop", 0x78, "Ctrl+Alt+F9")
            self.hotkeys.bind("mark", 0x76, "Ctrl+Alt+F7")
            self._bind_clip_hotkeys()
        self.hotkeys.activated.connect(self._on_hotkey)
        if hasattr(self.hotkeys, "released"):
            self.hotkeys.released.connect(self._on_hotkey_released)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(100)
        if self.library.warning:
            QTimer.singleShot(0, lambda: self._error(self.library.warning))
        if self.hotkeys.errors:
            self._status("；".join(self.hotkeys.errors))
        # Tests and the packaged self-check build windows without capture;
        # only a real session owns a tray icon.
        if enable_capture:
            self.tray = Tray(self, self.windowIcon(), self._quit_from_tray)
            self.tray.set_visible(self.app_settings.tray_icon)

    def _rvc_runtime_values(self) -> dict:
        """Saved RVC environment with the program-wide switches applied on top."""
        saved = self.library.settings.get("rvc_runtime")
        values = dict(saved) if isinstance(saved, dict) else {}
        values["live_gpu_priority"] = self.app_settings.gpu_priority
        return values

    def _open_settings(self):
        dialog = SettingsDialog(self.app_settings, self)
        if dialog.exec() != QDialog.Accepted:
            return
        previous, self.app_settings = self.app_settings, dialog.result_settings()
        self.library.settings["app"] = self.app_settings.to_dict()
        self.library.save()
        self.rvc_service.live_hop_seconds = self.app_settings.live_hop_ms / 1000
        if self.tray is not None:
            self.tray.set_visible(self.app_settings.tray_icon)
        live_changed = (previous.gpu_priority, previous.live_hop_ms) != (self.app_settings.gpu_priority, self.app_settings.live_hop_ms)
        if previous.gpu_priority != self.app_settings.gpu_priority:
            try:
                self.rvc_service.configure(self._rvc_runtime_values())
                self.render_cache.clear()
            except Exception as exc:
                self._error(str(exc))
                return
        if live_changed and self.live_mode.currentData() != "off":
            self._status("设置已保存；实时变声的改动在点击「应用模型 / 音效」后生效。")
        else:
            self._status("设置已保存。")

    def _tray_ready(self) -> bool:
        return self.tray is not None and self.app_settings.tray_icon and self.tray.available

    def _quit_from_tray(self):
        self._quitting = True
        self.close()
        if not self._closing:  # a running job refused the close
            self._quitting = False
            self.tray.show_window()

    def changeEvent(self, event):
        super().changeEvent(event)
        if (event.type() == QEvent.WindowStateChange and self.isMinimized()
                and self.app_settings.minimize_to_tray and self._tray_ready()):
            QTimer.singleShot(0, self.hide)

    def _panel(self):
        frame = QFrame()
        frame.setObjectName("panel")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)
        return frame, layout

    def _button(self, text, callback, kind=""):
        button = QPushButton(text)
        if kind:
            button.setObjectName(kind)
        button.clicked.connect(callback)
        return button

    def _label(self, text, kind="muted"):
        label = QLabel(text)
        label.setObjectName(kind)
        return label

    def _tab_page(self):
        page = QWidget()
        page.setObjectName("page")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(2, 12, 2, 2)
        layout.setSpacing(10)
        return page, layout

    def _field(self, text, width=76):
        """Row caption with a fixed width so the controls of stacked rows line up."""
        label = self._label(text)
        label.setFixedWidth(width)
        return label

    def _group(self, layout, text):
        """Thin rule plus a small caption that starts a block of related rows."""
        divider = QFrame()
        divider.setObjectName("divider")
        divider.setFixedHeight(1)
        layout.addSpacing(4)
        layout.addWidget(divider)
        if text:
            layout.addWidget(self._label(text, "group"))

    def _build_ui(self):
        main = QWidget()
        self.setCentralWidget(main)
        layout = QVBoxLayout(main)
        layout.setContentsMargins(18, 12, 18, 10)
        layout.setSpacing(10)
        header = QHBoxLayout()
        header.setSpacing(10)
        header.addWidget(self._label("SoundDeck", "title"))
        header.addWidget(self._label(f"v{__version__}", "version"), 0, Qt.AlignVCenter)
        header.addSpacing(6)
        header.addWidget(self._label("把刚刚听到的声音，变成随手可用的片段。"), 0, Qt.AlignVCenter)
        header.addStretch()
        self.settings_button = self._button("⚙  设置", self._open_settings, "ghost")
        self.settings_button.setToolTip("显卡优先级、延迟、托盘图标等选项")
        header.addWidget(self.settings_button)
        layout.addLayout(header)

        replay_panel, replay = self._panel()
        top = QHBoxLayout()
        self.replay_toggle = QCheckBox("即时重放 · 保留最近 60 秒")
        self.replay_toggle.setChecked(True)
        self.replay_toggle.toggled.connect(self._toggle_replay)
        top.addWidget(self.replay_toggle)
        top.addStretch()
        self.replay_status = self._label("等待设备", "badge")
        top.addWidget(self.replay_status)
        self.replay_length = QComboBox()
        for seconds in (10, 30, 60):
            self.replay_length.addItem(f"最近 {seconds} 秒", seconds)
        self.replay_length.setCurrentIndex(max(0, self.replay_length.findData(self.library.settings.get("replay_length", 60))))
        self.replay_length.currentIndexChanged.connect(self._replay_length_changed)
        top.addWidget(self.replay_length)
        replay_seconds = self.replay_length.currentData()
        replay_label = "保存前一分钟" if replay_seconds == 60 else f"保存最近 {replay_seconds} 秒"
        self.replay_button = self._button(replay_label, lambda: self._save_replay(), "primary")
        self.replay_button.setToolTip("Ctrl+Alt+F8 保存所选时长，截取时刻以按下按钮为准。")
        top.addWidget(self.replay_button)
        self.mark_button = self._button("标记位置", self._mark_replay)
        self.mark_button.setToolTip("Ctrl+Alt+F7 标记刚才的位置；保存后可定位到标记附近。")
        top.addWidget(self.mark_button)
        replay.addLayout(top)
        source = QHBoxLayout()
        source.addWidget(self._field("电脑声音来源", 88))
        self.source_combo = QComboBox()
        self.source_combo.setMinimumWidth(340)
        self.source_combo.currentIndexChanged.connect(self._source_changed)
        source.addWidget(self.source_combo, 1)
        self.record_button = self._button("● 开始录音", self._record, "record")
        source.addWidget(self.record_button)
        source.addWidget(self._button("刷新设备", self._refresh_devices))
        replay.addLayout(source)
        layout.addWidget(replay_panel)

        split = QSplitter()
        library_panel, lib = self._panel()
        self.library_tabs = QTabWidget()
        library_page = QWidget()
        library_page.setObjectName("page")
        library_layout = QVBoxLayout(library_page)
        library_layout.setContentsMargins(0, 8, 0, 0)
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索已保存音频")
        self.search.textChanged.connect(self._populate_library)
        library_layout.addWidget(self.search)
        self.list = QListWidget()
        self.list.currentItemChanged.connect(self._select_clip)
        self.list.itemDoubleClicked.connect(lambda _: self._play(False))
        library_layout.addWidget(self.list, 1)
        library_layout.addWidget(self._label("每个音效都可设置固定快捷键。"))
        import_button = self._button("＋ 导入音频 / 视频", self._import_audio)
        import_button.setToolTip("也可以直接把音频或视频文件拖到窗口任意位置。视频只取声音。")
        library_layout.addWidget(import_button)
        actions = QHBoxLayout()
        actions.addWidget(self._button("重命名", self._rename))
        actions.addWidget(self._button("删除", self._remove))
        library_layout.addLayout(actions)
        self.library_tabs.addTab(library_page, "音频库")

        board_page = QWidget()
        board_page.setObjectName("page")
        board_layout = QVBoxLayout(board_page)
        board_layout.setContentsMargins(0, 8, 0, 0)
        self.board_category = QComboBox()
        self.board_category.addItem("全部分类", "")
        self.board_category.currentIndexChanged.connect(self._refresh_board)
        board_layout.addWidget(self.board_category)
        self.board = SoundboardList()
        self.board.setViewMode(QListView.IconMode)
        self.board.setResizeMode(QListView.Adjust)
        self.board.setGridSize(QSize(132, 104))
        self.board.setWordWrap(True)
        self.board.setDragDropMode(QAbstractItemView.InternalMove)
        self.board.setDefaultDropAction(Qt.MoveAction)
        self.board.itemClicked.connect(lambda item: self._activate_clip(item.data(Qt.UserRole), send=True))
        self.board.orderChanged.connect(self._board_reordered)
        board_layout.addWidget(self.board, 1)
        board_note = self._label("点击音效发送到语音；全部分类下可拖动排序。用右侧收藏按钮添加声音。")
        board_note.setWordWrap(True)
        board_layout.addWidget(board_note)
        self.library_tabs.addTab(board_page, "常用音效")

        global_page = QWidget()
        global_page.setObjectName("page")
        global_layout = QVBoxLayout(global_page)
        global_layout.setContentsMargins(0, 8, 0, 0)
        self.global_search = QLineEdit()
        self.global_search.setPlaceholderText("搜一句话，查整个音频库")
        self.global_search.setMaxLength(2048)
        self.global_search.textChanged.connect(self._schedule_global_search)
        global_layout.addWidget(self.global_search)
        self.global_results = QTableWidget(0, 3)
        self.global_results.setHorizontalHeaderLabels(["音频", "秒", "字幕"])
        self.global_results.setSelectionBehavior(QTableWidget.SelectRows)
        self.global_results.setSelectionMode(QTableWidget.SingleSelection)
        self.global_results.setEditTriggers(QTableWidget.NoEditTriggers)
        self.global_results.setColumnWidth(0, 84)
        self.global_results.setColumnWidth(1, 50)
        self.global_results.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.global_results.verticalHeader().hide()
        self.global_results.itemClicked.connect(lambda item: self._open_search_result(item.row()))
        self.global_results.itemDoubleClicked.connect(lambda item: self._open_search_result(item.row(), preview=True))
        global_layout.addWidget(self.global_results, 1)
        self.global_count = self._label("搜索已有字幕；点击定位，双击本机试听。")
        self.global_count.setWordWrap(True)
        global_layout.addWidget(self.global_count)
        self.library_tabs.addTab(global_page, "全库字幕")
        lib.addWidget(self.library_tabs, 1)
        self.search_timer = QTimer(self)
        self.search_timer.setSingleShot(True)
        self.search_timer.setInterval(160)
        self.search_timer.timeout.connect(self._search_all_subtitles)
        split.addWidget(library_panel)

        edit_panel, edit = self._panel()
        title_row = QHBoxLayout()
        self.clip_title = self._label("选择一个音频", "section")
        self.clip_title.setWordWrap(True)
        title_row.addWidget(self.clip_title, 1)
        self.favorite_button = self._button("☆ 收藏", self._toggle_favorite)
        title_row.addWidget(self.favorite_button)
        self.options_button = self._button("分类 / 快捷键", self._configure_clip)
        title_row.addWidget(self.options_button)
        edit.addLayout(title_row)
        self.wave = Waveform()
        self.wave.seek.connect(self._wave_seek)
        self.wave.end_seek.connect(self._set_selection_end)
        self.wave.setToolTip("点击设置开始点；Shift＋点击设置结束点。试听时 Alt＋] 将当前位置设为结束。")
        edit.addWidget(self.wave)
        range_row = QHBoxLayout()
        range_row.addWidget(self._label("开始 / 秒"))
        self.start_spin = QDoubleSpinBox()
        self.end_spin = QDoubleSpinBox()
        for spin in (self.start_spin, self.end_spin):
            spin.setDecimals(3)
            spin.setRange(0, 1800)
            spin.setSingleStep(0.1)
            spin.valueChanged.connect(self._range_changed)
        range_row.addWidget(self.start_spin)
        range_row.addWidget(self._label("结束 / 秒"))
        range_row.addWidget(self.end_spin)
        range_row.addWidget(self._button("选中全段", self._full_range))
        selection_actions = range_row
        self.end_here_button = self._button("设为结束", self._end_at_cursor)
        self.end_here_button.setToolTip("把当前试听位置设为结束点（Alt+]）；停止后使用最后的光标位置。")
        selection_actions.addWidget(self.end_here_button)
        selection_actions.addStretch(1)
        self.save_sound_button = self._button("收藏选段", self._save_sound_effect, "primary")
        self.save_sound_button.setToolTip("将当前起止范围保存为独立音效，保留字幕、音效和音量，并加入常用音效。")
        selection_actions.addWidget(self.save_sound_button)
        edit.addLayout(range_row)
        self.end_shortcut = QShortcut(QKeySequence("Alt+]"), self)
        self.end_shortcut.setContext(Qt.WindowShortcut)
        self.end_shortcut.activated.connect(self._end_at_cursor)
        self.range_label = self._label("点击波形设起点，Shift＋点击设结束点；试听时 Alt＋] 截取结束。", "hint")
        edit.addWidget(self.range_label)
        self.marker_bar = QWidget()
        self.marker_bar.setObjectName("page")
        marker_row = QHBoxLayout(self.marker_bar)
        marker_row.setContentsMargins(0, 0, 0, 0)
        marker_row.addWidget(self._label("重放标记"))
        self.marker_combo = QComboBox()
        self.marker_combo.currentIndexChanged.connect(self._jump_marker)
        marker_row.addWidget(self.marker_combo, 1)
        edit.addWidget(self.marker_bar)
        self.marker_bar.hide()

        self.edit_tabs = QTabWidget()
        effect_page, fx = self._tab_page()
        subtitle_page, sub = self._tab_page()
        rvc_page, rvc = self._tab_page()
        effects = QHBoxLayout()
        self.reverse = QCheckBox("倒放")
        effects.addWidget(self.reverse)
        effects.addWidget(self._label("变音"))
        self.preset = PresetComboBox()
        self.preset.addItems(PRESETS)
        self.preset.setToolTip(f"输入关键词搜索 {len(PRESETS)} 种常用音效；选择后重新试听。怪兽音、贝利亚音、电音排在前面。")
        effects.addWidget(self.preset)
        effects.addWidget(self._label("升降调 / 半音"))
        self.pitch = QDoubleSpinBox()
        self.pitch.setRange(-24, 24)
        self.pitch.setDecimals(1)
        effects.addWidget(self.pitch)
        effects.addWidget(self._label("速度"))
        self.speed = QDoubleSpinBox()
        self.speed.setRange(0.5, 2)
        self.speed.setValue(1)
        self.speed.setSingleStep(0.1)
        self.speed.setSuffix("×")
        effects.addWidget(self.speed)
        fx.addLayout(effects)
        play_row = QHBoxLayout()
        self.preview_button = self._button("▶ 本机试听", lambda: self._play(True))
        self.play_button = self._button("▶ 播放到语音", lambda: self._play(False), "primary")
        play_row.addWidget(self.preview_button)
        play_row.addWidget(self.play_button)
        play_row.addWidget(self._button("■ 停止", self._stop))
        self.loop = QCheckBox("循环")
        play_row.addWidget(self.loop)
        self.export_button = self._button("导出此片段", self._export)
        play_row.addWidget(self.export_button)
        edit.insertLayout(3, play_row)
        gain_row = QHBoxLayout()
        gain_row.addWidget(self._label("片段音量"))
        self.gain = QSlider(Qt.Horizontal)
        self.gain.setRange(-30, 6)
        self.gain.setValue(0)
        gain_row.addWidget(self.gain, 1)
        self.gain_label = self._label("0 dB")
        self.gain.valueChanged.connect(lambda v: self.gain_label.setText(f"{v:+d} dB"))
        gain_row.addWidget(self.gain_label)
        self.normalize = QCheckBox("自动统一音量")
        self.normalize.setToolTip("统一不同片段的听感音量，保留手动微调；低声底噪不会大幅放大。")
        gain_row.addWidget(self.normalize)
        gain_row.addWidget(self._button("记住效果", self._remember_clip_effects))
        gain_row.addWidget(self._button("重置效果", self._reset_effects))
        fx.addLayout(gain_row)

        self._group(fx, "人声分离")
        separation_actions = QHBoxLayout()
        self.separation_button = self._button("分离人声 / 伴奏", self._separate_vocals)
        self.separation_button.setToolTip("分离当前起止范围的原始音频，保存为两条新音频；不应用片段音效或 RVC。")
        separation_actions.addWidget(self.separation_button)
        self.cancel_separation_button = self._button("取消分离", self._cancel_separation)
        self.cancel_separation_button.setEnabled(False)
        separation_actions.addWidget(self.cancel_separation_button)
        self.separation_status = self._label("当前选段另存为人声和伴奏，原音频保留。")
        self.separation_status.setWordWrap(True)
        separation_actions.addWidget(self.separation_status, 1)
        fx.addLayout(separation_actions)
        fx.addStretch(1)

        subtitle_actions = QHBoxLayout()
        self.model = QComboBox()
        self.model.addItem("快速 · tiny", "tiny")
        self.model.addItem("均衡 · base", "base")
        self.model.addItem("更准确 · small", "small")
        self.model.setCurrentIndex(1)
        subtitle_actions.addWidget(self.model)
        self.transcribe_button = self._button("提取字幕", self._transcribe)
        subtitle_actions.addWidget(self.transcribe_button)
        self.cancel_asr_button = self._button("取消", self._cancel_transcribe)
        self.cancel_asr_button.setEnabled(False)
        subtitle_actions.addWidget(self.cancel_asr_button)
        subtitle_actions.addWidget(self._button("导入 SRT", self._import_srt))
        subtitle_actions.addWidget(self._button("导出 SRT", self._export_srt))
        subtitle_actions.addStretch(1)
        sub.addLayout(subtitle_actions)
        self.subtitle_search = QLineEdit()
        self.subtitle_search.setPlaceholderText("搜索字幕，点击一句定位；按住 Shift 连选多句，双击试听")
        self.subtitle_search.textChanged.connect(self._filter_subtitles)
        sub.addWidget(self.subtitle_search)
        self.subtitles = QTableWidget(0, 3)
        self.subtitles.setHorizontalHeaderLabels(["开始", "结束", "字幕"])
        self.subtitles.setSelectionBehavior(QTableWidget.SelectRows)
        self.subtitles.setSelectionMode(QTableWidget.ExtendedSelection)
        self.subtitles.setEditTriggers(QTableWidget.NoEditTriggers)
        self.subtitles.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.subtitles.setColumnWidth(0, 83)
        self.subtitles.setColumnWidth(1, 83)
        self.subtitles.verticalHeader().hide()
        self.subtitles.itemSelectionChanged.connect(self._subtitle_selection)
        self.subtitles.itemDoubleClicked.connect(lambda _: self._play(True))
        self.subtitles.setMinimumHeight(150)
        sub.addWidget(self.subtitles, 1)
        self.subtitles.setAlternatingRowColors(True)
        self.asr_status = self._label("本地识别；未安装的模型首次使用需下载。字幕时间对应原始音频。", "hint")
        self.asr_status.setWordWrap(True)
        sub.addWidget(self.asr_status)
        self._build_rvc_editor(rvc)
        rvc.addStretch(1)
        self.edit_tabs.addTab(effect_page, "片段效果")
        self.edit_tabs.addTab(subtitle_page, "字幕")
        self.edit_tabs.addTab(rvc_page, "RVC 模型")
        edit.addSpacing(2)
        edit.addWidget(self.edit_tabs, 1)
        edit_scroll = QScrollArea()
        edit_scroll.setWidgetResizable(True)
        edit_scroll.setFrameShape(QFrame.NoFrame)
        edit_scroll.setWidget(edit_panel)
        split.addWidget(edit_scroll)
        split.setSizes([300, 860])
        split.setChildrenCollapsible(False)
        layout.addWidget(split, 1)

        routing_panel, routing = self._panel()
        routing.setSpacing(8)
        output = QHBoxLayout()
        output.addWidget(self._field("语音输出"))
        self.output_combo = QComboBox()
        self.output_combo.setMinimumWidth(220)
        self.output_combo.currentIndexChanged.connect(self._routing_changed)
        output.addWidget(self.output_combo, 1)
        self.mix_mic = QCheckBox("同时传送真人麦克风")
        self.mix_mic.toggled.connect(self._routing_changed)
        output.addWidget(self.mix_mic)
        self.mic_combo = QComboBox()
        self.mic_combo.currentIndexChanged.connect(self._routing_changed)
        output.addWidget(self.mic_combo, 1)
        self.mic_gain = QSlider(Qt.Horizontal)
        self.mic_gain.setRange(0, 150)
        self.mic_gain.setValue(100)
        self.mic_gain.setMaximumWidth(95)
        self.mic_gain.setToolTip("麦克风音量，0% 至 150%")
        self.mic_gain.valueChanged.connect(self._mic_gain_changed)
        output.addWidget(self.mic_gain)
        routing.addLayout(output)
        voice_options = QHBoxLayout()
        voice_options.addWidget(self._field("语音声道"))
        self.voice_mode = QComboBox()
        for label, mode in (("原始立体声", "stereo"), ("兼容单声道", "mono"), ("只用左声道", "left"), ("只用右声道", "right")):
            self.voice_mode.addItem(label, mode)
        saved_mode = self.library.settings.get("voice_mode", "stereo")
        self.voice_mode.setCurrentIndex(max(0, self.voice_mode.findData(saved_mode)))
        self.voice_mode.setToolTip("只影响播放到语音。语音软件收到的声音不清楚时，可对比单声道或左/右声道；本机试听与导出保留原声道。")
        self.voice_mode.currentIndexChanged.connect(self._voice_mode_changed)
        voice_options.addWidget(self.voice_mode)
        voice_options.addSpacing(12)
        self.system_relay_toggle = QCheckBox("转播电脑声音")
        self.system_relay_toggle.setToolTip("将上方电脑声音来源实时送到语音输出；请在语音软件中选择对应虚拟麦克风。")
        self.system_relay_toggle.toggled.connect(self._toggle_system_relay)
        voice_options.addWidget(self.system_relay_toggle)
        self.system_relay_gain = QSlider(Qt.Horizontal)
        self.system_relay_gain.setRange(0, 150)
        self.system_relay_gain.setValue(100)
        self.system_relay_gain.setMaximumWidth(90)
        self.system_relay_gain.setToolTip("电脑声音转播音量，0% 至 150%")
        self.system_relay_gain.valueChanged.connect(self._system_relay_gain_changed)
        voice_options.addWidget(self.system_relay_gain)
        self.system_relay_gain_label = self._label("100%")
        voice_options.addWidget(self.system_relay_gain_label)
        self.mix_warning = self._label("")
        self.mix_warning.setStyleSheet("color:#ffb57b;")
        voice_options.addWidget(self.mix_warning, 1)
        routing.addLayout(voice_options)
        self._build_live_voice(routing)
        bottom = QHBoxLayout()
        self.route_hint = self._label("在语音软件中将麦克风设为 CABLE Output。", "hint")
        self.route_hint.setWordWrap(True)
        bottom.addWidget(self.route_hint, 1)
        bottom.addWidget(self._label("输出电平"))
        self.meter = QProgressBar()
        self.meter.setRange(0, 100)
        self.meter.setTextVisible(False)
        self.meter.setFixedWidth(150)
        bottom.addWidget(self.meter)
        routing.addLayout(bottom)
        layout.addWidget(routing_panel)
        self.status = self._label("就绪 · 音频在本机处理和保存。", "status")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.loading_progress = QProgressBar()
        self.loading_progress.setObjectName("loadingProgress")
        self.loading_progress.setFixedHeight(20)
        self.loading_progress.setRange(0, 100)
        self.loading_progress.setValue(0)
        self.loading_progress.hide()
        layout.addWidget(self.loading_progress)
        self._audio_controls(False)

    def _audio_controls(self, enabled):
        for button in (self.play_button, self.preview_button, self.export_button, self.save_sound_button, self.favorite_button, self.options_button, self.end_here_button):
            button.setEnabled(enabled)
        self.end_shortcut.setEnabled(enabled)
        self.separation_button.setEnabled(enabled and not self.separation_running)

    def _status(self, text):
        self.status.setText(text)

    def _error(self, text):
        self._status(text)
        QMessageBox.warning(self, "SoundDeck", text)

    def _run(self, function, callback, progress=None):
        key = uuid.uuid4().hex
        job = Job(key, function)
        self.jobs[key] = (job, callback)
        job.signals.finished.connect(self._job_finished)
        job.signals.progress.connect(self._job_progress)
        if progress:
            job.signals.progress.connect(progress)
        self._refresh_loading_progress()
        try:
            self.pool.start(job)
        except Exception:
            self.jobs.pop(key, None)
            self._refresh_loading_progress()
            raise
        return job

    def _refresh_loading_progress(self):
        if not self.jobs:
            self.loading_progress.setRange(0, 100)
            self.loading_progress.setValue(0)
            self.loading_progress.hide()
            return
        self.loading_progress.show()
        known = self.job_progress.get(next(iter(self.jobs))) if len(self.jobs) == 1 else None
        if known is None:
            self.loading_progress.setRange(0, 0)
            self.loading_progress.setFormat("正在处理……" if len(self.jobs) == 1 else f"正在处理 {len(self.jobs)} 项任务……")
        else:
            progress, message = known
            self.loading_progress.setRange(0, 100)
            self.loading_progress.setValue(round(progress * 100))
            self.loading_progress.setFormat(f"{message} · %p%" if message else "%p%")

    def _update_job_progress(self, key, progress, message):
        if key not in self.jobs:
            return
        if math.isfinite(progress) and progress > 0:
            self.job_progress[key] = (min(1.0, progress), message)
        else:
            self.job_progress.pop(key, None)
        self._refresh_loading_progress()

    @Slot(float, str)
    def _job_progress(self, progress, message):
        source = self.sender()
        key = next((key for key, (job, _) in self.jobs.items() if job.signals is source), None)
        self._update_job_progress(key, progress, message)

    @Slot(str, object, str)
    def _job_finished(self, key, result, error):
        pair = self.jobs.pop(key, None)
        self.job_progress.pop(key, None)
        if self._closing or not pair:
            self._refresh_loading_progress()
            return
        try:
            pair[1](result, error)
        except Exception as exc:
            logging.exception("UI completion failed")
            self._error(str(exc))
        finally:
            self._refresh_loading_progress()

    def _refresh_devices(self):
        if self.engine is None:
            return
        if self.engine.recording:
            self._status("请先保存正在录制的音频，再刷新设备。")
            return
        previous_source = self.source_combo.currentData()
        previous_output = self.output_combo.currentData()
        previous_source_name = self.source_combo.currentText()
        previous_output_name = self.output_combo.currentText()
        self._stop_system_relay()
        self._stop()
        if self.preview_engine:
            self.preview_engine.close()
            self.preview_engine = None
            self.preview_route = None
        refresh = getattr(self.engine, "refresh_devices", None)
        if refresh is not None:
            try:
                refresh()
                self.route = None
            except Exception as exc:
                self._status(f"设备刷新失败：{exc}")
                return
        for combo in (self.source_combo, self.output_combo, self.mic_combo):
            combo.blockSignals(True)
            combo.clear()
        try:
            outputs = self.engine.outputs()
            default = self.engine.default_output_id()
            for device in outputs:
                self.output_combo.addItem(device.name, device.id)
                loopback = self.engine.loopback_for_output(device.id)
                if loopback is not None:
                    self.source_combo.addItem(device.name, loopback)
            default_mic = self.engine.default_input_id()
            for device in self.engine.microphones():
                # A virtual cable microphone would feed the mixer back into itself.
                if "cable" not in device.name.lower() and "voicemeeter" not in device.name.lower():
                    self.mic_combo.addItem(device.name, device.id)
            stored = self.library.settings
            source_id = previous_source if previous_source is not None else stored.get("source")
            if source_id is None and default is not None:
                source_id = self.engine.loopback_for_output(default)
            idx = self.source_combo.findText(previous_source_name or stored.get("source_name", ""))
            if idx < 0:
                idx = self.source_combo.findData(source_id)
            self.source_combo.setCurrentIndex(max(0, idx))
            output_id = previous_output if previous_output is not None else stored.get("output")
            idx = self.output_combo.findText(previous_output_name or stored.get("output_name", ""))
            if idx < 0:
                idx = self.output_combo.findData(output_id)
            if idx < 0:
                idx = next((i for i in range(self.output_combo.count()) if "cable input" in self.output_combo.itemText(i).lower()), -1)
            if idx < 0:
                idx = next((i for i in range(self.output_combo.count()) if "voicemeeter input" in self.output_combo.itemText(i).lower()), -1)
            if idx < 0:
                idx = self.output_combo.findData(default)
            self.output_combo.setCurrentIndex(max(0, idx))
            idx = self.mic_combo.findText(stored.get("mic_name", ""))
            if idx < 0:
                idx = self.mic_combo.findData(stored.get("mic", default_mic))
            self.mic_combo.setCurrentIndex(max(0, idx))
        except Exception as exc:
            self._status(f"设备枚举失败：{exc}")
        finally:
            for combo in (self.source_combo, self.output_combo, self.mic_combo):
                combo.blockSignals(False)
        self._route_hint()
        if self._enable_capture and self.replay_toggle.isChecked():
            self._toggle_replay()
        if self.mix_mic.isChecked():
            try:
                self._ensure_route(False)
            except Exception as exc:
                self._status(str(exc))

    def _source_changed(self, *args):
        self._stop_system_relay()
        if self.engine and self.engine.recording:
            self._record()
        self._remember_devices()
        self._toggle_replay()

    def _remember_devices(self):
        self.library.settings.update(source=self.source_combo.currentData(), output=self.output_combo.currentData(), mic=self.mic_combo.currentData(), source_name=self.source_combo.currentText(), output_name=self.output_combo.currentText(), mic_name=self.mic_combo.currentText())
        self.library.save()

    def _toggle_replay(self, *args):
        if self.engine is None or not self._enable_capture:
            return
        try:
            self.engine.stop_replay()
            if self.replay_toggle.isChecked():
                source = self.source_combo.currentData()
                if source is None:
                    raise ValueError("没有可录制的播放设备，请连接耳机或扬声器后刷新。")
                self.engine.start_replay(source, seconds=60)
                self._status("即时重放已开启，正在保留最近 60 秒的电脑声音。")
        except Exception as exc:
            self._status(f"即时重放未启动：{exc}")

    def _replay_length_changed(self, *args):
        seconds = self.replay_length.currentData()
        self.library.settings["replay_length"] = seconds
        self.library.save()
        self.replay_button.setText("保存前一分钟" if seconds == 60 else f"保存最近 {seconds} 秒")

    def _mark_replay(self):
        if not self.engine or not self.engine.replay_enabled:
            self._status("请先开启即时重放，再标记位置。")
            return
        try:
            marker = self.engine.mark_replay()
            self._status(f"已添加标记 {marker.sequence}；保存重放后可从标记定位，快捷键 Ctrl+Alt+F7。")
        except Exception as exc:
            self._error(str(exc))

    def _save_replay(self, seconds=None):
        if not self.engine or not self.engine.replay_enabled:
            self._status("请启用即时重放，并选择正在播放声音的设备。")
            return
        path = self.library.new_path()
        seconds = self.replay_length.currentData() if seconds is None else seconds
        name = f"重放 {seconds} 秒 · {datetime.now():%m-%d %H-%M-%S}"
        try:
            # Capture the moment of the button/hotkey, even while other jobs are queued.
            snapshot_with_marks = getattr(self.engine, "snapshot_replay_with_marks", None)
            if snapshot_with_marks:
                snapshot, marks = snapshot_with_marks(seconds)
            else:
                snapshot, marks = self.engine.snapshot_replay(), []
        except Exception as exc:
            self._error(str(exc))
            return
        self.replay_button.setEnabled(False)
        def save():
            self.engine.save_replay(path, snapshot=snapshot)
            data, rate = load_audio(path)
            return path, name, data, rate
        def done(result, error):
            self.replay_button.setEnabled(True)
            if error:
                self._error(error)
            else:
                self._add_result(result, markers=marks)
                self._status(f"已保存：{name}。")
        self._run(save, done)

    def _record(self):
        if not self.engine:
            return
        try:
            if self.engine.recording:
                path = self.engine.stop_recording()
                self.record_button.setText("● 开始录音")
                self.source_combo.setEnabled(True)
                if path and Path(path).exists():
                    name = f"录音 {datetime.now():%m-%d %H-%M-%S}"
                    self._run(lambda: (Path(path), name, *load_audio(Path(path))), self._audio_saved)
            else:
                source = self.source_combo.currentData()
                if source is None:
                    raise ValueError("请先选择电脑声音来源。")
                self.engine.start_recording(source, self.library.new_path())
                self.record_button.setText("■ 保存录音")
                self.source_combo.setEnabled(False)
        except Exception as exc:
            self._error(str(exc))

    def _audio_saved(self, result, error):
        if error:
            self._error(error)
        else:
            self._add_result(result)

    def _add_result(self, result, **metadata):
        path, name, audio, rate = result
        clip = self.library.add(path, name, len(audio), rate, **metadata)
        self._assign_free_shortcut(clip)
        self.search.clear()
        self._populate_library(selected=clip.id)
        self._schedule_global_search()
        return clip

    def _populate_library(self, *args, selected=None, preserve_selection=False):
        current = selected or (self.clip.id if self.clip else None)
        self.list.blockSignals(True)
        self.list.clear()
        query = self.search.text().strip().lower()
        chosen = None
        for clip in self.library.clips:
            if query and query not in clip.name.lower():
                continue
            item = QListWidgetItem(f"{'★ ' if clip.favorite else ''}{clip.name}\n{clock_text(clip.duration)}   {clip.shortcut}")
            item.setData(Qt.UserRole, clip.id)
            self.list.addItem(item)
            if clip.id == current:
                chosen = item
        self.list.blockSignals(False)
        if chosen:
            if preserve_selection:
                self.list.blockSignals(True)
            self.list.setCurrentItem(chosen)
            if preserve_selection:
                self.list.blockSignals(False)
        self._refresh_board()

    def _select_clip(self, item, previous=None):
        if item is None:
            return
        clip = next((c for c in self.library.clips if c.id == item.data(Qt.UserRole)), None)
        if clip is None:
            return
        self._stop()
        self.clip = clip
        self.selection_version += 1
        version = self.selection_version
        self.audio = None
        self._audio_controls(False)
        self.clip_title.setText(clip.name)
        self.favorite_button.setText("★ 已收藏" if clip.favorite else "☆ 收藏")
        self._restore_effects(clip)
        self._fill_markers(clip)
        self._fill_subtitles()
        def done(result, error):
            if version != self.selection_version:
                return
            if error:
                self._error(error)
            else:
                self.audio, self.rate, peaks = result
                self.wave.set_audio(self.audio, self.rate, peaks)
                self._full_range()
                self._audio_controls(True)
                self._status(f"已载入 {clip.name} · {clock_text(len(self.audio) / self.rate)}")
        def load():
            audio, rate = load_audio(self.library.path(clip))
            return audio, rate, waveform_envelope(audio)
        self._run(load, done)

    def _import_audio(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "导入音频或视频", "", IMPORT_FILTER)
        self._import_files(paths)

    def _import_files(self, filenames):
        """Decode each file off the GUI thread; every finished file is selected."""
        for filename in filenames:
            path = self.library.new_path()
            source = Path(filename)
            def convert(source=source, path=path):
                audio, rate = load_audio(source)
                save_audio(path, audio, rate)
                return path, source.stem, audio, rate
            self._run(convert, self._audio_saved)
        if filenames:
            self._status(f"正在导入 {len(filenames)} 个文件……视频只取声音。")

    @staticmethod
    def _dropped_files(mime):
        """Local files in a drag that SoundDeck can import, plus how many it cannot."""
        if not mime.hasUrls():
            return [], 0
        usable, skipped = [], 0
        for url in mime.urls():
            if not url.isLocalFile():
                continue
            path = Path(url.toLocalFile())
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                usable.append(str(path))
            else:
                skipped += 1
        return usable, skipped

    def eventFilter(self, watched, event):
        # Catch file drags for the whole window before any child sees them, so
        # a search box does not swallow a dropped path as text and the sound
        # board's own reordering keeps working for its internal drags.
        kind = event.type()
        if kind in (QEvent.DragEnter, QEvent.DragMove, QEvent.Drop, QEvent.DragLeave):
            if isinstance(watched, QWidget) and watched.window() is self:
                if kind == QEvent.DragLeave:
                    if not self.rect().contains(self.mapFromGlobal(QCursor.pos())):
                        self.drop_overlay.hide()
                    return False
                files, skipped = self._dropped_files(event.mimeData())
                if not files:
                    return False
                if kind == QEvent.Drop:
                    self.drop_overlay.hide()
                    event.setDropAction(Qt.CopyAction)
                    event.accept()
                    self._import_files(files)
                    if skipped:
                        self._status(f"正在导入 {len(files)} 个文件；另有 {skipped} 个不是音频或视频，已跳过。")
                    return True
                event.setDropAction(Qt.CopyAction)
                event.accept()
                if kind == QEvent.DragEnter:
                    self.drop_overlay.show_for(len(files), skipped)
                return True
        return super().eventFilter(watched, event)

    def _rename(self):
        if self.clip:
            text, accepted = QInputDialog.getText(self, "重命名", "音频名称", text=self.clip.name)
            if accepted and text.strip():
                self.clip.name = text.strip()[:150]
                self.library.save()
                self.clip_title.setText(self.clip.name)
                self._populate_library()
                self._schedule_global_search()

    def _remove(self):
        if not self.clip:
            return
        if QMessageBox.question(self, "删除音频", f"删除「{self.clip.name}」和本地音频文件？", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        self._stop()
        self.selection_version += 1
        if hasattr(self.hotkeys, "unbind"):
            self.hotkeys.unbind(f"sound:{self.clip.id}")
        self.library.remove(self.clip)
        self.render_cache.clear()
        self.clip, self.audio = None, None
        self.wave.peaks = np.array([], dtype=np.float32)
        self.wave.duration = 0
        self.wave.markers = []
        self.wave.update()
        self.clip_title.setText("选择一个音频")
        self._audio_controls(False)
        self._populate_library()
        self._fill_subtitles()
        self.marker_bar.hide()
        self._schedule_global_search()

    def _full_range(self):
        if self.audio is not None:
            duration = len(self.audio) / self.rate
            self.start_spin.setMaximum(duration)
            self.end_spin.setMaximum(duration)
            self.start_spin.setValue(0)
            self.end_spin.setValue(duration)
            self._range_changed()

    def _range_changed(self, *args):
        self.wave.start, self.wave.end = self.start_spin.value(), self.end_spin.value()
        self.wave.update()
        count = max(0, self.wave.end - self.wave.start)
        self.range_label.setText(f"选段 {self.wave.start:.3f} → {self.wave.end:.3f} 秒 · {count:.3f} 秒连续音频")

    def _wave_seek(self, seconds):
        self.start_spin.setValue(min(seconds, max(0, self.end_spin.value() - 0.02)))
        self.wave.cursor = max(0.0, min(seconds, self.wave.duration))
        self.wave.update()

    def _set_selection_end(self, seconds):
        if self.audio is None:
            return False
        duration = len(self.audio) / self.rate
        position = min(duration, max(0.0, float(seconds)))
        if position - self.start_spin.value() < 0.02 - 1e-9:
            self._status("结束点须比开始点晚至少 0.02 秒；可先点击波形调整开始点。")
            return False
        self.end_spin.setValue(position)
        self._status(f"已设置结束点：{self.end_spin.value():.3f} 秒。点击“收藏选段”保存这段声音。")
        return True

    def _current_playback_position(self):
        if not (self.started_at and self.active_engine and self.active_engine.playing and self.played_duration > 0):
            return self.wave.cursor
        elapsed = max(0.0, time.monotonic() - self.started_at)
        if self.playback_loop:
            elapsed %= self.played_duration
        # Echo tails occupy playback time, but have no additional source frames.
        body = self.playback_body_duration or self.played_duration
        fraction = min(1.0, elapsed / max(body, 1e-9))
        if self.playback_reverse:
            fraction = 1.0 - fraction
        return self.playback_start + fraction * (self.playback_end - self.playback_start)

    def _end_at_cursor(self):
        position = self._current_playback_position()
        return self._set_selection_end(position)

    def _reset_effects(self):
        self.reverse.setChecked(False)
        self.preset.setCurrentIndex(0)
        self.pitch.setValue(0)
        self.speed.setValue(1)
        self.gain.setValue(0)
        self.normalize.setChecked(False)
        self._restore_rvc(RvcSettings())

    def _initialize_clip_shortcuts(self):
        if self.library.settings.get("stable_shortcuts"):
            return
        used = {clip.shortcut for clip in self.library.clips if clip.shortcut}
        for index, clip in enumerate(self.library.clips[:9]):
            shortcut = f"Ctrl+Alt+{index + 1}"
            if not clip.shortcut and shortcut not in used:
                clip.shortcut = shortcut
                used.add(shortcut)
        self.library.settings["stable_shortcuts"] = True
        self.library.save()

    def _bind_clip_hotkeys(self):
        for clip in self.library.clips:
            if clip.shortcut:
                try:
                    modifiers, key = parse_shortcut(clip.shortcut)
                    self.hotkeys.bind(f"sound:{clip.id}", key, clip.shortcut, modifiers=modifiers, hold=clip.hold)
                except ValueError as exc:
                    self.hotkeys.errors.append(f"{clip.name} 的快捷键无法使用：{exc}")

    def _assign_free_shortcut(self, clip):
        if clip.shortcut:
            return
        used = set()
        for other in self.library.clips:
            if other.shortcut:
                try:
                    used.add(parse_shortcut(other.shortcut))
                except ValueError:
                    pass
        for index in range(1, 10):
            label = f"Ctrl+Alt+{index}"
            modifiers, key = parse_shortcut(label)
            if (modifiers, key) in used:
                continue
            if self._enable_capture and self.hotkeys.bind(f"sound:{clip.id}", key, label, modifiers=modifiers, hold=False) is False:
                continue
            clip.shortcut = label
            self.library.save()
            return

    def _refresh_library_item(self, clip):
        for index in range(self.list.count()):
            item = self.list.item(index)
            if item.data(Qt.UserRole) == clip.id:
                item.setText(f"{'★ ' if clip.favorite else ''}{clip.name}\n{clock_text(clip.duration)}   {clip.shortcut}")

    def _toggle_favorite(self):
        if not self.clip:
            return
        self.clip.favorite = not self.clip.favorite
        if self.clip.favorite:
            self.clip.board_order = max((c.board_order for c in self.library.clips), default=0) + 1
        self.library.save()
        self.favorite_button.setText("★ 已收藏" if self.clip.favorite else "☆ 收藏")
        self._refresh_library_item(self.clip)
        self._refresh_board()

    def _refresh_board(self, *args):
        if self._rebuilding_board:
            return
        self._rebuilding_board = True
        try:
            category = self.board_category.currentData() or ""
            categories = sorted({c.category for c in self.library.clips if c.favorite and c.category})
            self.board_category.blockSignals(True)
            self.board_category.clear()
            self.board_category.addItem("全部分类", "")
            for value in categories:
                self.board_category.addItem(value, value)
            self.board_category.setCurrentIndex(max(0, self.board_category.findData(category)))
            self.board_category.blockSignals(False)
            category = self.board_category.currentData() or ""
            self.board.clear()
            for clip in sorted(self.library.clips, key=lambda c: c.board_order):
                if not clip.favorite or (category and category != clip.category):
                    continue
                shortcut = clip.shortcut or "点击播放"
                if clip.hold and clip.shortcut:
                    shortcut += " · 按住"
                metrics = QFontMetrics(self.board.font())
                lines = [metrics.elidedText(text, Qt.ElideRight, 104) for text in (clip.name, clip.category or '未分类', shortcut)]
                item = QListWidgetItem("\n".join(lines))
                item.setData(Qt.UserRole, clip.id)
                item.setToolTip(f"{clip.name}\n点击发送到语音 · {clip.duration:.2f} 秒\n{shortcut}")
                item.setSizeHint(QSize(128, 98))
                self.board.addItem(item)
            self.board.setDragDropMode(QAbstractItemView.NoDragDrop if category else QAbstractItemView.InternalMove)
        finally:
            self._rebuilding_board = False

    def _board_reordered(self, *args):
        if self._rebuilding_board or self.board_category.currentData():
            return
        by_id = {c.id: c for c in self.library.clips}
        for index in range(self.board.count()):
            clip = by_id.get(self.board.item(index).data(Qt.UserRole))
            if clip:
                clip.board_order = index
        self.library.save()

    def _apply_clip_options(self, clip, *, category="", shortcut="", hold=False, favorite=None):
        category = category.strip()
        if len(category) > 80:
            raise ValueError("分类名称不能超过 80 个字。")
        shortcut = shortcut.strip()
        if shortcut:
            modifiers, key = parse_shortcut(shortcut)
            shortcut = format_shortcut(modifiers, key)
            reserved = {parse_shortcut(f"Ctrl+Alt+F{number}") for number in (7, 8, 9)}
            if (modifiers, key) in reserved:
                raise ValueError("Ctrl+Alt+F7／F8／F9 用于标记、保存重放和停止，请换一个快捷键。")
            for other in self.library.clips:
                if other.id != clip.id and other.shortcut:
                    try:
                        other_key = parse_shortcut(other.shortcut)
                    except ValueError:
                        continue
                    if other_key == (modifiers, key):
                        raise ValueError(f"这个快捷键已用于「{other.name}」。")
            if self._enable_capture:
                if self.hotkeys.bind(f"sound:{clip.id}", key, shortcut, modifiers=modifiers, hold=hold) is False:
                    raise ValueError("这个快捷键被其他软件占用，原来的设置已保留，请换一个。")
        elif self._enable_capture:
            self.hotkeys.unbind(f"sound:{clip.id}")
        clip.category, clip.shortcut, clip.hold = category, shortcut, bool(hold)
        if favorite is not None:
            if favorite and not clip.favorite:
                clip.board_order = max((c.board_order for c in self.library.clips), default=0) + 1
            clip.favorite = bool(favorite)
        self.library.save()
        if self.clip and self.clip.id == clip.id:
            self.favorite_button.setText("★ 已收藏" if clip.favorite else "☆ 收藏")
        self._refresh_library_item(clip)
        self._refresh_board()

    def _configure_clip(self):
        if not self.clip:
            return
        clip = self.clip
        dialog = QDialog(self)
        dialog.setWindowTitle(f"音效设置 · {clip.name}")
        dialog.setMinimumWidth(440)
        form = QFormLayout(dialog)
        favorite = QCheckBox("显示在常用音效面板")
        favorite.setChecked(clip.favorite)
        form.addRow("收藏", favorite)
        category = QLineEdit(clip.category)
        category.setMaxLength(80)
        category.setPlaceholderText("例如：游戏、聊天、搞笑")
        form.addRow("分类", category)
        shortcut = QKeySequenceEdit(dialog)
        if clip.shortcut:
            shortcut.setKeySequence(clip.shortcut)
        shortcut.setMaximumSequenceLength(1)
        form.addRow("快捷键", shortcut)
        clear = self._button("清除快捷键", shortcut.clear)
        form.addRow("", clear)
        hold = QCheckBox("按住快捷键播放，松开立即停止")
        hold.setChecked(clip.hold)
        form.addRow("播放方式", hold)
        note = self._label("支持字母、数字、F1～F12，可组合 Ctrl／Alt／Shift／Win。面板点击播放完整片段。")
        note.setWordWrap(True)
        form.addRow(note)
        error_label = QLabel("")
        error_label.setStyleSheet("color:#ffb57b;")
        error_label.setWordWrap(True)
        form.addRow(error_label)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setText("保存")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        form.addRow(buttons)
        def save():
            try:
                self._apply_clip_options(clip, category=category.text(), shortcut=shortcut.keySequence().toString(), hold=hold.isChecked(), favorite=favorite.isChecked())
            except ValueError as exc:
                error_label.setText(str(exc))
            else:
                dialog.accept()
                self._status("已保存分类与快捷键；快捷键始终对应这个音效。")
        buttons.accepted.connect(save)
        buttons.rejected.connect(dialog.reject)
        dialog.exec()

    def _save_sound_effect(self):
        if self.audio is None or not self.clip:
            return
        start, end = self.start_spin.value(), self.end_spin.value()
        if end - start < 0.02:
            self._status("请先选择至少 0.02 秒的音频片段。")
            return
        source, rate, origin = self.audio, self.rate, self.clip
        begin, finish = max(0, round(start * rate)), min(len(source), round(end * rate))
        start, end = begin / rate, finish / rate
        cues = crop_subtitles(origin.subtitles, start, end)
        proposed = " ".join(cue["text"].replace("\n", " ") for cue in cues)[:80] or f"{origin.name} · 片段"
        name, accepted = QInputDialog.getText(self, "将选段存成音效", "音效名称", text=proposed)
        if not accepted or not name.strip():
            return
        name = name.strip()[:150]
        path = self.library.new_path()
        settings = asdict(self._effect_settings())
        rvc_settings = self._rvc_settings().to_dict()
        marks = [mark - start for mark in origin.markers if start <= mark <= end]
        board_order = max((clip.board_order for clip in self.library.clips), default=0) + 1
        self.save_sound_button.setEnabled(False)
        def save():
            # Independent raw samples prevent applying stored effects twice.
            raw = source[begin:finish]
            save_audio(path, raw, rate)
            return path, name, raw, rate
        def done(result, error):
            self.save_sound_button.setEnabled(self.audio is not None)
            if error:
                self._error(error)
                return
            clip = self._add_result(result, favorite=True, category="常用音效", board_order=board_order, effects=settings, rvc=rvc_settings, subtitles=cues, markers=marks, source_clip_id=origin.id, source_start=start)
            self.library_tabs.setCurrentIndex(1)
            self._status(f"已收藏「{clip.name}」，选段、音效和音量均已保存；可设置专属快捷键。")
        self._run(save, done)

    def _fill_markers(self, clip):
        self.wave.markers = list(clip.markers)
        self.marker_combo.blockSignals(True)
        self.marker_combo.clear()
        self.marker_combo.addItem("选择标记，定位附近的声音", None)
        for index, mark in enumerate(clip.markers, start=1):
            self.marker_combo.addItem(f"标记 {index} · {mark:.3f} 秒", mark)
        self.marker_combo.blockSignals(False)
        self.marker_bar.setVisible(bool(clip.markers))

    def _jump_marker(self, index):
        mark = self.marker_combo.currentData()
        if mark is None or self.audio is None:
            return
        self.subtitles.clearSelection()
        duration = len(self.audio) / self.rate
        self.start_spin.setValue(max(0, mark - 3))
        self.end_spin.setValue(min(duration, mark + 2))
        self.wave.cursor = mark
        self.wave.update()

    def _schedule_global_search(self, *args):
        self.search_version += 1
        if hasattr(self, "search_timer"):
            self.global_results.setRowCount(0)
            self.search_timer.start()

    def _search_all_subtitles(self):
        self.search_timer.stop()
        query = self.global_search.text().strip()
        self.search_version += 1
        version = self.search_version
        self.global_results.setRowCount(0)
        if not query:
            self.global_count.setText("搜索已有字幕；点击定位，双击本机试听。")
            return
        snapshot = [(clip.id, clip.name, tuple(clip.subtitles)) for clip in self.library.clips]
        self.global_count.setText("正在搜索已保存的字幕……")
        def done(result, error):
            if version != self.search_version or query != self.global_search.text().strip():
                return
            if error:
                self.global_count.setText(error)
                return
            self.global_results.setRowCount(len(result))
            for row, match in enumerate(result):
                payload = (match.clip_id, match.start, match.end, match.text)
                for column, text in enumerate((match.clip_name, f"{match.start:.2f}", match.text)):
                    item = QTableWidgetItem(text)
                    item.setData(Qt.UserRole, payload)
                    item.setToolTip(f"{match.clip_name}\n{match.start:.3f}～{match.end:.3f} 秒\n{match.text}")
                    self.global_results.setItem(row, column, item)
            self.global_count.setText(f"找到 {len(result)} 句{'（最多显示 200 句，请缩小关键词）' if len(result) == 200 else ''}；点击定位，双击本机试听。")
        self._run(lambda: search_subtitle_rows(snapshot, query, limit=200, normalized=True), done)

    def _open_search_result(self, row, preview=False):
        item = self.global_results.item(row, 0)
        if item:
            clip_id, start, end, text = item.data(Qt.UserRole)
            self._activate_clip(clip_id, preview=preview, span=(start, end))

    def _activate_clip(self, clip_id, *, send=False, preview=False, span=None, held_action=None):
        clip = next((c for c in self.library.clips if c.id == clip_id), None)
        if clip is None:
            self._status("该音频已被删除，请重新搜索。")
            return
        self.search.clear()
        self._populate_library(selected=clip.id)
        self.held_action = held_action
        version, request = self.selection_version, self.play_version
        def when_loaded(attempt=0):
            if version != self.selection_version or request != self.play_version:
                return
            if held_action and self.held_action != held_action:
                return
            if self.audio is not None:
                if span:
                    duration = len(self.audio) / self.rate
                    self.start_spin.setValue(min(duration, max(0, span[0])))
                    self.end_spin.setValue(min(duration, max(0, span[1])))
                else:
                    self._full_range()
                if send or preview:
                    self._play(preview=preview, held_action=held_action)
            elif attempt < 200:
                QTimer.singleShot(25, lambda: when_loaded(attempt + 1))
            else:
                self.held_action = None
                self._status("音频仍在载入，请载入完成后再播放。")
        when_loaded()

    def _effect_settings(self):
        return EffectSettings(reverse=self.reverse.isChecked(), semitones=self.pitch.value(), speed=self.speed.value(), preset=self.preset.currentText(), gain_db=self.gain.value(), normalize=self.normalize.isChecked())

    def _restore_effects(self, clip):
        settings = EffectSettings(**clip.effects)
        self.reverse.setChecked(settings.reverse)
        self.pitch.setValue(settings.semitones)
        self.speed.setValue(settings.speed)
        self.preset.setCurrentText(settings.preset)
        self.gain.setValue(round(settings.gain_db))
        self.normalize.setChecked(settings.normalize)
        self._restore_rvc(RvcSettings.from_dict(getattr(clip, "rvc", {})))

    def _remember_clip_effects(self):
        if self.clip and self.audio is not None:
            self.clip.effects = asdict(self._effect_settings())
            self.clip.rvc = self._rvc_settings().to_dict()
            self.library.settings["rvc_last"] = self.clip.rvc
            self.library.save()
            self._status("已记住此音频的音效、RVC 与音量；下次选择或按快捷键会恢复。")

    def _render_function(self):
        if self.audio is None:
            raise ValueError("请先选择并载入音频。")
        start, end = self.start_spin.value(), self.end_spin.value()
        if end - start < 0.02:
            raise ValueError("结束时间至少应比开始时间晚 0.02 秒。")
        begin = max(0, round(start * self.rate))
        finish = min(len(self.audio), round(end * self.rate))
        source = self.audio
        settings = self._effect_settings()
        rvc = self._rvc_settings()
        rate = self.rate
        # Library audio files are immutable; deleting a clip clears the cache.
        identity = self.clip.id if self.clip else id(source)
        runtime = self.rvc_service.runtime_fingerprint()
        cancel = self.render_cancel
        key = (identity, begin, finish, rate, settings, rvc.fingerprint(), runtime)
        return lambda: self.render_cache.get_or_render(
            key, lambda: self.rvc_service.render(source[begin:finish], rate, rvc, settings, cancel=cancel, runtime_fingerprint=runtime)
        )

    def _ensure_route(self, preview):
        if not self.engine:
            raise ValueError("音频设备未初始化。")
        if preview:
            output = self.engine.default_output_id()
            mic = None
            if self.preview_engine is None:
                self.preview_engine = AudioEngine()
            if output != self.preview_route:
                self.preview_engine.start_output(output, None)
                self.preview_route = output
            return self.preview_engine
        else:
            self._check_live_route()
            output = self.output_combo.currentData()
            mic = self.mic_combo.currentData() if self.mix_mic.isChecked() else None
        if output is None:
            raise ValueError("请选择一个音频输出设备。")
        if self.mix_mic.isChecked() and not preview and mic is None:
            raise ValueError("没有真人麦克风，请连接后刷新，或关闭同时传送麦克风。")
        route = (output, mic)
        if route != self.route:
            self.engine.start_output(output, mic, self.mic_gain.value() / 100)
            self.route = route
        return self.engine

    def _play(self, preview=False, held_action=None):
        self._stop()
        try:
            original_render = self._render_function()
            mode = self.voice_mode.currentData()
            def render():
                data, rate = original_render()
                return (data if preview or mode == "stereo" else voice_compatible_clip(data, mode)), rate
        except Exception as exc:
            self._status(str(exc))
            return
        self.held_action = held_action
        self.play_version += 1
        version = self.play_version
        selection = self.selection_version
        loop = self.loop.isChecked()
        start = self.start_spin.value()
        end = self.end_spin.value()
        reverse = self.reverse.isChecked()
        preset_name = self._effect_settings().preset
        tail_seconds = (CATALOG[preset_name].tail_seconds if preset_name in CATALOG else
                        {"回声": 1.2, "佛祖回声": 2.4}.get(preset_name, 0.0))
        self._status("正在处理选中的片段……")
        def done(result, error):
            if version != self.play_version or selection != self.selection_version:
                return
            if error:
                self._error(error)
                return
            try:
                audio, rate = result
                output_engine = self._ensure_route(preview)
                output_engine.play_clip(audio, rate, loop=loop)
                self.active_engine = output_engine
                self.started_at = time.monotonic()
                self.played_duration = len(audio) / rate
                self.playback_body_duration = max(1 / rate, self.played_duration - tail_seconds)
                self.playback_start, self.playback_end = start, end
                self.playback_reverse, self.playback_loop = reverse, loop
                self.wave.cursor = end if reverse else start
                self._status("本机试听中。" if preview else "正在播放到选定的语音输出。")
            except Exception as exc:
                self.route = None
                self._error(str(exc))
        self._run(render, done)

    def _stop(self):
        self.render_cancel.set()
        self.render_cancel = threading.Event()
        self.rvc_service.cancel_render()
        self.render_cache.discard_pending()
        self.wave.cursor = self._current_playback_position()
        self.wave.update()
        self.play_version += 1
        self.held_action = None
        if self.engine:
            self.engine.stop_clip()
        if self.preview_engine:
            self.preview_engine.stop_clip()
        self.started_at = 0
        self.active_engine = None

    def _routing_changed(self, *args):
        self._remember_devices()
        self._route_hint()
        self._stop_system_relay()
        if not self.engine:
            return
        self.engine.stop_output()
        self.route = None
        if self.mix_mic.isChecked():
            try:
                self._ensure_route(False)
            except Exception as exc:
                if self.live_mode.currentData() != "off" and self.live_processor is None:
                    self.mix_mic.blockSignals(True)
                    self.mix_mic.setChecked(False)
                    self.mix_mic.blockSignals(False)
                self._status(str(exc))

    def _route_hint(self):
        output_name = self.output_combo.currentText().lower()
        if "voicemeeter" in output_name:
            text = "语音软件的麦克风选择对应的 VoiceMeeter Output。"
            if self.system_relay_toggle.isChecked():
                text += "转播时请关闭这路输入回到捕获耳机的 A1 监听，保留需要的 B1 / B2 输出。"
        elif "cable" in output_name:
            text = "已选择虚拟音频设备；语音软件的麦克风选 CABLE Output。"
        else:
            text = "当前输出到普通扬声器；要传给语音软件，请安装虚拟音频线并选 CABLE Input。"
        self.route_hint.setText(text)

    def _mic_gain_changed(self, value):
        if self.engine:
            self.engine.set_mic_gain(value / 100)

    def _stop_system_relay(self):
        stop = getattr(self.engine, "stop_system_relay", None)
        if stop:
            stop()
        self.system_relay_toggle.blockSignals(True)
        self.system_relay_toggle.setChecked(False)
        self.system_relay_toggle.blockSignals(False)
        self._route_hint()

    def _toggle_system_relay(self, enabled):
        if not enabled:
            self._stop_system_relay()
            self._status("电脑声音转播已关闭。")
            return
        try:
            source = self.source_combo.currentData()
            if source is None:
                raise ValueError("请先选择电脑声音来源。")
            start = getattr(self.engine, "start_system_relay", None)
            if start is None:
                raise ValueError("当前音频引擎不支持电脑声音转播。")
            self._ensure_route(False)
            start(source, gain=self.system_relay_gain.value() / 100)
            self._route_hint()
            self._status("电脑声音正在转播到选定的语音输出。")
        except Exception as exc:
            self._stop_system_relay()
            self._error(f"电脑声音转播未启动：{exc}")

    def _system_relay_gain_changed(self, value):
        self.system_relay_gain_label.setText(f"{value}%")
        setter = getattr(self.engine, "set_system_relay_gain", None)
        if setter:
            setter(value / 100)

    def _voice_mode_changed(self, *args):
        self.library.settings["voice_mode"] = self.voice_mode.currentData()
        self.library.save()
        self._status("语音声道设置将在下次播放到语音时生效。")

    def _separate_vocals(self):
        if self.separation_running or self.clip is None or self.audio is None:
            return
        start, end = self.start_spin.value(), self.end_spin.value()
        begin, finish = max(0, round(start * self.rate)), min(len(self.audio), round(end * self.rate))
        if end - start < 0.02 or finish <= begin:
            self._status("请先选择至少 0.02 秒的音频范围。")
            return
        # Capture the original selection before the worker starts. Changing clips
        # or effects while it runs cannot change this separation request.
        snapshot = np.array(self.audio[begin:finish], copy=True)
        rate = self.rate
        origin_id, origin_name = self.clip.id, self.clip.name
        cues = crop_subtitles(self.clip.subtitles, start, end)
        runtime = dict(self.rvc_service.runtime)
        cancel = self.separation_cancel = threading.Event()
        self.separation_job_key = None
        self.separation_running = True
        self.separation_button.setEnabled(False)
        self.cancel_separation_button.setEnabled(True)
        self.separation_status.setText("正在加载分离模型……")

        def work():
            from .separation import SeparationService
            service = SeparationService(runtime)
            try:
                return service.separate(
                    snapshot, rate, cancel=cancel, progress=self.separation_signals.progress.emit,
                )
            finally:
                service.close()

        def done(result, error):
            self.separation_running = False
            self.separation_job_key = None
            self.separation_button.setEnabled(self.clip is not None and self.audio is not None)
            self.cancel_separation_button.setEnabled(False)
            if cancel.is_set():
                self.separation_status.setText("人声 / 伴奏分离已取消。")
                return
            if error:
                self.separation_status.setText("分离失败；原音频保留，可重试。")
                self._error(error)
                return
            vocals, background, output_rate = result
            paths = [self.library.new_path(), self.library.new_path()]
            previous_clips = list(self.library.clips)
            try:
                save_audio(paths[0], vocals, output_rate)
                save_audio(paths[1], background, output_rate)
                self.library.add(paths[0], f"{origin_name[:140]} · 人声", len(vocals), output_rate,
                                 subtitles=cues, source_clip_id=origin_id, source_start=start)
                self.library.add(paths[1], f"{origin_name[:140]} · 伴奏", len(background), output_rate,
                                 source_clip_id=origin_id, source_start=start)
            except Exception as exc:
                self.library.clips[:] = previous_clips
                for path in paths:
                    path.unlink(missing_ok=True)
                try:
                    self.library.save()
                except OSError:
                    logging.exception("Could not restore library after separation save failed")
                self.separation_status.setText("分离结果保存失败；原音频保留。")
                self._error(str(exc))
                return
            self._populate_library(preserve_selection=True)
            self._schedule_global_search()
            self.separation_status.setText("已另存人声和伴奏；可在音频库中选择试听。")
            self._status(f"已分离 {origin_name} 的选段，新增人声和伴奏两条音频。")

        try:
            job = self._run(work, done)
            self.separation_job_key = getattr(job, "key", None)
        except Exception as exc:
            done(None, str(exc))

    def _cancel_separation(self):
        self.separation_cancel.set()
        self.job_progress.pop(self.separation_job_key, None)
        self._refresh_loading_progress()
        self.cancel_separation_button.setEnabled(False)
        self.separation_status.setText("正在取消人声 / 伴奏分离……")

    @Slot(float, str)
    def _separation_progress(self, progress, message):
        if self.separation_running and not self.separation_cancel.is_set():
            self.separation_status.setText(f"{message} · {round(min(1.0, max(0.0, progress)) * 100)}%" if progress > 0 else message)
            self._update_job_progress(self.separation_job_key, progress, message)

    def _export(self):
        if not self.clip:
            return
        try:
            render = self._render_function()
        except Exception as exc:
            self._error(str(exc))
            return
        filename, _ = QFileDialog.getSaveFileName(self, "导出选段和音效", f"{self.clip.name}-片段.wav", "WAV 音频 (*.wav)")
        if not filename:
            return
        destination = Path(filename)
        if destination.suffix.lower() != ".wav":
            destination = destination.with_suffix(".wav")
        if destination.exists() and QMessageBox.question(self, "覆盖文件", f"覆盖 {destination.name}？", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        def save():
            audio, rate = render()
            save_audio(destination, audio, rate)
            return destination
        self._run(save, lambda result, error: self._error(error) if error else self._status(f"已导出：{result}"))

    def _fill_subtitles(self):
        self.subtitles.blockSignals(True)
        entries = self.clip.subtitles if self.clip else []
        self.subtitles.setRowCount(len(entries))
        for row, entry in enumerate(entries):
            for col, value in enumerate((entry["start"], entry["end"], entry["text"])):
                text = f"{float(value):.3f}" if col < 2 else str(value)
                self.subtitles.setItem(row, col, QTableWidgetItem(text))
        self.subtitles.blockSignals(False)
        self._filter_subtitles()

    def _filter_subtitles(self, *args):
        query = self.subtitle_search.text().strip().lower()
        for row in range(self.subtitles.rowCount()):
            item = self.subtitles.item(row, 2)
            self.subtitles.setRowHidden(row, bool(query and query not in item.text().lower()))

    def _subtitle_selection(self):
        if not self.clip or self.audio is None:
            return
        rows = sorted({index.row() for index in self.subtitles.selectedIndexes() if not self.subtitles.isRowHidden(index.row())})
        if rows:
            duration = len(self.audio) / self.rate
            self.start_spin.setValue(min(duration, min(float(self.clip.subtitles[r]["start"]) for r in rows)))
            self.end_spin.setValue(min(duration, max(float(self.clip.subtitles[r]["end"]) for r in rows)))

    def _apply_subtitles(self, clip, entries):
        clip.subtitles = [asdict(entry) for entry in entries]
        self.library.save()
        if self.clip and self.clip.id == clip.id:
            self._fill_subtitles()
        self._status(f"已保存 {len(entries)} 条字幕；点击字幕即可选中对应音频。")
        self._schedule_global_search()

    def _transcribe(self):
        if not self.clip or self.asr_running:
            self._status("请先选择一个音频。" if not self.clip else "字幕识别正在进行中。")
            return
        clip = self.clip
        self.asr_running = True
        self.asr_job_key = None
        self.asr_cancel.clear()
        self.transcribe_button.setEnabled(False)
        self.cancel_asr_button.setEnabled(True)
        self.asr_status.setText("正在加载本地语音模型，请稍候……")
        model = self.model.currentData()
        package_root = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1] / "portable" / "SoundDeck"
        bundled = package_root / "models" / model
        model_path = bundled if (bundled / "model.bin").is_file() else None
        def work():
            return transcribe(self.library.path(clip), model_name=model, cache_dir=self.library.root / "models", progress=self.asr_signals.progress.emit, cancel_event=self.asr_cancel, model_path=model_path)
        def done(result, error):
            self.asr_running = False
            self.asr_job_key = None
            self.transcribe_button.setEnabled(True)
            self.cancel_asr_button.setEnabled(False)
            if error:
                if self.asr_cancel.is_set():
                    self.asr_status.setText("字幕识别已取消。")
                else:
                    self.asr_status.setText("字幕提取失败；可重试或导入 SRT。")
                    self._error(error)
            elif clip in self.library.clips:
                self._apply_subtitles(clip, result)
                self.asr_status.setText(f"识别完成 · {len(result)} 条字幕；可按字幕精确选段。" if result else "未识别到人声，可导入 SRT 或手动选择片段。")
        job = self._run(work, done)
        self.asr_job_key = getattr(job, "key", None)

    def _cancel_transcribe(self):
        self.asr_cancel.set()
        self.job_progress.pop(self.asr_job_key, None)
        self._refresh_loading_progress()
        self.cancel_asr_button.setEnabled(False)
        self.asr_status.setText("正在取消；当前模型下载或推理结束后生效。")

    @Slot(float, str)
    def _asr_progress(self, progress, message):
        self.asr_status.setText(f"{message} · {int(progress)}%" if progress > 0 else message)
        self._update_job_progress(self.asr_job_key, progress / 100, message)

    def _import_srt(self):
        if not self.clip:
            self._status("请先选择与字幕对应的音频。")
            return
        filename, _ = QFileDialog.getOpenFileName(self, "导入字幕", "", "SRT 字幕 (*.srt)")
        if filename:
            try:
                self._apply_subtitles(self.clip, import_srt(Path(filename)))
            except Exception as exc:
                self._error(str(exc))

    def _export_srt(self):
        if not self.clip or not self.clip.subtitles:
            self._status("请先提取或导入字幕。")
            return
        filename, _ = QFileDialog.getSaveFileName(self, "导出字幕", f"{self.clip.name}.srt", "SRT 字幕 (*.srt)")
        if filename:
            try:
                path = Path(filename).with_suffix(".srt")
                export_srt(path, [Subtitle(**entry) for entry in self.clip.subtitles])
                self._status(f"已导出字幕：{path}")
            except Exception as exc:
                self._error(str(exc))

    def _on_hotkey(self, action):
        if action == "replay":
            self._save_replay()
        elif action == "stop":
            self._stop()
        elif action == "mark":
            self._mark_replay()
        elif action.startswith("sound:"):
            clip_id = action.split(":", 1)[1]
            clip = next((c for c in self.library.clips if c.id == clip_id), None)
            if clip:
                self._activate_clip(clip.id, send=True, held_action=action if clip.hold else None)
        elif action.startswith("clip:"):
            index = int(action.split(":")[1])
            if index < len(self.library.clips):
                self._activate_clip(self.library.clips[index].id, send=True)

    def _on_hotkey_released(self, action):
        if action == self.held_action:
            self._stop()

    def _tick(self):
        self._tick_live_voice()
        if not self.engine:
            self.replay_status.setText("设备未就绪")
            return
        if self.system_relay_toggle.isChecked() and not getattr(self.engine, "system_relay_enabled", False):
            error = getattr(self.engine, "system_relay_error", "")
            self._stop_system_relay()
            self._status(f"电脑声音转播已停止：{error}" if error else "电脑声音转播已停止，请重新开启。")
        seconds = self.engine.replay_seconds
        if self.engine.replay_enabled:
            self.replay_status.setText(f"保留 {clock_text(seconds)} / 01:00")
        else:
            self.replay_status.setText("即时重放已关闭")
        self.meter.setValue(round(min(1.0, self.engine.output_peak) * 100))
        limited_gain = getattr(self.engine, "limiter_gain", 1.0)
        if limited_gain < 0.9:
            self.mix_warning.setText(f"叠加音量过高，已自动降低 {-20 * math.log10(max(limited_gain, 1e-6)):.1f} dB；可调低片段或麦克风音量。")
        else:
            self.mix_warning.clear()
        if self.engine.recording:
            self.record_button.setText(f"■ 保存录音  {clock_text(self.engine.record_seconds)}")
        elif not self.source_combo.isEnabled():
            # Auto-limit / device failure: finalize a partial recording instead of losing it.
            self._record_finalize()
        if self.started_at and self.played_duration > 0:
            if self.active_engine and self.active_engine.playing:
                self.wave.cursor = self._current_playback_position()
                self.wave.update()
            else:
                self.wave.cursor = self.playback_start if self.playback_reverse else self.playback_end
                self.wave.update()
                self.started_at = 0
                self._stop()
        error = self.engine.last_error
        if error and error != self.seen_error:
            self.seen_error = error
            self._status(f"音频设备提示：{error}")

    def _record_finalize(self):
        try:
            path = self.engine.stop_recording()
            self.source_combo.setEnabled(True)
            self.record_button.setText("● 开始录音")
            if path and Path(path).exists():
                self._run(lambda: (Path(path), f"录音 {datetime.now():%m-%d %H-%M-%S}", *load_audio(Path(path))), self._audio_saved)
        except Exception as exc:
            self.source_combo.setEnabled(True)
            self._status(str(exc))

    def closeEvent(self, event):
        if not self._quitting and self.app_settings.close_to_tray and self._tray_ready():
            # Keep the voice changer and hotkeys running in the background.
            event.ignore()
            self.hide()
            if not getattr(self, "_tray_hint_shown", False):
                self._tray_hint_shown = True
                self.tray.notify("SoundDeck 仍在运行", "已隐藏到托盘。右键托盘图标可以退出。")
            return
        self.live_cancel.set()
        self.render_cancel.set()
        self.rvc_service.cancel_render()
        self.asr_cancel.set()
        self.separation_cancel.set()
        if self.jobs:
            QMessageBox.information(self, "任务仍在运行", "请等待音频处理或字幕识别完成后再关闭。模型首次下载可能需要几分钟。")
            event.ignore()
            return
        try:
            if self.engine and self.engine.recording:
                path = self.engine.stop_recording()
                if path and Path(path).exists():
                    data, rate = load_audio(Path(path))
                    self.library.add(Path(path), f"录音 {datetime.now():%m-%d %H-%M-%S}", len(data), rate)
            self._closing = True
            QApplication.instance().removeEventFilter(self)
            self.timer.stop()
            self.hotkeys.close()
            if self.engine:
                self.engine.close()
            if self.preview_engine:
                self.preview_engine.close()
            self.live_cancel.set()
            self.rvc_service.close()
            self.library.save()
            if self.tray is not None:
                self.tray.close()
        except Exception as exc:
            logging.exception("Close failed")
            self._status(str(exc))
        event.accept()
        if self.tray is not None:
            # The application no longer quits with its last window.
            QTimer.singleShot(0, QApplication.instance().quit)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("SoundDeck")
    app.setOrganizationName("SoundDeck")
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    app.setFont(QFont("Microsoft YaHei UI", 10))
    root = Path(QStandardPaths.writableLocation(QStandardPaths.AppLocalDataLocation))
    root.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=root / "sounddeck.log", encoding="utf-8", level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    app.setWindowIcon(make_app_icon())
    window = MainWindow(root)
    # With a tray icon the program may outlive its (hidden) window.
    app.setQuitOnLastWindowClosed(False)
    if window.app_settings.start_in_tray and window._tray_ready():
        window.tray.set_tooltip("SoundDeck · 已在后台运行")
    else:
        window.show()
    return app.exec()
