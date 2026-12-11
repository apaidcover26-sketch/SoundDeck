"""Program preferences, the settings dialog, the application icon and the tray icon."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QAction, QColor, QIcon, QLinearGradient, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFrame, QLabel, QMenu, QSystemTrayIcon, QVBoxLayout,
)

LIVE_HOPS = ((120, "低延迟 · 120 毫秒（更吃显卡）"), (160, "均衡 · 160 毫秒（推荐）"),
             (240, "稳定 · 240 毫秒"), (320, "最稳 · 320 毫秒（延迟最高）"))


@dataclass(frozen=True)
class AppSettings:
    gpu_priority: bool = True       # live worker asks for first call on the GPU
    live_hop_ms: int = 160          # length of one live block
    tray_icon: bool = True
    close_to_tray: bool = False
    minimize_to_tray: bool = False
    start_in_tray: bool = False

    @classmethod
    def from_dict(cls, values) -> "AppSettings":
        """Restore saved preferences; anything missing or malformed keeps its default."""
        defaults = cls()
        if not isinstance(values, dict):
            return defaults
        result = {}
        for item in fields(cls):
            value = values.get(item.name, getattr(defaults, item.name))
            if item.name == "live_hop_ms":
                valid = isinstance(value, int) and not isinstance(value, bool) and value in {hop for hop, _ in LIVE_HOPS}
            else:
                valid = isinstance(value, bool)
            result[item.name] = value if valid else getattr(defaults, item.name)
        return cls(**result)

    def to_dict(self) -> dict:
        return asdict(self)


def make_app_icon() -> QIcon:
    """Gradient tile with a small waveform; drawn here so no image file ships."""
    icon = QIcon()
    for size in (16, 24, 32, 48, 64, 128, 256):
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        gradient = QLinearGradient(0, 0, size, size)
        gradient.setColorAt(0.0, QColor("#8b5cf6"))
        gradient.setColorAt(1.0, QColor("#38a8ff"))
        tile = QPainterPath()
        tile.addRoundedRect(QRectF(0, 0, size, size), size * 0.24, size * 0.24)
        painter.fillPath(tile, gradient)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#ffffff"))
        bars = (0.30, 0.58, 0.86, 0.50, 0.24)
        width = size * 0.085
        gap = (size * 0.64 - width * len(bars)) / (len(bars) - 1)
        for index, height in enumerate(bars):
            left = size * 0.18 + index * (width + gap)
            tall = size * 0.62 * height
            painter.drawRoundedRect(QRectF(left, (size - tall) / 2, width, tall), width / 2, width / 2)
        painter.end()
        icon.addPixmap(pixmap)
    return icon


class SettingsDialog(QDialog):
    def __init__(self, settings: AppSettings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("设置")
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 16)
        layout.setSpacing(8)

        def heading(text):
            label = QLabel(text)
            label.setObjectName("group")
            layout.addSpacing(4)
            layout.addWidget(label)

        def note(text):
            label = QLabel(text)
            label.setObjectName("hint")
            label.setWordWrap(True)
            label.setContentsMargins(26, 0, 0, 4)
            layout.addWidget(label)

        def check(text, value, hint):
            box = QCheckBox(text)
            box.setChecked(value)
            layout.addWidget(box)
            note(hint)
            return box

        heading("实时变声")
        self.gpu_priority = check(
            "游戏时优先保证变声（提高变声进程的显卡优先级）", settings.gpu_priority,
            "游戏把显卡占满时，让变声的计算可以插队，避免断续。变声每次计算时游戏会让出少量显卡时间。"
            "修改后在实时变声处点击「应用」生效。")
        row = QLabel("每次处理的语音长度")
        layout.addWidget(row)
        self.live_hop = QComboBox()
        for hop, label in LIVE_HOPS:
            self.live_hop.addItem(label, hop)
        self.live_hop.setCurrentIndex(max(0, self.live_hop.findData(settings.live_hop_ms)))
        layout.addWidget(self.live_hop)
        note("越短延迟越低，但每秒调用显卡的次数越多。游戏时仍然断续就选更长的。修改后点击「应用」生效。")

        line = QFrame()
        line.setObjectName("divider")
        line.setFixedHeight(1)
        layout.addWidget(line)
        heading("窗口与托盘")
        self.tray_icon = check("在任务栏右下角显示托盘图标", settings.tray_icon,
                               "右键托盘图标可以显示窗口或退出；左键点击切换显示和隐藏。")
        self.close_to_tray = check("点关闭按钮时隐藏到托盘，不退出", settings.close_to_tray,
                                   "变声和快捷键继续在后台工作。要退出请右键托盘图标选「退出」。")
        self.minimize_to_tray = check("最小化时隐藏到托盘", settings.minimize_to_tray,
                                      "最小化后不占任务栏位置。")
        self.start_in_tray = check("启动时直接隐藏到托盘", settings.start_in_tray,
                                   "开机或启动后不弹出主窗口。")
        for box in (self.close_to_tray, self.minimize_to_tray, self.start_in_tray):
            self.tray_icon.toggled.connect(box.setEnabled)
            box.setEnabled(settings.tray_icon)

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setText("保存")
        buttons.button(QDialogButtonBox.Save).setObjectName("primary")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addSpacing(6)
        layout.addWidget(buttons)

    def result_settings(self) -> AppSettings:
        tray = self.tray_icon.isChecked()
        return AppSettings(
            gpu_priority=self.gpu_priority.isChecked(), live_hop_ms=int(self.live_hop.currentData()),
            tray_icon=tray, close_to_tray=tray and self.close_to_tray.isChecked(),
            minimize_to_tray=tray and self.minimize_to_tray.isChecked(),
            start_in_tray=tray and self.start_in_tray.isChecked())


class Tray:
    """Tray icon with show/quit actions; inert when the desktop has no tray."""

    def __init__(self, window, icon: QIcon, on_quit):
        self.window = window
        self.icon = None
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        self.icon = QSystemTrayIcon(icon, window)
        self.icon.setToolTip("SoundDeck")
        menu = QMenu()
        show = QAction("显示主窗口", menu)
        show.triggered.connect(self.show_window)
        leave = QAction("退出 SoundDeck", menu)
        leave.triggered.connect(on_quit)
        menu.addAction(show)
        menu.addSeparator()
        menu.addAction(leave)
        self.menu = menu
        self.icon.setContextMenu(menu)
        self.icon.activated.connect(self._activated)

    @property
    def available(self) -> bool:
        return self.icon is not None and self.icon.isVisible()

    def set_visible(self, visible: bool):
        if self.icon is not None:
            self.icon.setVisible(bool(visible))

    def set_tooltip(self, text: str):
        if self.icon is not None:
            self.icon.setToolTip(text[:120])

    def notify(self, title: str, text: str):
        if self.available:
            self.icon.showMessage(title, text, self.icon.icon(), 3000)

    def show_window(self):
        window = self.window
        window.setWindowState(window.windowState() & ~Qt.WindowMinimized)
        window.show()
        window.raise_()
        window.activateWindow()

    def _activated(self, reason):
        if reason in (QSystemTrayIcon.Trigger, QSystemTrayIcon.DoubleClick):
            if self.window.isVisible() and not self.window.isMinimized():
                self.window.hide()
            else:
                self.show_window()

    def close(self):
        if self.icon is not None:
            self.icon.hide()
