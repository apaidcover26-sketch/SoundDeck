"""Large sound tiles whose internal drag actually changes their saved order."""
from __future__ import annotations

from PySide6.QtCore import QMimeData, QSize, Qt, Signal
from PySide6.QtGui import QDrag
from PySide6.QtWidgets import QApplication, QAbstractItemView, QListView, QListWidget


MIME_SOUND = "application/x-sounddeck-sound"


class SoundboardList(QListWidget):
    orderChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setViewMode(QListView.IconMode)
        self.setResizeMode(QListView.Adjust)
        self.setMovement(QListView.Static)
        self.setGridSize(QSize(132, 104))
        self.setWordWrap(True)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setDragDropMode(QAbstractItemView.InternalMove)
        self.setDefaultDropAction(Qt.MoveAction)
        self.setAcceptDrops(True)
        self._press_position = None
        self._suppress_click_release = False

    def mousePressEvent(self, event):
        self._suppress_click_release = False
        self._press_position = (
            event.position().toPoint()
            if event.button() == Qt.LeftButton and self.indexAt(event.position().toPoint()).isValid()
            else None
        )
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        # Qt intentionally never starts IconMode drags with movement=Static.
        # Detect only our own item gesture while keeping free icon moves off.
        if self._suppress_click_release and event.buttons() & Qt.LeftButton:
            event.accept()
            return
        if (self._can_reorder() and self._press_position is not None
                and event.buttons() & Qt.LeftButton
                and (event.position().toPoint() - self._press_position).manhattanLength()
                >= QApplication.startDragDistance()):
            self._press_position = None
            self._suppress_click_release = True
            self.startDrag(Qt.MoveAction)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._press_position = None
        if self._suppress_click_release:
            self._suppress_click_release = False
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _can_reorder(self) -> bool:
        return self.dragDropMode() == QAbstractItemView.InternalMove

    def move_item(self, source_row: int, target_row: int) -> bool:
        """Move a tile to its final row, emitting once only for a real change."""
        if not self._can_reorder() or not (0 <= source_row < self.count() and 0 <= target_row < self.count()):
            return False
        if source_row == target_row:
            return False
        item = self.takeItem(source_row)
        self.insertItem(target_row, item)
        self.setCurrentItem(item)
        self.orderChanged.emit()
        return True

    def startDrag(self, supported_actions):
        if not self._can_reorder():
            return
        item = self.currentItem()
        if item is None or not item.isSelected():
            return
        clip_id = item.data(Qt.UserRole)
        if not isinstance(clip_id, str) or not clip_id:
            return
        mime = QMimeData()
        mime.setData(MIME_SOUND, clip_id.encode("utf-8"))
        drag = QDrag(self)
        drag.setMimeData(mime)
        # The base implementation removes its source after a successful move.
        # This custom drag leaves removal entirely to our explicit drop handler.
        drag.exec(Qt.MoveAction)

    def _drag_row(self, event) -> int | None:
        if not self._can_reorder() or event.source() is not self:
            return None
        mime = event.mimeData()
        if not mime.hasFormat(MIME_SOUND):
            return None
        try:
            payload = bytes(mime.data(MIME_SOUND))
            if not payload or len(payload) > 512:
                return None
            clip_id = payload.decode("utf-8")
        except UnicodeDecodeError:
            return None
        for row in range(self.count()):
            if self.item(row).data(Qt.UserRole) == clip_id:
                return row
        return None

    def dragEnterEvent(self, event):
        self._accept_internal_drag(event)

    def dragMoveEvent(self, event):
        self._accept_internal_drag(event)

    def _accept_internal_drag(self, event):
        if self._drag_row(event) is None:
            event.ignore()
        else:
            event.setDropAction(Qt.MoveAction)
            event.accept()

    def dropEvent(self, event):
        source_row = self._drag_row(event)
        if source_row is None:
            event.ignore()
            return
        target = self.indexAt(event.position().toPoint())
        target_row = target.row() if target.isValid() else self.count() - 1
        self.move_item(source_row, target_row)
        event.setDropAction(Qt.MoveAction)
        event.accept()
