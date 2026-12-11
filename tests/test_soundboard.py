import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QEvent, QMimeData, QPoint, QPointF, QSize, Qt
from PySide6.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QAbstractItemView, QListView, QListWidgetItem

from sounddeck import soundboard
from sounddeck.soundboard import MIME_SOUND, SoundboardList


@pytest.fixture(scope="module")
def application():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def board(application):
    widget = SoundboardList()
    widget.resize(320, 400)
    for name in ("A", "B", "C", "D"):
        item = QListWidgetItem(name)
        item.setData(Qt.UserRole, f"clip-{name}")
        item.setSizeHint(QSize(128, 98))
        widget.addItem(item)
    widget.show()
    application.processEvents()
    yield widget
    widget.close()


def order(board):
    return [board.item(i).data(Qt.UserRole) for i in range(board.count())]


def mime_for(clip_id):
    mime = QMimeData()
    mime.setData(MIME_SOUND, clip_id.encode("utf-8"))
    return mime


class SyntheticDrop(QDropEvent):
    def __init__(self, owner, position, mime):
        super().__init__(QPointF(position), Qt.MoveAction, mime, Qt.LeftButton, Qt.NoModifier)
        self.owner = owner
        self._mime = mime

    def source(self):
        return self.owner


class SyntheticEnter(QDragEnterEvent):
    def __init__(self, owner, mime):
        super().__init__(QPoint(5, 5), Qt.MoveAction, mime, Qt.LeftButton, Qt.NoModifier)
        self.owner = owner
        self._mime = mime

    def source(self):
        return self.owner


class SyntheticMove(QDragMoveEvent):
    def __init__(self, owner, mime):
        super().__init__(QPoint(5, 5), Qt.MoveAction, mime, Qt.LeftButton, Qt.NoModifier)
        self.owner = owner
        self._mime = mime

    def source(self):
        return self.owner


def test_soundboard_uses_static_tiles_and_internal_move(board):
    assert board.viewMode() == QListView.IconMode
    assert board.movement() == QListView.Static
    assert board.gridSize() == QSize(132, 104)
    assert board.dragDropMode() == QAbstractItemView.InternalMove


def test_explicit_move_changes_model_order_and_emits_once(board):
    changes = []
    board.orderChanged.connect(lambda: changes.append(order(board)))
    moved = board.item(0)
    assert board.move_item(0, 2)
    assert order(board) == ["clip-B", "clip-C", "clip-A", "clip-D"]
    assert board.item(2) is moved
    assert board.currentItem() is moved
    assert changes == [["clip-B", "clip-C", "clip-A", "clip-D"]]
    assert board.move_item(3, 0)
    assert order(board) == ["clip-D", "clip-B", "clip-C", "clip-A"]
    assert len(changes) == 2


@pytest.mark.parametrize("source,target", [(0, 0), (-1, 2), (0, -1), (4, 0), (0, 4)])
def test_unchanged_or_invalid_move_does_not_emit(board, source, target):
    changes = []
    board.orderChanged.connect(lambda: changes.append(True))
    assert not board.move_item(source, target)
    assert order(board) == ["clip-A", "clip-B", "clip-C", "clip-D"]
    assert changes == []


def test_drop_on_tile_reorders_model_instead_of_moving_icon(board, application):
    changes = []
    board.orderChanged.connect(lambda: changes.append(order(board)))
    target = board.visualItemRect(board.item(2)).center()
    event = SyntheticDrop(board, target, mime_for("clip-A"))
    board.dropEvent(event)
    application.processEvents()
    assert event.isAccepted()
    assert event.dropAction() == Qt.MoveAction
    assert order(board) == ["clip-B", "clip-C", "clip-A", "clip-D"]
    assert changes == [order(board)]
    assert board.count() == 4


def test_drop_in_blank_area_appends_without_duplicate_or_removal(board):
    event = SyntheticDrop(board, QPoint(10, 360), mime_for("clip-A"))
    board.dropEvent(event)
    assert event.isAccepted()
    assert order(board) == ["clip-B", "clip-C", "clip-D", "clip-A"]
    assert len(set(order(board))) == 4


def test_drop_on_same_tile_is_accepted_without_false_order_change(board):
    changes = []
    board.orderChanged.connect(lambda: changes.append(True))
    event = SyntheticDrop(board, board.visualItemRect(board.item(0)).center(), mime_for("clip-A"))
    board.dropEvent(event)
    assert event.isAccepted()
    assert changes == []
    assert order(board) == ["clip-A", "clip-B", "clip-C", "clip-D"]


@pytest.mark.parametrize("event_class,method", [
    (SyntheticEnter, "dragEnterEvent"), (SyntheticMove, "dragMoveEvent")])
def test_drag_enter_and_move_accept_only_own_sound_payload(board, event_class, method):
    event = event_class(board, mime_for("clip-A"))
    getattr(board, method)(event)
    assert event.isAccepted()
    assert event.dropAction() == Qt.MoveAction
    foreign = event_class(object(), mime_for("clip-A"))
    getattr(board, method)(foreign)
    assert not foreign.isAccepted()


@pytest.mark.parametrize("payload", [b"", b"clip-missing", b"\xff", b"A" * 513])
def test_drop_rejects_invalid_payload(board, payload):
    mime = QMimeData()
    mime.setData(MIME_SOUND, payload)
    event = SyntheticDrop(board, QPoint(5, 5), mime)
    board.dropEvent(event)
    assert not event.isAccepted()
    assert order(board) == ["clip-A", "clip-B", "clip-C", "clip-D"]


def test_drop_rejects_external_widget_and_other_mime(board):
    for owner, mime in [(object(), mime_for("clip-A")), (board, QMimeData())]:
        event = SyntheticDrop(owner, QPoint(5, 5), mime)
        board.dropEvent(event)
        assert not event.isAccepted()
    assert order(board) == ["clip-A", "clip-B", "clip-C", "clip-D"]


def test_category_filter_no_drag_drop_disables_drag_and_model_move(board):
    board.setDragDropMode(QAbstractItemView.NoDragDrop)
    event = SyntheticDrop(board, QPoint(5, 5), mime_for("clip-A"))
    board.dropEvent(event)
    assert not event.isAccepted()
    assert not board.move_item(0, 3)
    assert order(board) == ["clip-A", "clip-B", "clip-C", "clip-D"]


def test_own_start_drag_does_not_delete_source_after_success(board, monkeypatch):
    drags = []
    class FakeDrag:
        def __init__(self, owner):
            self.owner = owner
            drags.append(self)
        def setMimeData(self, mime):
            self.mime = mime
        def exec(self, actions):
            assert actions == Qt.MoveAction
            event = SyntheticDrop(board, board.visualItemRect(board.item(2)).center(), self.mime)
            board.dropEvent(event)
            return Qt.MoveAction
    monkeypatch.setattr(soundboard, "QDrag", FakeDrag)
    board.setCurrentRow(0)
    board.startDrag(Qt.MoveAction)
    assert len(drags) == 1
    assert drags[0].owner is board
    assert order(board) == ["clip-B", "clip-C", "clip-A", "clip-D"]
    assert board.count() == 4


def test_start_drag_is_disabled_without_selected_sound_or_with_filter(board, monkeypatch):
    def should_not_drag(*args):
        raise AssertionError("unexpected drag")
    monkeypatch.setattr(soundboard, "QDrag", should_not_drag)
    board.clearSelection()
    board.startDrag(Qt.MoveAction)
    board.setCurrentRow(0)
    board.setDragDropMode(QAbstractItemView.NoDragDrop)
    board.startDrag(Qt.MoveAction)


def test_mouse_drag_enters_custom_drag_with_static_tiles_and_does_not_click(board, monkeypatch):
    starts, clicks = [], []
    monkeypatch.setattr(board, "startDrag", lambda actions: starts.append(actions))
    board.itemClicked.connect(lambda item: clicks.append(item.data(Qt.UserRole)))
    position = board.visualItemRect(board.item(0)).center()
    QTest.mousePress(board.viewport(), Qt.LeftButton, Qt.NoModifier, position)
    for offset in (1, QApplication.startDragDistance() + 3, 60):
        target = position + QPoint(offset, 0)
        move = QMouseEvent(QEvent.MouseMove, QPointF(target), QPointF(target),
                          Qt.NoButton, Qt.LeftButton, Qt.NoModifier)
        QApplication.sendEvent(board.viewport(), move)
    QTest.mouseRelease(board.viewport(), Qt.LeftButton, Qt.NoModifier, position + QPoint(60, 0))
    assert starts == [Qt.MoveAction]
    assert clicks == []
    assert order(board) == ["clip-A", "clip-B", "clip-C", "clip-D"]
    # The next ordinary click must still play the tile once.
    QTest.mouseClick(board.viewport(), Qt.LeftButton, Qt.NoModifier, position)
    assert clicks == ["clip-A"]


def test_mouse_drag_does_not_start_in_filtered_view(board, monkeypatch):
    starts = []
    monkeypatch.setattr(board, "startDrag", lambda actions: starts.append(actions))
    board.setDragDropMode(QAbstractItemView.NoDragDrop)
    position = board.visualItemRect(board.item(0)).center()
    QTest.mousePress(board.viewport(), Qt.LeftButton, Qt.NoModifier, position)
    target = position + QPoint(60, 0)
    move = QMouseEvent(QEvent.MouseMove, QPointF(target), QPointF(target),
                      Qt.NoButton, Qt.LeftButton, Qt.NoModifier)
    QApplication.sendEvent(board.viewport(), move)
    QTest.mouseRelease(board.viewport(), Qt.LeftButton, Qt.NoModifier, target)
    assert starts == []
