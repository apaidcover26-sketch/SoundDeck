import ctypes
from ctypes import wintypes

import pytest
from PySide6.QtWidgets import QApplication

from sounddeck.hotkeys import (
    DEFAULT_MODIFIERS, MOD_ALT, MOD_CONTROL, MOD_NOREPEAT, MOD_SHIFT, MOD_WIN,
    Hotkeys, format_shortcut, parse_shortcut,
)


class FakeNativeAPI:
    def __init__(self):
        self.registered = {}
        self.registrations = []
        self.removals = []
        self.unavailable = set()
        self.down = set()
        self.polls = []
        self.raise_on_poll = False

    def RegisterHotKey(self, window, identifier, modifiers, key):
        self.registrations.append((identifier, modifiers, key))
        combination = (modifiers & ~MOD_NOREPEAT, key)
        if combination in self.unavailable or combination in self.registered.values():
            return False
        self.registered[identifier] = combination
        return True

    def UnregisterHotKey(self, window, identifier):
        self.removals.append(identifier)
        return self.registered.pop(identifier, None) is not None

    def GetAsyncKeyState(self, key):
        self.polls.append(key)
        if self.raise_on_poll:
            raise OSError("input desktop unavailable")
        return 0x8000 if key in self.down else 0


@pytest.fixture(scope="module")
def application():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def keys(application):
    native = FakeNativeAPI()
    manager = Hotkeys(native_api=native)
    yield manager, native
    manager.close()


@pytest.mark.parametrize("text, modifiers, key, normalized", [
    ("Ctrl+Alt+A", MOD_CONTROL | MOD_ALT, ord("A"), "Ctrl+Alt+A"),
    ("alt+ctrl+9", MOD_CONTROL | MOD_ALT, ord("9"), "Ctrl+Alt+9"),
    ("Ctrl + Shift + f12", MOD_CONTROL | MOD_SHIFT, 0x7B, "Ctrl+Shift+F12"),
    ("Meta+F1", MOD_WIN, 0x70, "Win+F1"),
    ("Windows+Alt+Z", MOD_WIN | MOD_ALT, ord("Z"), "Alt+Win+Z"),
    ("F8", 0, 0x77, "F8"),
])
def test_parse_and_format_shortcut(text, modifiers, key, normalized):
    assert parse_shortcut(text) == (modifiers, key)
    assert format_shortcut(modifiers, key) == normalized


@pytest.mark.parametrize("text", ["", "Ctrl", "Ctrl+Alt", "Shift+Shift+A",
    "Ctrl+A, Ctrl+B", "Ctrl+F13", "Ctrl++", "Ctrl+Enter", "Ctrl+中", "Ctrl+?",
    "A+Ctrl", "Ctrl+Ctrl+B", "Super+A"])
def test_parser_rejects_unsupported_or_ambiguous_shortcuts(text):
    with pytest.raises(ValueError):
        parse_shortcut(text)


def test_formatter_rejects_unknown_modifier_and_key():
    with pytest.raises(ValueError):
        format_shortcut(MOD_NOREPEAT, ord("A"))
    with pytest.raises(ValueError):
        format_shortcut(MOD_CONTROL, 0x0D)


def test_existing_bind_interface_and_native_dispatch_still_work(keys):
    manager, native = keys
    received = []
    manager.activated.connect(received.append)
    assert manager.bind("test", 0x87, "Ctrl+Alt+F24")
    identifier = next(iter(manager.registered))
    assert native.registered[identifier] == (DEFAULT_MODIFIERS, 0x87)
    assert native.registrations[-1][1] & MOD_NOREPEAT
    message = wintypes.MSG()
    message.message, message.wParam = 0x0312, identifier
    assert manager.native_filter.nativeEventFilter(b"windows_generic_MSG", ctypes.addressof(message)) == (True, 0)
    assert received == ["test"]
    assert not manager._release_timer.isActive()
    assert native.polls == []


def test_unknown_or_stale_native_identifier_does_nothing(keys):
    manager, native = keys
    received = []
    manager.activated.connect(received.append)
    manager.bind("clip:stable-id", ord("A"), "Ctrl+Alt+A")
    identifier = next(iter(manager.registered))
    assert manager.unbind("clip:stable-id")
    manager._activate(identifier)
    manager._activate(-1)
    assert received == []
    assert native.registered == {}


def test_conflicting_rebind_keeps_previous_working_shortcut(keys):
    manager, native = keys
    manager.bind("clip:one", ord("A"), "Ctrl+Alt+A")
    old_identifier = next(iter(manager.registered))
    native.unavailable.add((MOD_SHIFT, ord("B")))
    assert not manager.bind("clip:one", ord("B"), "Shift+B", modifiers=MOD_SHIFT)
    assert manager.registered == {old_identifier: "clip:one"}
    assert native.registered == {old_identifier: (DEFAULT_MODIFIERS, ord("A"))}
    assert "被其他软件占用" in manager.errors[-1]


def test_local_conflict_is_reported_without_losing_either_binding(keys):
    manager, native = keys
    manager.bind("clip:one", ord("A"), "Ctrl+Alt+A")
    manager.bind("clip:two", ord("B"), "Ctrl+Alt+B")
    before = dict(manager.registered)
    calls = len(native.registrations)
    assert not manager.bind("clip:two", ord("A"), "Ctrl+Alt+A")
    assert manager.registered == before
    assert len(native.registrations) == calls
    assert "已用于其他" in manager.errors[-1]


def test_successful_rebind_unregisters_old_and_changes_native_identifier(keys):
    manager, native = keys
    received = []
    manager.activated.connect(received.append)
    manager.bind("clip:one", ord("A"), "Ctrl+Alt+A")
    old_identifier = next(iter(manager.registered))
    assert manager.bind("clip:one", ord("B"), "Ctrl+B", modifiers=MOD_CONTROL)
    new_identifier = next(iter(manager.registered))
    assert new_identifier != old_identifier
    assert old_identifier in native.removals
    manager._activate(old_identifier)
    manager._activate(new_identifier)
    assert received == ["clip:one"]
    assert native.registered == {new_identifier: (MOD_CONTROL, ord("B"))}


@pytest.mark.parametrize("released_key", [ord("A"), 0x11, 0x12])
def test_hold_releases_when_any_chord_key_is_released(keys, released_key):
    manager, native = keys
    activated, released = [], []
    manager.activated.connect(activated.append)
    manager.released.connect(released.append)
    manager.bind("clip:one", ord("A"), "Ctrl+Alt+A", hold=True)
    identifier = next(iter(manager.registered))
    native.down = {ord("A"), 0x11, 0x12}
    manager._activate(identifier)
    manager._activate(identifier)
    assert activated == ["clip:one"]
    assert manager._release_timer.isActive()
    manager._poll_releases()
    assert released == []
    native.down.remove(released_key)
    manager._poll_releases()
    manager._poll_releases()
    assert released == ["clip:one"]
    assert not manager._release_timer.isActive()


def test_win_modifier_accepts_either_windows_key(keys):
    manager, native = keys
    released = []
    manager.released.connect(released.append)
    manager.bind("clip:one", ord("A"), "Win+A", modifiers=MOD_WIN, hold=True)
    manager._activate(next(iter(manager.registered)))
    native.down = {ord("A"), 0x5C}
    manager._poll_releases()
    assert released == []
    native.down = {ord("A"), 0x5B}
    manager._poll_releases()
    assert released == []
    native.down = {ord("A")}
    manager._poll_releases()
    assert released == ["clip:one"]


@pytest.mark.parametrize("operation", ["unbind", "rebind", "same_binding", "failed_rebind", "close"])
def test_binding_changes_or_close_release_active_hold(keys, operation):
    manager, native = keys
    released = []
    manager.released.connect(released.append)
    manager.bind("clip:one", ord("A"), "Ctrl+Alt+A", hold=True)
    manager._activate(next(iter(manager.registered)))
    if operation == "unbind":
        manager.unbind("clip:one")
    elif operation == "rebind":
        manager.bind("clip:one", ord("B"), "Ctrl+Alt+B", hold=True)
    elif operation == "same_binding":
        manager.bind("clip:one", ord("A"), "Ctrl+Alt+A", hold=False)
    elif operation == "failed_rebind":
        native.unavailable.add((DEFAULT_MODIFIERS, ord("B")))
        assert not manager.bind("clip:one", ord("B"), "Ctrl+Alt+B", hold=True)
    else:
        manager.close()
        manager.close()
    assert released == ["clip:one"]
    assert not manager._release_timer.isActive()


def test_release_poll_failure_safely_releases_hold(keys):
    manager, native = keys
    released = []
    manager.released.connect(released.append)
    manager.bind("clip:one", ord("A"), "Ctrl+Alt+A", hold=True)
    manager._activate(next(iter(manager.registered)))
    native.raise_on_poll = True
    manager._poll_releases()
    assert released == ["clip:one"]
    assert not manager._release_timer.isActive()


def test_multiple_holds_only_poll_their_own_keys(keys):
    manager, native = keys
    released = []
    manager.released.connect(released.append)
    manager.bind("clip:one", ord("A"), "Ctrl+A", modifiers=MOD_CONTROL, hold=True)
    manager.bind("clip:two", ord("B"), "Shift+B", modifiers=MOD_SHIFT, hold=True)
    for identifier in manager.registered:
        manager._activate(identifier)
    native.down = {ord("B"), 0x10}
    manager._poll_releases()
    assert released == ["clip:one"]
    assert manager._release_timer.isActive()
    assert set(native.polls) <= {ord("A"), ord("B"), 0x11, 0x10}
    native.down.clear()
    manager._poll_releases()
    assert released == ["clip:one", "clip:two"]
    assert not manager._release_timer.isActive()


def test_close_unregisters_all_keys_and_cannot_register_more(keys):
    manager, native = keys
    manager.bind("one", ord("A"), "Ctrl+Alt+A")
    manager.bind("two", ord("B"), "Ctrl+Alt+B")
    manager.close()
    assert manager.registered == {}
    assert native.registered == {}
    assert len(native.removals) == 2
    assert not manager.bind("three", ord("C"), "Ctrl+Alt+C")


def test_direct_bind_rejects_modifier_only_key(keys):
    manager, native = keys
    with pytest.raises(ValueError):
        manager.bind("one", 0x11, "Ctrl")
    assert native.registrations == []
