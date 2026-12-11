"""Windows global hotkeys routed through Qt's native message dispatcher."""
from __future__ import annotations

import ctypes
import re
import sys
from ctypes import wintypes
from dataclasses import dataclass

from PySide6.QtCore import QAbstractNativeEventFilter, QObject, QTimer, Signal
from PySide6.QtWidgets import QApplication


MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000
DEFAULT_MODIFIERS = MOD_CONTROL | MOD_ALT
_MODIFIER_MASK = MOD_ALT | MOD_CONTROL | MOD_SHIFT | MOD_WIN
_MODIFIER_NAMES = ((MOD_CONTROL, "Ctrl"), (MOD_ALT, "Alt"),
                   (MOD_SHIFT, "Shift"), (MOD_WIN, "Win"))


def parse_shortcut(text: str) -> tuple[int, int]:
    """Parse the portable text produced by QKeySequenceEdit.

    Only one chord is accepted. Restricting editable keys avoids ambiguous
    punctuation, keyboard-layout dependent symbols, and modifier-only keys.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("请选择快捷键")
    if "," in text:
        raise ValueError("快捷键只能使用一组组合键")
    parts = [part.strip() for part in text.split("+")]
    if any(not part for part in parts):
        raise ValueError("快捷键格式不正确")
    aliases = {"ctrl": MOD_CONTROL, "control": MOD_CONTROL,
               "alt": MOD_ALT, "shift": MOD_SHIFT,
               "win": MOD_WIN, "windows": MOD_WIN, "meta": MOD_WIN}
    modifiers = 0
    for part in parts[:-1]:
        flag = aliases.get(part.casefold())
        if flag is None or modifiers & flag:
            raise ValueError("快捷键包含不支持或重复的修饰键")
        modifiers |= flag
    key = parts[-1].upper()
    if re.fullmatch(r"[A-Z0-9]", key):
        virtual_key = ord(key)
    elif re.fullmatch(r"F(?:[1-9]|1[0-2])", key):
        virtual_key = 0x70 + int(key[1:]) - 1
    else:
        raise ValueError("快捷键请使用字母、数字或 F1–F12，不能只选修饰键")
    return modifiers, virtual_key


def format_shortcut(modifiers: int, virtual_key: int) -> str:
    """Return stable, readable text for a supported editable shortcut."""
    if modifiers & ~_MODIFIER_MASK:
        raise ValueError("快捷键包含不支持的修饰键")
    if ord("A") <= virtual_key <= ord("Z") or ord("0") <= virtual_key <= ord("9"):
        key = chr(virtual_key)
    elif 0x70 <= virtual_key <= 0x7B:
        key = f"F{virtual_key - 0x70 + 1}"
    else:
        raise ValueError("快捷键请使用字母、数字或 F1–F12")
    return "+".join([name for flag, name in _MODIFIER_NAMES if modifiers & flag] + [key])


@dataclass(frozen=True)
class _Binding:
    identifier: int
    action: str
    virtual_key: int
    modifiers: int
    hold: bool
    label: str


class _NativeFilter(QAbstractNativeEventFilter):
    def __init__(self, owner):
        super().__init__()
        self.owner = owner

    def nativeEventFilter(self, event_type, message):
        if self.owner._enabled:
            msg = wintypes.MSG.from_address(int(message))
            if msg.message == 0x0312 and int(msg.wParam) in self.owner.registered:
                self.owner._activate(int(msg.wParam))
                return True, 0
        return False, 0


class Hotkeys(QObject):
    activated = Signal(str)
    released = Signal(str)
    _next_identifier = 0x4100

    def __init__(self, parent=None, *, native_api=None):
        super().__init__(parent)
        self.registered: dict[int, str] = {}
        self.errors: list[str] = []
        self._bindings: dict[str, _Binding] = {}
        self._by_identifier: dict[int, _Binding] = {}
        self._active_holds: dict[str, _Binding] = {}
        self._closed = False
        self._enabled = sys.platform == "win32" or native_api is not None
        self._application = QApplication.instance()
        self._release_timer = QTimer(self)
        self._release_timer.setInterval(20)
        self._release_timer.timeout.connect(self._poll_releases)
        self.native_filter = _NativeFilter(self)
        self.api = native_api
        if self._enabled and self.api is None:
            self.api = ctypes.WinDLL("user32", use_last_error=True)
            self.api.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
            self.api.RegisterHotKey.restype = wintypes.BOOL
            self.api.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
            self.api.UnregisterHotKey.restype = wintypes.BOOL
            self.api.GetAsyncKeyState.argtypes = [ctypes.c_int]
            self.api.GetAsyncKeyState.restype = ctypes.c_short
        if self._enabled and self._application is not None:
            self._application.installNativeEventFilter(self.native_filter)

    def bind(self, action: str, virtual_key: int, label: str,
             modifiers: int = DEFAULT_MODIFIERS, hold: bool = False) -> bool:
        """Register or replace an action, retaining its old key on failure.

        The integer-key interface still supports existing callers and native
        dispatch checks; user-editable shortcuts should use parse_shortcut.
        """
        if not self._enabled or self._closed:
            return False
        if not action or not 1 <= virtual_key <= 0xFE or virtual_key in (0x10, 0x11, 0x12, 0x5B, 0x5C):
            raise ValueError("快捷键必须包含一个非修饰按键")
        if modifiers & ~_MODIFIER_MASK:
            raise ValueError("快捷键包含不支持的修饰键")
        previous = self._bindings.get(action)
        self._release(action)
        if previous and (previous.virtual_key, previous.modifiers) == (virtual_key, modifiers):
            binding = _Binding(previous.identifier, action, virtual_key, modifiers, bool(hold), label)
            self._bindings[action] = binding
            self._by_identifier[binding.identifier] = binding
            return True
        if any((binding.virtual_key, binding.modifiers) == (virtual_key, modifiers)
               for name, binding in self._bindings.items() if name != action):
            self.errors.append(f"{label} 已用于其他音效或功能")
            return False
        identifier = Hotkeys._next_identifier
        Hotkeys._next_identifier += 1
        if Hotkeys._next_identifier >= 0xC000:
            Hotkeys._next_identifier = 0x4100
        if not self.api.RegisterHotKey(None, identifier, modifiers | MOD_NOREPEAT, virtual_key):
            self.errors.append(f"{label} 已被其他软件占用")
            return False
        # Register first so a conflict never destroys the working old shortcut.
        self.unbind(action)
        binding = _Binding(identifier, action, virtual_key, modifiers, bool(hold), label)
        self._bindings[action] = binding
        self._by_identifier[identifier] = binding
        self.registered[identifier] = action
        return True

    def unbind(self, action: str) -> bool:
        self._release(action)
        binding = self._bindings.pop(action, None)
        if binding is None:
            return False
        self.registered.pop(binding.identifier, None)
        self._by_identifier.pop(binding.identifier, None)
        if self._enabled:
            self.api.UnregisterHotKey(None, binding.identifier)
        return True

    def _activate(self, identifier: int) -> None:
        binding = self._by_identifier.get(identifier)
        if binding is None or self._closed:
            return
        if binding.hold:
            if binding.action in self._active_holds:
                return
            self._active_holds[binding.action] = binding
            self._release_timer.start()
        self.activated.emit(binding.action)

    def _is_down(self, virtual_key: int) -> bool:
        return bool(self.api.GetAsyncKeyState(virtual_key) & 0x8000)

    def _poll_releases(self) -> None:
        # Only inspect keys of active hold shortcuts. No global hook or log.
        for action, binding in list(self._active_holds.items()):
            try:
                down = self._is_down(binding.virtual_key)
                for flag, key in ((MOD_CONTROL, 0x11), (MOD_ALT, 0x12), (MOD_SHIFT, 0x10)):
                    if binding.modifiers & flag:
                        down = down and self._is_down(key)
                if binding.modifiers & MOD_WIN:
                    down = down and (self._is_down(0x5B) or self._is_down(0x5C))
            except Exception:
                # An unavailable input desktop must never leave a sound held.
                down = False
            if not down:
                self._release(action)

    def _release(self, action: str) -> None:
        if self._active_holds.pop(action, None) is not None:
            if not self._active_holds:
                self._release_timer.stop()
            self.released.emit(action)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for action in list(self._bindings):
            self.unbind(action)
        self._release_timer.stop()
        if self._enabled and self._application is not None:
            self._application.removeNativeEventFilter(self.native_filter)
