"""Searchable preset selection that always commits an existing preset name."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QCompleter
from .preset_catalog import CATALOG, resolve_preset_name


class PresetComboBox(QComboBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._last_valid_index = 0
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.NoInsert)
        self.setMaxVisibleItems(18)
        self.setMinimumWidth(150)
        completer = QCompleter(self.model(), self)
        completer.setFilterMode(Qt.MatchContains)
        completer.setCaseSensitivity(Qt.CaseInsensitive)
        completer.setCompletionMode(QCompleter.PopupCompletion)
        self.setCompleter(completer)
        self.lineEdit().setPlaceholderText("搜索或选择音效")
        self.lineEdit().editingFinished.connect(self._commit)
        self.currentIndexChanged.connect(self._remember)

    def addItems(self, texts):
        super().addItems(texts)
        for index in range(self.count()):
            preset = CATALOG.get(self.itemText(index))
            if preset:
                self.setItemData(index, f"{preset.category} · {preset.description}\n预设音调：{preset.pitch:+g} 半音", Qt.ToolTipRole)

    def _remember(self, index):
        if index >= 0:
            self._last_valid_index = index

    def _commit(self):
        index = self.findText(super().currentText())
        if index >= 0:
            self.setCurrentIndex(index)
        elif self.count():
            self.setCurrentIndex(self._last_valid_index)
            self.setEditText(self.itemText(self._last_valid_index))

    def currentText(self):
        text = super().currentText()
        return text if self.findText(text) >= 0 else self.itemText(self._last_valid_index)

    def setCurrentText(self, text):
        text = resolve_preset_name(text)
        index = self.findText(text)
        if index >= 0:
            self.setCurrentIndex(index)
            self.setEditText(text)
        else:
            super().setCurrentText(text)
