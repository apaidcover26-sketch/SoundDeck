"""RVC controls and asynchronous live-voice lifecycle for the desktop window."""

from __future__ import annotations

from pathlib import Path
import threading

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit,
)

from .effects import PRESETS, EffectSettings
from .preset_ui import PresetComboBox
from .rvc_models import RvcSettings, discover_models
from .rvc_service import default_runtime


class RvcUiMixin:
    def _initialize_rvc_ui(self):
        self.live_version = 0
        self.live_cancel = threading.Event()
        self.live_processor = None
        self.live_loading = False
        self.live_error = ""
        self.live_snapshot = None
        self.rvc_runtime_configuring = False
        self._model_indexes = {}
        self._restoring_rvc = False

    def _build_rvc_editor(self, edit):
        first = QHBoxLayout()
        self.rvc_enabled = QCheckBox("片段使用 RVC 模型变声")
        first.addWidget(self.rvc_enabled)
        first.addStretch()
        first.addWidget(self._button("RVC 环境", self._configure_rvc_runtime))
        edit.addLayout(first)
        model_row = QHBoxLayout()
        model_row.addWidget(self._field("声音模型"))
        self.rvc_model = QComboBox()
        self.rvc_model.setMinimumWidth(165)
        self.rvc_model.setToolTip("选择 .pth 模型。模型只在转换时安全载入，列表不会执行模型内容。")
        self.rvc_model.currentIndexChanged.connect(self._rvc_model_changed)
        model_row.addWidget(self.rvc_model, 1)
        model_row.addWidget(self._button("选择模型", self._browse_rvc_model))
        model_row.addWidget(self._button("模型文件夹", self._browse_rvc_directory))
        edit.addLayout(model_row)
        index_row = QHBoxLayout()
        index_row.addWidget(self._field("模型索引"))
        self.rvc_index = QLineEdit()
        self.rvc_index.setPlaceholderText("可选 .index；留空仍可变声")
        index_row.addWidget(self.rvc_index, 1)
        index_row.addWidget(self._button("选择索引", self._browse_rvc_index))
        edit.addLayout(index_row)
        controls = QHBoxLayout()
        controls.addWidget(self._label("RVC 音调 / 半音"))
        self.rvc_pitch = QDoubleSpinBox()
        self.rvc_pitch.setRange(-24, 24)
        self.rvc_pitch.setDecimals(1)
        controls.addWidget(self.rvc_pitch)
        controls.addWidget(self._label("索引混合"))
        self.rvc_index_rate = QDoubleSpinBox()
        self.rvc_index_rate.setRange(0, 1)
        self.rvc_index_rate.setSingleStep(0.1)
        self.rvc_index_rate.setValue(0.5)
        self.rvc_index_rate.setToolTip("索引对声音特征的影响；没有索引时不生效。")
        controls.addWidget(self.rvc_index_rate)
        controls.addWidget(self._label("清辅音保护"))
        self.rvc_protect = QDoubleSpinBox()
        self.rvc_protect.setRange(0, 0.5)
        self.rvc_protect.setSingleStep(0.05)
        self.rvc_protect.setValue(0.33)
        self.rvc_protect.setToolTip("保留清辅音和气音，减轻撕裂；0.5 表示关闭保护。")
        controls.addWidget(self.rvc_protect)
        edit.addLayout(controls)
        controls.addStretch(1)
        note = self._label("RVC 改变声音模型；片段效果还可叠加音调、机器人和回声。试听、导出、播放到语音使用相同结果。", "hint")
        note.setWordWrap(True)
        edit.addWidget(note)
        self._reload_rvc_models()
        try:
            settings = RvcSettings.from_dict(self.library.settings.get("rvc_last", {}))
        except ValueError:
            settings = RvcSettings()
        self._restore_rvc(settings)

    def _build_live_voice(self, routing):
        row = QHBoxLayout()
        row.addWidget(self._field("麦克风变声"))
        self.live_mode = QComboBox()
        for label, value in (("关闭", "off"), ("音效变声", "effects"), ("RVC 模型变声", "rvc"), ("RVC ＋ 音效", "both")):
            self.live_mode.addItem(label, value)
        self.live_mode.currentIndexChanged.connect(self._live_mode_changed)
        row.addWidget(self.live_mode)
        self.live_preset = PresetComboBox()
        self.live_preset.addItems(PRESETS)
        self.live_preset.setToolTip("实时音效独立于片段效果。修改后点击“应用”。")
        row.addWidget(self.live_preset)
        row.addWidget(self._label("音效音调"))
        self.live_pitch = QDoubleSpinBox()
        self.live_pitch.setRange(-24, 24)
        self.live_pitch.setDecimals(1)
        row.addWidget(self.live_pitch)
        self.live_apply = self._button("应用模型 / 音效", self._apply_live_voice, "primary")
        row.addWidget(self.live_apply)
        self.live_status = self._label("实时变声已关闭；开启 RVC 时使用上方当前模型和参数。", "live")
        self.live_status.setWordWrap(True)
        row.addWidget(self.live_status, 1)
        routing.addLayout(row)
        note = self._label("实时处理有延迟：RVC 约 220 毫秒、音效约 240 毫秒，再加推理耗时；切换片段不会改变实时音色。倒放、速度与统一音量仅用于片段。", "hint")
        note.setWordWrap(True)
        routing.addWidget(note)

    def _rvc_settings(self, enabled=None):
        return RvcSettings(
            enabled=self.rvc_enabled.isChecked() if enabled is None else bool(enabled),
            model_path=self.rvc_model.currentData() or "", index_path=self.rvc_index.text().strip(),
            semitones=self.rvc_pitch.value(), index_rate=self.rvc_index_rate.value(),
            protect=self.rvc_protect.value(),
        )

    def _restore_rvc(self, settings):
        self._restoring_rvc = True
        try:
            self.rvc_enabled.setChecked(settings.enabled)
            self._select_rvc_model(settings.model_path)
            self.rvc_index.setText(settings.index_path)
            self.rvc_pitch.setValue(settings.semitones)
            self.rvc_index_rate.setValue(settings.index_rate)
            self.rvc_protect.setValue(settings.protect)
        finally:
            self._restoring_rvc = False

    def _select_rvc_model(self, path):
        selected = self.rvc_model.findData(path)
        if selected < 0 and path:
            self.rvc_model.addItem(Path(path).stem + " · 外部模型", path)
            selected = self.rvc_model.count() - 1
        self.rvc_model.setCurrentIndex(max(0, selected))

    def _reload_rvc_models(self, directory=None):
        default_directory = str(Path(default_runtime()["rvc_root"]).parents[1] / "models" / "rvc" / "assets" / "weights")
        directory = directory or self.library.settings.get("rvc_model_dir", default_directory)
        selected = self.rvc_model.currentData() or ""
        models = discover_models(directory)
        self.rvc_model.blockSignals(True)
        self.rvc_model.clear()
        self.rvc_model.addItem("请选择声音模型", "")
        self._model_indexes = {model.path: model.index_path for model in models}
        for model in models:
            self.rvc_model.addItem(f"{model.name} · {model.size / 1024 ** 2:.0f} MB", model.path)
        self._select_rvc_model(selected)
        self.rvc_model.blockSignals(False)

    def _rvc_model_changed(self, *args):
        if not self._restoring_rvc:
            self.rvc_index.setText(self._model_indexes.get(self.rvc_model.currentData(), ""))

    def _browse_rvc_model(self):
        filename, _ = QFileDialog.getOpenFileName(self, "选择 RVC 声音模型", self.library.settings.get("rvc_model_dir", ""), "RVC 权重 (*.pth *.pt)")
        if filename:
            self._select_rvc_model(str(Path(filename).resolve()))
            self.library.settings["rvc_last"] = self._rvc_settings().to_dict()
            self.library.save()

    def _browse_rvc_directory(self):
        default_directory = str(Path(default_runtime()["rvc_root"]).parents[1] / "models" / "rvc" / "assets" / "weights")
        directory = QFileDialog.getExistingDirectory(self, "选择 RVC 模型文件夹", self.library.settings.get("rvc_model_dir", default_directory))
        if directory:
            self.library.settings["rvc_model_dir"] = directory
            self.library.save()
            self._reload_rvc_models(directory)
            self._status(f"找到 {self.rvc_model.count() - 1} 个 RVC 声音模型。")

    def _browse_rvc_index(self):
        filename, _ = QFileDialog.getOpenFileName(self, "选择 RVC 模型索引", str(Path(self.rvc_model.currentData() or ".").parent), "RVC 索引 (*.index)")
        if filename:
            self.rvc_index.setText(filename)

    def _configure_rvc_runtime(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("RVC 独立推理环境")
        dialog.setMinimumWidth(620)
        form = QFormLayout(dialog)
        fields = {}
        runtime = self.rvc_service.runtime
        for key, label in (("python_executable", "新版 Python"), ("rvc_root", "RVC 代码目录"), ("hubert_dir", "HuBERT 目录"), ("rmvpe_path", "RMVPE 权重")):
            fields[key] = QLineEdit(str(runtime.get(key, "")))
            form.addRow(label, fields[key])
        device = QComboBox()
        for label, value in (("自动 · 优先 NVIDIA GPU", "auto"), ("NVIDIA GPU", "cuda:0"), ("CPU", "cpu")):
            device.addItem(label, value)
        device.setCurrentIndex(max(0, device.findData(runtime.get("device", "auto"))))
        form.addRow("推理设备", device)
        threads = QDoubleSpinBox()
        threads.setDecimals(0)
        threads.setRange(1, 16)
        threads.setValue(runtime.get("threads", 4))
        form.addRow("CPU 线程数", threads)
        note = QLabel("请使用随程序安装的新版环境。声音模型仍从外部模型文件夹读取。首次加载耗时较长；CPU 实时速度取决于电脑性能。")
        note.setWordWrap(True)
        form.addRow(note)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setText("保存")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        form.addRow(buttons)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        if dialog.exec() == QDialog.Accepted:
            values = {key: field.text().strip() for key, field in fields.items()}
            values.update(device=device.currentData(), threads=int(threads.value()))
            preferences = getattr(self, "app_settings", None)
            if preferences is not None:
                values["live_gpu_priority"] = preferences.gpu_priority
            self._cancel_live_voice()
            self.mix_mic.blockSignals(True)
            self.mix_mic.setChecked(False)
            self.mix_mic.blockSignals(False)
            self._stop()
            self.render_cache.clear()
            self.live_error = "环境已修改，请点击应用重新加载。"
            self.live_status.setText(self.live_error)
            self.rvc_runtime_configuring = True
            self.live_apply.setEnabled(False)
            def configured(result, error):
                self.rvc_runtime_configuring = False
                self.live_apply.setEnabled(True)
                if error:
                    self._error(error)
                    return
                self.library.settings["rvc_runtime"] = values
                self.library.save()
                self.render_cache.clear()
                self._status("RVC 环境已保存；实时变声暂停，点击应用后生效。")
            self._run(lambda: self.rvc_service.configure(values), configured)

    def _live_mode_changed(self, *args):
        mode = self.live_mode.currentData()
        if mode == "off":
            self._cancel_live_voice()
            self.live_error = ""
            self.live_status.setText("实时变声已关闭。")
            if self.mix_mic.isChecked():
                try:
                    self._ensure_route(False)
                except Exception as error:
                    self._status(str(error))
        else:
            self._apply_live_voice()

    def _cancel_live_voice(self):
        self.live_version += 1
        self.live_cancel.set()
        self.live_loading = False
        if self.engine:
            self.engine.stop_output()
            self.route = None
            setter = getattr(self.engine, "set_mic_processor", None)
            if setter:
                setter(None)
        previous, self.live_processor = self.live_processor, None
        if previous:
            self._run(previous.close, lambda result, error: None)

    def _apply_live_voice(self):
        if self.rvc_runtime_configuring:
            self._status("正在保存 RVC 环境，请完成后再应用实时变声。")
            return
        mode = self.live_mode.currentData()
        if mode == "off":
            return
        # Stop the old input before replacing its converter: there is never an
        # interval where a failed/loading RVC voice sends unconverted speech.
        self._cancel_live_voice()
        self.mix_mic.blockSignals(True)
        self.mix_mic.setChecked(False)
        self.mix_mic.blockSignals(False)
        self.live_cancel = threading.Event()
        cancel, version = self.live_cancel, self.live_version
        self.live_loading, self.live_error = True, ""
        rvc = self._rvc_settings(enabled=mode in {"rvc", "both"})
        effects = EffectSettings(preset=self.live_preset.currentText(), semitones=self.live_pitch.value())
        self.live_snapshot = (mode, rvc, effects)
        self.live_status.setText("正在加载实时变声……麦克风暂不传送。")
        def prepare():
            processor = self.rvc_service.prepare_live(mode, rvc, effects, cancel=cancel)
            if cancel.is_set():
                processor.close()
                return None
            return processor
        def done(processor, error):
            if version != self.live_version or cancel.is_set():
                if processor:
                    self._run(processor.close, lambda result, error: None)
                return
            self.live_loading = False
            if error or processor is None:
                self.live_error = error or "实时变声加载已取消。"
                self.live_status.setText(f"实时变声未启动，麦克风已静音：{self.live_error}")
                self._status(self.live_status.text())
                return
            try:
                if not self.engine or not hasattr(self.engine, "set_mic_processor"):
                    raise ValueError("实时音频设备未初始化。")
                self.live_processor = processor
                self.engine.set_mic_processor(processor)
                self.mix_mic.blockSignals(True)
                self.mix_mic.setChecked(True)
                self.mix_mic.blockSignals(False)
                self._ensure_route(False)
                info = getattr(processor, "info", {})
                device = info.get("device", "音效")
                self.live_status.setText(f"实时变声准备就绪 · {device} · 等待麦克风声音。")
                self._status("实时变声已开启；修改模型或实时音效后，点击应用。")
            except Exception as failure:
                self._cancel_live_voice()
                self.mix_mic.blockSignals(True)
                self.mix_mic.setChecked(False)
                self.mix_mic.blockSignals(False)
                self.live_error = str(failure)
                self.live_status.setText(f"实时变声未启动，麦克风已静音：{failure}")
        self._run(prepare, done)

    def _check_live_route(self):
        if self.live_mode.currentData() != "off" and self.mix_mic.isChecked() and self.live_processor is None:
            raise ValueError("实时变声正在加载或尚未就绪，麦克风保持静音；请检查状态并点击应用。")

    def _tick_live_voice(self):
        if self.live_mode.currentData() == "off" or self.live_loading or self.live_error:
            return
        if not self.mix_mic.isChecked():
            self.live_status.setText("实时变声已暂停：勾选同时传送真人麦克风可继续。")
            return
        state = getattr(self.engine, "mic_voice_state", "warming")
        dropped = getattr(self.engine, "mic_voice_dropped_chunks", 0)
        texts = {"warming": "正在预缓冲", "active": "实时变声运行中", "overloaded": "推理较慢，已丢弃过时音频", "stopped": "实时变声已停止", "disabled": "实时变声未启动"}
        if state == "error":
            error = getattr(self.engine, "mic_voice_error", "转换失败")
            self.live_status.setText(f"实时变声出错，麦克风已静音：{error}")
        else:
            suffix = f" · 已丢弃 {dropped} 个过时片段" if dropped else ""
            processor = self.live_processor
            seconds = getattr(processor, "stream_seconds", 0.0)
            if state == "active" and getattr(processor, "streaming", False) and seconds > 0:
                hop = getattr(processor, "stream_hop_seconds", 0.16)
                suffix += (" · 静音，未占用显卡" if getattr(processor, "stream_silent", False)
                           else f" · 每 {hop * 1000:.0f} 毫秒语音推理 {seconds * 1000:.0f} 毫秒")
            self.live_status.setText(texts.get(state, state) + suffix)
