"""Artifact startup check using synthetic audio; never starts capture or playback."""
from __future__ import annotations

import importlib.metadata
import json
import os
import time
import sys
import threading
import traceback
from dataclasses import asdict
from pathlib import Path


def run(report_filename, asr_sample=None):
    report_path = Path(report_filename).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    report = {"ok": False}
    window = None
    try:
        import numpy as np
        import faster_whisper
        import ctranslate2
        import av
        import onnxruntime
        from PySide6.QtWidgets import QApplication, QPushButton, QInputDialog
        from PySide6.QtGui import QFontDatabase, QFont
        from .app import MainWindow, STYLE
        from .effects import EffectSettings, process_audio, save_audio
        from .preset_catalog import CATALOG
        from .subtitles import Subtitle, import_srt, export_srt
        from . import __version__
        app = QApplication([])
        app.setApplicationName("SoundDeck")
        app.setStyleSheet(STYLE)
        font_root = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        for name in ("msyh.ttc", "segoeui.ttf", "seguisym.ttf"):
            if (font_root / name).exists():
                QFontDatabase.addApplicationFont(str(font_root / name))
        app.setFont(QFont("Microsoft YaHei", 10))
        window = MainWindow(report_path.parent / "smoke-data", enable_capture=False)
        window.resize(1190, 940)
        if __version__ not in window.windowTitle() or window.save_sound_button.text() != "收藏选段":
            raise RuntimeError("Selection controls or visible version label are missing")
        if any(button.text() == "连接语音软件" for button in window.findChildren(QPushButton)):
            raise RuntimeError("Removed header button is still present")
        if window.system_relay_toggle.isChecked() or not window.separation_button:
            raise RuntimeError("Relay must default off and separation controls must be present")
        for name in ("start_system_relay", "stop_system_relay", "set_system_relay_gain"):
            if not callable(getattr(window.engine, name, None)):
                raise RuntimeError("Bundled audio engine does not support system relay")
        # A gated background task verifies both indeterminate and known progress
        # without recording, playing, or transmitting any device audio.
        gate = threading.Event()
        completion = []
        job = window._run(lambda: gate.wait(10), lambda result, error: completion.append(error))
        try:
            if window.loading_progress.isHidden() or window.loading_progress.maximum() != 0:
                raise RuntimeError("Unknown work did not display the bottom loading bar")
            job.signals.progress.emit(0.5, "进度条验证")
            app.processEvents()
            if window.loading_progress.value() != 50 or window.loading_progress.maximum() != 100:
                raise RuntimeError("Known progress did not update the bottom loading bar")
        finally:
            gate.set()
        deadline = time.monotonic() + 12
        while window.jobs and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        if window.jobs or completion != [""] or not window.loading_progress.isHidden():
            raise RuntimeError("Loading progress did not clear when its task finished")
        report["bottom_progress"] = {"unknown": "indeterminate", "known": 50, "cleared": True}
        simplified = Subtitle(0, 1, "這是繁體字幕，點擊播放對應音頻。")
        if simplified.text != "这是繁体字幕，点击播放对应音频。":
            raise RuntimeError("Bundled Simplified Chinese conversion failed")
        rate = 48000
        source = (0.2 * np.sin(2 * np.pi * 440 * np.arange(rate * 3) / rate)).astype(np.float32)[:, None]
        expected_presets = os.environ.get("SOUNDDECK_SMOKE_PRESET_COUNT")
        if expected_presets:
            if len(CATALOG) != int(expected_presets) or window.preset.count() != len(CATALOG) + 8 or window.live_preset.count() != len(CATALOG) + 8:
                raise RuntimeError("The installed Pedalboard catalog or selection controls are incomplete")
            started = time.monotonic()
            for name in CATALOG:
                rendered = process_audio(source[:rate // 2], rate, EffectSettings(preset=name))
                if not np.isfinite(rendered).all() or not np.any(np.abs(rendered) > 1e-6):
                    raise RuntimeError("The installed preset did not produce valid audio: " + name)
                live = process_audio(source[:rate // 2], rate, EffectSettings(preset=name),
                                     include_tail=False, realtime=True)
                if live.shape != source[:rate // 2].shape or not np.isfinite(live).all() or not np.any(np.abs(live) > 1e-6):
                    raise RuntimeError("The installed live preset did not preserve valid audio: " + name)
            off_key = (0.2 * np.sin(2 * np.pi * 450 * np.arange(rate * 2) / rate)).astype(np.float32)[:, None]
            tuned = process_audio(off_key, rate, EffectSettings(preset="电音"), include_tail=False, realtime=True)
            middle = tuned[rate // 2:rate * 3 // 2, 0]
            spectrum = np.abs(np.fft.rfft(middle * np.hanning(len(middle))))
            tuned_hz = float(np.fft.rfftfreq(len(middle), 1 / rate)[np.argmax(spectrum)])
            if abs(tuned_hz - 440) > 3:
                raise RuntimeError("The installed electronic voice did not snap to a musical note")
            window.preset.setCurrentText("贝利亚音")
            window.live_preset.setCurrentText("小黄鸭")
            if window._effect_settings().preset != "贝利亚音" or window.live_preset.currentText() != "小黄鸭":
                raise RuntimeError("Preset selection did not commit the chosen name")
            window.preset.setCurrentText("原声")
            report.update(pedalboard_added_presets=len(CATALOG), total_effect_presets=window.preset.count(),
                          preset_render_seconds=round(time.monotonic() - started, 3),
                          autotune_input_hz=450, autotune_output_hz=tuned_hz)
        path = window.library.new_path()
        save_audio(path, source, rate)
        clip = window.library.add(path, "示例音频 · 字幕选段", len(source), rate)
        clip.subtitles = [asdict(Subtitle(0.2, 1.1, "点击字幕，选择对应音频。")), asdict(Subtitle(1.4, 2.6, "选好片段后可倒放或变音。"))]
        clip.markers = [0.5, 1.8]
        window.library.save()
        window._populate_library(selected=clip.id)
        deadline = time.monotonic() + 15
        while window.jobs and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        if window.jobs or window.audio is None:
            raise RuntimeError("Asynchronous audio loading did not finish")
        window.subtitles.selectRow(0)
        app.processEvents()
        if not (abs(window.start_spin.value() - 0.2) < 0.001 and abs(window.end_spin.value() - 1.1) < 0.001):
            raise RuntimeError("Subtitle selection did not map to the audio range")
        if not window._set_selection_end(1.1) or window.end_shortcut.key().toString() != "Alt+]":
            raise RuntimeError("Selection end shortcut is unavailable")
        render = window._render_function()
        first, _ = render()
        repeated, _ = render()
        if first is not repeated or window.render_cache.hits != 1:
            raise RuntimeError("Repeated clip processing did not reuse the cache")
        window.pitch.setValue(2)
        window.reverse.setChecked(True)
        window.normalize.setChecked(True)
        if window.preset.findText("佛祖回声") < 0:
            raise RuntimeError("Temple echo preset is missing from the UI")
        window.preset.setCurrentText("佛祖回声")
        original_name_prompt = QInputDialog.getText
        QInputDialog.getText = lambda *args, **kwargs: (kwargs["text"], True)
        try:
            window._save_sound_effect()
        finally:
            QInputDialog.getText = original_name_prompt
        deadline = time.monotonic() + 15
        while window.jobs and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        if window.jobs or len(window.library.clips) != 2:
            raise RuntimeError("Saving a selected subtitle as a sound effect failed")
        saved = window.clip
        if not saved.favorite or not saved.effects.get("normalize") or saved.effects.get("semitones") != 2 or saved.effects.get("preset") != "佛祖回声":
            raise RuntimeError("Saved effect settings were not restored")
        if abs(saved.duration - 0.9) > 0.001 or len(saved.markers) != 1 or abs(saved.markers[0] - 0.3) > 0.001:
            raise RuntimeError("Saved selection timestamps or replay markers were not rebased")
        if window.board.count() != 1 or not saved.shortcut:
            raise RuntimeError("Favorite soundboard or stable shortcut assignment failed")
        window.global_search.setText("点击字幕")
        window._search_all_subtitles()
        deadline = time.monotonic() + 15
        while window.jobs and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        if window.jobs or window.global_results.rowCount() != 2:
            raise RuntimeError("Global subtitle search did not find both source and saved effect")
        from .storage import Library
        restored = Library(window.library.root)
        restored_saved = next(entry for entry in restored.clips if entry.id == saved.id)
        if restored_saved.effects != saved.effects or restored_saved.markers != saved.markers:
            raise RuntimeError("New clip metadata did not survive library reload")
        processed = process_audio(source[:rate], rate, EffectSettings(reverse=True, semitones=5, speed=1.3, preset="机器人"))
        if not len(processed) or not np.isfinite(processed).all():
            raise RuntimeError("DSP result invalid")
        temple_echo = process_audio(source[:rate], rate, EffectSettings(preset="佛祖回声"))
        if len(temple_echo) < rate * 3 or not np.isfinite(temple_echo).all() or not np.any(temple_echo[rate:]):
            raise RuntimeError("Temple echo did not preserve a finite audible tail")
        export_srt(report_path.parent / "smoke.srt", [Subtitle(**entry) for entry in clip.subtitles])
        if len(import_srt(report_path.parent / "smoke.srt")) != 2:
            raise RuntimeError("Subtitle round-trip failed")
        # A recording library containing an installed virtual output can enumerate it.
        outputs = window.engine.outputs() if window.engine else []
        report.update(ok=True, version=__version__, simplified_chinese=simplified.text, render_cache_hits=window.render_cache.hits, favorite_sound=saved.name, saved_effects=saved.effects, saved_markers=saved.markers, stable_shortcut=saved.shortcut, global_subtitle_matches=window.global_results.rowCount(), outputs=[d.name for d in outputs], audio_frames=len(window.audio), selected_range=[window.start_spin.value(), window.end_spin.value()], av=av.__version__, faster_whisper=faster_whisper.__version__, ctranslate2=ctranslate2.__version__, onnxruntime=onnxruntime.__version__)
        report["temple_echo_frames"] = len(temple_echo)
        if asr_sample:
            from .subtitles import transcribe
            bundle = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1] / "portable" / "SoundDeck"
            model_path = bundle / "models" / "base"
            started = time.monotonic()
            subtitles = transcribe(Path(asr_sample), model_path=model_path)
            if not subtitles:
                raise RuntimeError("Packaged ASR did not recognize the synthetic voice sample")
            report.update(asr_seconds=round(time.monotonic() - started, 3), asr_subtitles=[asdict(cue) for cue in subtitles])
        voice_model = os.environ.get("SOUNDDECK_SMOKE_RVC_MODEL", "")
        if voice_model:
            if not asr_sample:
                raise RuntimeError("RVC smoke check requires the synthetic voice sample")
            from .effects import load_audio
            from .rvc_models import RvcSettings
            sample, sample_rate = load_audio(Path(asr_sample))
            settings = RvcSettings(enabled=True, model_path=voice_model,
                                   index_path=os.environ.get("SOUNDDECK_SMOKE_RVC_INDEX", ""))
            started = time.monotonic()
            converted, converted_rate = window.rvc_service.render(sample, sample_rate, settings, EffectSettings())
            seconds = time.monotonic() - started
            if (not np.isfinite(converted).all() or not np.any(np.abs(converted) > 1e-5)
                    or abs(len(converted) / converted_rate - len(sample) / sample_rate) > 1 / converted_rate):
                raise RuntimeError("Packaged RVC result has invalid duration or samples")
            destination = report_path.parent / "rvc-synthetic.wav"
            save_audio(destination, converted, converted_rate)
            report["rvc"] = {"seconds_including_load": round(seconds, 3), "rate": converted_rate,
                             "frames": len(converted), "peak": float(np.max(np.abs(converted))),
                             "sample": str(destination), "runtime": window.rvc_service.runtime}
        if os.environ.get("SOUNDDECK_SMOKE_SEPARATION") == "1":
            from .separation import SeparationService
            from .effects import load_audio
            if not asr_sample:
                raise RuntimeError("Vocal separation validation requires synthetic speech")
            sample, sample_rate = load_audio(Path(asr_sample))
            sample = np.repeat(sample[:, :1], 2, axis=1)
            original = sample.copy()
            # Both speech and music occupy the same channels. Channel subtraction
            # cannot pass this check: it would remove both sources.
            t = np.arange(len(sample)) / sample_rate
            music = (0.06 * np.sin(2 * np.pi * 330 * t) + 0.04 * np.sin(2 * np.pi * 660 * t))[:, None]
            mixed = np.asarray(sample * 0.7 + music, dtype=np.float32)
            progress = []
            started = time.monotonic()
            service = SeparationService(window.rvc_service.runtime)
            try:
                vocals, background, returned_rate = service.separate(
                    mixed, sample_rate, progress=lambda fraction, message: progress.append(fraction))
                info = dict(service.info)
            finally:
                service.close()
            if (returned_rate != sample_rate or vocals.shape != mixed.shape or background.shape != mixed.shape
                    or not np.isfinite(vocals).all() or not np.isfinite(background).all()
                    or not np.array_equal(sample, original) or not progress or progress[-1] != 1.0
                    or float(np.max(np.abs(vocals + background - mixed))) > 1e-5):
                raise RuntimeError("Packaged separation changed the duration or returned invalid stems")
            for name, audio in (("separated-vocals.wav", vocals), ("separated-background.wav", background)):
                save_audio(report_path.parent / name, audio, returned_rate)
            report["vocal_separation"] = dict(info, total_seconds=round(time.monotonic() - started, 3),
                                             rate=returned_rate, frames=len(vocals), channels=vocals.shape[1],
                                             reconstruction_error=float(np.max(np.abs(vocals + background - mixed))))
        window.show()
        app.processEvents()
        from PySide6.QtCore import QPoint
        # Subtitles and the RVC editor are tabs since 0.5.1; subtitles come first.
        tabs = window.edit_tabs
        subtitle_tab = next(i for i in range(tabs.count()) if tabs.widget(i).isAncestorOf(window.subtitles))
        rvc_tab = next(i for i in range(tabs.count()) if tabs.widget(i).isAncestorOf(window.rvc_enabled))
        if subtitle_tab >= rvc_tab:
            raise RuntimeError("Subtitles are not ahead of the RVC editor")
        layout = window.centralWidget().layout()
        if layout.itemAt(layout.count() - 1).widget() is not window.loading_progress:
            raise RuntimeError("The progress bar is not at the bottom of the program")
        report["new_controls"] = {"system_relay_default_off": True, "vocal_separation": True,
                                  "subtitles_above_rvc": True, "bottom_progress": True}
        window.grab().save(str(report_path.with_suffix(".png")))
        window.close()
    except Exception:
        report["ok"] = False
        report["error"] = traceback.format_exc()
        if window and window.engine:
            window.engine.close()
        if window and getattr(window, "rvc_service", None):
            window.rvc_service.close()
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if report["ok"] else 1
