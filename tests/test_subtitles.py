import math
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import sounddeck.subtitles as subtitle_module
from sounddeck.subtitles import (
    Subtitle, TranscriptionCancelled, TranscriptionError,
    export_srt, import_srt, select_range, transcribe,
)


class SubtitleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "字幕.srt"

    def test_srt_roundtrip_multiline_and_hour_boundary(self):
        cues = [Subtitle(0.125, 1.987, "你好\n第二行"), Subtitle(3599.9, 3600.2, "Across the hour")]
        export_srt(self.path, cues)
        self.assertEqual(import_srt(self.path), cues)
        self.assertIn("01:00:00,200", self.path.read_text(encoding="utf-8"))

    def test_subtitle_normalizes_traditional_without_changing_timing_or_non_chinese_text(self):
        cue = Subtitle(1.2345, 6.789, "  這是錄製的聲音，音訊 ABC 123。\r\n軟體滑鼠  \n")
        self.assertEqual(cue.text, "这是录制的声音，音讯 ABC 123。\n软体滑鼠")
        self.assertEqual((cue.start, cue.end), (1.2345, 6.789))

    def test_traditional_srt_import_and_export_are_simplified(self):
        self.path.write_text(
            "1\n00:00:01,234 --> 00:00:06,789\n這是錄製的聲音，音訊 ABC 123。\n第二條字幕\n",
            encoding="utf-8",
        )
        cues = import_srt(self.path)
        self.assertEqual(cues[0].text, "这是录制的声音，音讯 ABC 123。\n第二条字幕")
        self.assertEqual((cues[0].start, cues[0].end), (1.234, 6.789))
        # Also canonicalize subtitle-like objects supplied by an older caller.
        export_srt(self.path, [SimpleNamespace(start=1.234, end=6.789, text="繁體字幕 English 123")])
        self.assertEqual(
            self.path.read_text(encoding="utf-8"),
            "1\n00:00:01,234 --> 00:00:06,789\n繁体字幕 English 123\n",
        )

    def test_simplified_converter_is_loaded_once(self):
        from opencc import OpenCC
        subtitle_module._simplified_converter.cache_clear()
        self.addCleanup(subtitle_module._simplified_converter.cache_clear)
        with patch("opencc.OpenCC", wraps=OpenCC) as factory:
            self.assertEqual(Subtitle(0, 1, "錄製").text, "录制")
            self.assertEqual(Subtitle(1, 2, "聲音").text, "声音")
        factory.assert_called_once_with("t2s")

    def test_missing_simplification_dependency_has_friendly_message(self):
        subtitle_module._simplified_converter.cache_clear()
        self.addCleanup(subtitle_module._simplified_converter.cache_clear)
        with patch.dict("sys.modules", {"opencc": None}):
            with self.assertRaisesRegex(TranscriptionError, "简体转换组件"):
                Subtitle(0, 1, "繁體字幕")

    def test_bom_crlf_and_nonconsecutive_cue_indices(self):
        self.path.write_bytes(("\ufeff7\r\n00:00:01,000 --> 00:00:02,500\r\n第一行\r\n第二行\r\n\r\n20\r\n00:00:02,600 --> 00:00:03,000\r\nThird\r\n").encode("utf-8"))
        self.assertEqual(import_srt(self.path), [Subtitle(1, 2.5, "第一行\n第二行"), Subtitle(2.6, 3, "Third")])

    def test_gb18030_and_whitespace_separator(self):
        self.path.write_bytes(("1\n00:00:00,000 --> 00:00:01,000\n中文\n \t\n\n2\n00:00:01.000 --> 00:00:02.000\n末尾\n").encode("gb18030"))
        self.assertEqual([cue.text for cue in import_srt(self.path)], ["中文", "末尾"])

    def test_invalid_timelines_and_blocks(self):
        bad = [
            "1\n00:00:02,000 --> 00:00:01,000\n逆序",
            "1\n00:00:01,000 --> 00:00:01,000\n零时长",
            "1\n00:61:00,000 --> 00:62:00,000\n非法分钟",
            "1\n-00:00:01,000 --> 00:00:02,000\n负时间",
            "1\n00:00:01,000 --> 00:00:02,000",
            "garbage",
            "0\n00:00:01,000 --> 00:00:02,000\n非法编号",
        ]
        for content in bad:
            with self.subTest(content=content):
                self.path.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    import_srt(self.path)

    def test_subtitle_rejects_nonfinite_or_negative_time(self):
        for start, end in [(-1, 1), (0, 0), (2, 1), (math.nan, 1), (0, math.inf)]:
            with self.subTest(start=start, end=end):
                with self.assertRaises(ValueError):
                    Subtitle(start, end, "Hello")

    def test_short_segments_keep_positive_duration_after_rounding(self):
        export_srt(self.path, [Subtitle(59.9996, 59.9997, "短音")])
        cue = import_srt(self.path)[0]
        self.assertEqual(cue.start, 60)
        self.assertGreater(cue.end, cue.start)

    def test_export_rejects_ambiguous_blank_lines_without_overwriting(self):
        self.path.write_text("existing", encoding="utf-8")
        with self.assertRaises(ValueError):
            export_srt(self.path, [Subtitle(0, 1, "Hello\n\nWorld")])
        self.assertEqual(self.path.read_text(encoding="utf-8"), "existing")

    def test_select_range_covers_unsorted_selection_and_gaps(self):
        self.assertEqual(select_range([Subtitle(5, 6, "B"), Subtitle(1, 2, "A")]), (1, 6))
        with self.assertRaises(ValueError):
            select_range([])

    def test_empty_srt(self):
        export_srt(self.path, [])
        self.assertEqual(import_srt(self.path), [])

    def test_transcribe_validation_does_not_load_or_download_a_model(self):
        audio = Path(self.temp.name) / "fake.wav"
        audio.write_bytes(b"")
        with self.assertRaises(ValueError):
            transcribe(audio, model_name="../../unsafe")
        with self.assertRaises(TranscriptionError):
            transcribe(Path(self.temp.name) / "missing.wav")
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(TranscriptionCancelled):
            transcribe(audio, cancel_event=cancel)

    def test_missing_optional_dependency_has_friendly_message(self):
        audio = Path(self.temp.name) / "fake.wav"
        audio.write_bytes(b"")
        with patch.dict("sys.modules", {"faster_whisper": None}):
            with self.assertRaisesRegex(TranscriptionError, "字幕组件"):
                transcribe(audio)

    def test_transcribe_uses_cpu_multilingual_and_releases_segment_generator(self):
        audio = Path(self.temp.name) / "fake.wav"
        audio.write_bytes(b"")
        closed = []

        def segments():
            try:
                yield SimpleNamespace(start=0, end=1, text="  你好  ")
                yield SimpleNamespace(start=1, end=2, text=" ")
                yield SimpleNamespace(start=2, end=4, text="world")
            finally:
                closed.append(True)

        model = Mock()
        model.transcribe.return_value = (segments(), SimpleNamespace(duration=4))
        factory = Mock(return_value=model)
        callback = Mock()
        with patch.dict("sys.modules", {"faster_whisper": SimpleNamespace(WhisperModel=factory)}):
            result = transcribe(audio, cache_dir=Path(self.temp.name) / "models", progress=callback)
        self.assertEqual(result, [Subtitle(0, 1, "你好"), Subtitle(2, 4, "world")])
        factory.assert_called_once_with("base", device="cpu", compute_type="int8", download_root=str(Path(self.temp.name) / "models"))
        model.transcribe.assert_called_once_with(str(audio), language=None, beam_size=3, vad_filter=True)
        self.assertEqual(callback.call_args_list[0].args[0], 0)
        self.assertEqual(callback.call_args_list[-1].args[0], 100)
        self.assertEqual(closed, [True])

    def test_transcribe_normalizes_traditional_recognition(self):
        audio = Path(self.temp.name) / "fake.wav"
        audio.write_bytes(b"")
        model = Mock()
        model.transcribe.return_value = (
            iter([SimpleNamespace(start=0.25, end=3.75, text="  聲音已錄製。Hello 123  ")]),
            SimpleNamespace(duration=4),
        )
        with patch.dict("sys.modules", {"faster_whisper": SimpleNamespace(WhisperModel=Mock(return_value=model))}):
            result = transcribe(audio)
        self.assertEqual(result[0].text, "声音已录制。Hello 123")
        self.assertEqual((result[0].start, result[0].end), (0.25, 3.75))

    def test_transcribe_preserves_simplification_component_error(self):
        audio = Path(self.temp.name) / "fake.wav"
        audio.write_bytes(b"")
        model = Mock()
        model.transcribe.return_value = (
            iter([SimpleNamespace(start=0, end=1, text="繁體")]), SimpleNamespace(duration=1),
        )
        subtitle_module._simplified_converter.cache_clear()
        self.addCleanup(subtitle_module._simplified_converter.cache_clear)
        with patch.dict("sys.modules", {
            "faster_whisper": SimpleNamespace(WhisperModel=Mock(return_value=model)), "opencc": None,
        }):
            with self.assertRaisesRegex(TranscriptionError, "简体转换组件"):
                transcribe(audio)

    def test_cancellation_during_recognition_closes_generator(self):
        audio = Path(self.temp.name) / "fake.wav"
        audio.write_bytes(b"")
        cancel, closed = threading.Event(), []

        def segments():
            try:
                yield SimpleNamespace(start=0, end=1, text="A")
                cancel.set()
                yield SimpleNamespace(start=1, end=2, text="B")
            finally:
                closed.append(True)

        model = Mock()
        model.transcribe.return_value = (segments(), SimpleNamespace(duration=2))
        factory = Mock(return_value=model)
        with patch.dict("sys.modules", {"faster_whisper": SimpleNamespace(WhisperModel=factory)}):
            with self.assertRaises(TranscriptionCancelled):
                transcribe(audio, cancel_event=cancel)
        self.assertEqual(closed, [True])


if __name__ == "__main__":
    unittest.main()
