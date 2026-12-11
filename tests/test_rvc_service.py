from threading import Event, Thread

import numpy as np
import pytest

from sounddeck.effects import EffectSettings
from sounddeck.rvc_models import RvcSettings
from sounddeck.rvc_backend import RVCCancelled
from sounddeck.rvc_service import RvcService
from sounddeck.storage import Library


class FakeBackend:
    instances = []

    def __init__(self, config):
        self.config, self.closed, self.calls = config, False, []
        self.info = {"device": "fake", "sample_rate": 48000}
        self.instances.append(self)

    def convert(self, audio, rate, settings, cancel=None):
        assert settings.enabled
        self.calls.append((len(audio), rate))
        return np.asarray(audio, dtype=np.float32).copy() * 0.5, rate

    def load_model(self, settings, cancel=None):
        assert settings.enabled
        self.model = settings
        return self.info

    def close(self):
        self.closed = True


@pytest.fixture
def service():
    FakeBackend.instances = []
    instance = RvcService(backend_factory=FakeBackend)
    yield instance
    instance.close()


def test_disabled_rvc_does_not_start_worker_or_require_models(service):
    data = np.ones((4800, 1), np.float32) * 0.1
    result, rate = service.render(data, 48000, RvcSettings(), EffectSettings())
    assert rate == 48000 and len(result) == len(data)
    assert not FakeBackend.instances
    assert np.all(data == 0.1)


def test_rvc_precedes_effect_gain_and_worker_is_reused(service):
    data = np.ones((4800, 1), np.float32) * 0.1
    params = RvcSettings(enabled=True, model_path="missing.pth")
    effects = EffectSettings(gain_db=6.020599913279624)
    result, _ = service.render(data, 48000, params, effects)
    service.render(data, 48000, params, effects)
    np.testing.assert_allclose(result[1000:2000], data[1000:2000], atol=1e-6)
    assert len(FakeBackend.instances) == 1
    assert len(FakeBackend.instances[0].calls) == 2


def test_live_and_clip_backends_are_independent(service):
    params = RvcSettings(enabled=True, model_path="voice.pth")
    data = np.ones((4800, 1), np.float32) * 0.1
    service.render(data, 48000, params, EffectSettings())
    live = service.prepare_live("rvc", params, EffectSettings())
    assert len(FakeBackend.instances) == 2
    assert live.backend is not FakeBackend.instances[0]
    assert live.info["device"] == "fake"


def test_effect_voice_requires_no_rvc_environment(service):
    effects = EffectSettings(reverse=True, speed=2, normalize=True, preset="机器人")
    live = service.prepare_live("effects", RvcSettings(), effects)
    assert not FakeBackend.instances
    assert not live.effects.reverse and live.effects.speed == 1
    assert not live.effects.normalize
    data = np.ones((30720, 1), np.float32) * 0.1
    result, rate = live.process(data, 48000, Event())
    assert rate == 48000 and len(result) == len(data)
    assert np.isfinite(result).all()
    assert not np.allclose(result[1000:2000], data[1000:2000])


@pytest.mark.parametrize("preset", ["怪兽音", "贝利亚音", "电音"])
def test_phase_sensitive_presets_use_brief_splices_without_changing_rvc_only(preset):
    from sounddeck.rvc_service import LiveProcessor
    effect = LiveProcessor("effects", RvcSettings(), EffectSettings(preset=preset))
    combined = LiveProcessor("both", RvcSettings(), EffectSettings(preset=preset))
    plain_rvc = LiveProcessor("rvc", RvcSettings(), EffectSettings(preset=preset))
    assert effect.overlap_seconds == combined.overlap_seconds == 0.008
    assert plain_rvc.overlap_seconds == 0.04
    assert effect.history_seconds >= 0.4


@pytest.mark.parametrize("preset", ["回声", "佛祖回声"])
def test_live_echo_has_history_and_keeps_capture_duration(service, preset):
    live = service.prepare_live("effects", RvcSettings(), EffectSettings(preset=preset))
    assert live.history_seconds == 1.2
    data = np.zeros((69120, 1), np.float32)
    data[100] = 0.1
    result, rate = live.process(data, 48000, Event())
    assert len(result) == len(data) and rate == 48000


def test_pre_cancelled_load_releases_worker(service):
    cancel = Event()
    cancel.set()
    with pytest.raises(RVCCancelled):
        service.prepare_live("rvc", RvcSettings(model_path="voice.pth"), EffectSettings(), cancel)
    assert FakeBackend.instances[0].closed


def test_live_close_and_cancel_cannot_return_audio(service):
    live = service.prepare_live("rvc", RvcSettings(model_path="voice.pth"), EffectSettings())
    live.close()
    with pytest.raises(RVCCancelled):
        live.process(np.zeros((4800, 1), np.float32), 48000, Event())
    assert live.backend.closed


def test_runtime_change_discards_old_clip_worker_and_changes_key(service):
    data = np.zeros((4800, 1), np.float32)
    service.render(data, 48000, RvcSettings(enabled=True), EffectSettings())
    old = service.runtime_fingerprint()
    service.configure({"device": "cpu"})
    assert FakeBackend.instances[0].closed
    assert service.runtime_fingerprint() != old
    service.render(data, 48000, RvcSettings(enabled=True), EffectSettings())
    assert len(FakeBackend.instances) == 2


def test_close_releases_every_worker_and_prevents_new_jobs(service):
    data = np.zeros((4800, 1), np.float32)
    service.render(data, 48000, RvcSettings(enabled=True), EffectSettings())
    service.prepare_live("both", RvcSettings(), EffectSettings())
    service.close()
    assert all(item.closed for item in FakeBackend.instances)
    with pytest.raises(RVCCancelled):
        service.render(data, 48000, RvcSettings(), EffectSettings())


def test_queued_render_cannot_write_new_runtime_result_to_old_cache_key(service):
    captured = service.runtime_fingerprint()
    service.configure({"device": "cpu"})
    with pytest.raises(RVCCancelled, match="已改变"):
        service.render(np.zeros((4800, 1), np.float32), 48000, RvcSettings(enabled=True),
                       EffectSettings(), runtime_fingerprint=captured)
    assert not FakeBackend.instances


def test_stop_cancels_active_job_without_unloading_idle_model(service):
    entered = Event()
    errors = []
    def slow_convert(audio, rate, settings, cancel):
        entered.set()
        assert cancel.wait(2)
        raise RVCCancelled("cancelled")
    backend = FakeBackend(None)
    backend.convert = slow_convert
    service._clip_backend = backend
    def run():
        try:
            service.render(np.zeros((4800, 1), np.float32), 48000,
                           RvcSettings(enabled=True), EffectSettings())
        except RVCCancelled as error:
            errors.append(error)
    thread = Thread(target=run)
    thread.start()
    assert entered.wait(2)
    service.cancel_render()
    thread.join(2)
    assert not thread.is_alive() and errors
    assert not backend.closed
    service.cancel_render()
    assert not backend.closed


def test_external_model_metadata_survives_library_restart_and_old_format(tmp_path):
    library = Library(tmp_path)
    path = library.new_path()
    path.write_bytes(b"test data")
    params = RvcSettings(enabled=True, model_path="D:/moved/model.pth", semitones=3)
    clip = library.add(path, "选段", 4800, 48000, rvc=params.to_dict())
    loaded = Library(tmp_path)
    assert not loaded.warning
    assert loaded.clips[0].rvc == params.to_dict()
    assert loaded.clips[0].id == clip.id


@pytest.mark.parametrize("metadata", [{"enabled": "yes"}, [], None, False])
def test_bad_rvc_metadata_does_not_enter_library(tmp_path, metadata):
    library = Library(tmp_path)
    path = library.new_path()
    path.write_bytes(b"test data")
    with pytest.raises(ValueError):
        library.add(path, "选段", 4800, 48000, rvc=metadata)
    assert not library.clips
