import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from sounddeck.rvc_backend import RVCBackend, RVCConfig, RVCError, RVCCancelled, _read_frame, _write_frame
from sounddeck.rvc_models import RvcSettings
from sounddeck.rvc_worker import validate_config, verify_vendor


FAKE_WORKER = '''
import json, os, struct, sys, time
MODE = "MODE_VALUE"
def exact(n):
    data = b""
    while len(data) < n:
        item = sys.stdin.buffer.read(n - len(data))
        if not item: raise EOFError()
        data += item
    return data
def respond(header, payload=b""):
    header["pcm_bytes"] = len(payload)
    data = json.dumps(header).encode()
    sys.stdout.buffer.write(struct.pack("<I",len(data)) + data + payload)
    sys.stdout.buffer.flush()
respond({"id":0,"ok":True,"info":{"pid":os.getpid()}})
if MODE == "blocked": time.sleep(30)
while True:
    try:
        header = json.loads(exact(struct.unpack("<I", exact(4))[0]))
        pcm = exact(header["pcm_bytes"]) if header["pcm_bytes"] else b""
    except EOFError: break
    ident = header["id"]
    if MODE == "hang": time.sleep(30)
    if MODE == "slow": time.sleep(.5)
    if MODE == "crash": raise SystemExit(3)
    if MODE == "error":
        respond({"id":ident,"ok":False,"error":"bad model"})
        continue
    if header["op"] == "load":
        respond({"id":ident,"ok":True,"info":{"sample_rate":32000}})
        continue
    frames = header["frames"]
    if MODE == "nan": pcm = struct.pack("<f", float("nan")) * frames
    if MODE == "short": pcm = pcm[:-4]; frames -= 1
    if MODE == "wrongid": ident += 1
    rate = 12345 if MODE == "badrate" else 32000
    respond({"id":ident,"ok":True,"rate":rate,"frames":frames,"info":{}},pcm)
'''


def backend(tmp_path, mode="normal", **options):
    assets = tmp_path / "hubert"
    assets.mkdir()
    for name in ("config.json", "pytorch_model.bin", "preprocessor_config.json"):
        (assets / name).write_bytes(b"x")
    (tmp_path / "rmvpe.pt").write_bytes(b"x")
    (tmp_path / "SOURCE.json").write_text("{}")
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE_WORKER.replace("MODE_VALUE", mode))
    model = tmp_path / "voice.pth"
    model.write_bytes(b"x")
    config = RVCConfig(sys.executable, tmp_path, assets, tmp_path / "rmvpe.pt", worker_script=script, **options)
    return RVCBackend(config), RvcSettings(True, str(model))


def test_persistent_worker_and_stereo_conversion(tmp_path):
    client, settings = backend(tmp_path)
    try:
        info = client.load_model(settings)
        pid = info["pid"]
        source = np.array([[.4, .2], [.2, -.2], [2, 2]], dtype=np.float32)
        for _ in range(3):
            audio, rate = client.convert(source, 32000, settings)
            np.testing.assert_allclose(audio[:, 0], [.3, 0, 1], atol=1e-7)
            assert rate == 32000 and audio.dtype == np.float32
            assert client.info["pid"] == pid
    finally:
        client.close()


def test_disabled_conversion_needs_no_runtime():
    client = RVCBackend(RVCConfig("missing", "missing", "missing", "missing"))
    source = np.ones((400, 2), dtype=np.float32)
    result, rate = client.convert(source, 44100)
    assert rate == 44100 and result.shape == source.shape
    assert not np.shares_memory(source, result) and client._process is None


def test_long_conversion_chunks_have_exact_duration_and_no_lost_samples(tmp_path, monkeypatch):
    import sounddeck.rvc_backend as module
    monkeypatch.setattr(module, "MAX_PCM_BYTES", 1024 * 1024)
    client, settings = backend(tmp_path)
    source = np.sin(np.arange(300_000, dtype=np.float32) * .001) * .5
    try:
        result, rate = client.convert(source, 32000, settings)
        assert rate == 32000 and len(result) == len(source)
        np.testing.assert_array_equal(result[:, 0], source)
        assert client._request_id == 2
    finally:
        client.close()


@pytest.mark.parametrize("source,rate", [(np.zeros((3, 3)), 32000), (np.array([np.nan]), 32000), (np.array([1j]), 32000), ([], 32000), ([1], True), ([1], 7999), ([1], 192001)])
def test_invalid_audio(source, rate):
    with pytest.raises(ValueError):
        RVCBackend(RVCConfig("", "", "", "")).convert(source, rate)


@pytest.mark.parametrize("options", [{"threads":True}, {"threads":2.5}, {"threads":17}, {"request_timeout":float("nan")}, {"request_timeout":True}, {"device":"dml"}])
def test_invalid_runtime_options(options):
    with pytest.raises(ValueError):
        RVCConfig("", "", "", "", **options)


@pytest.mark.parametrize("mode", ["nan", "short", "badrate", "wrongid", "error", "crash"])
def test_invalid_worker_responses(tmp_path, mode):
    client, settings = backend(tmp_path, mode)
    try:
        with pytest.raises(RVCError):
            client.convert(np.zeros(100, dtype=np.float32), 32000, settings)
    finally:
        client.close()


@pytest.mark.parametrize("mode,frames", [("hang", 100), ("blocked", 2_000_000)])
def test_cancellation_unblocks_request_and_pipe_write(tmp_path, mode, frames):
    client, settings = backend(tmp_path, mode)
    client.start()
    cancel = threading.Event()
    errors = []
    def run():
        try:
            client.convert(np.zeros(frames, dtype=np.float32), 32000, settings, cancel)
        except Exception as error:
            errors.append(error)
    job = threading.Thread(target=run)
    job.start()
    time.sleep(.15)
    started = time.monotonic()
    cancel.set()
    job.join(2.5)
    client.close()
    assert not job.is_alive() and time.monotonic() - started < 2.5
    assert len(errors) == 1 and isinstance(errors[0], RVCCancelled)


def test_timeout_terminates_worker(tmp_path):
    client, settings = backend(tmp_path, "hang", request_timeout=1)
    try:
        started = time.monotonic()
        with pytest.raises(RVCError, match="超时"):
            client.convert(np.zeros(100, dtype=np.float32), 32000, settings)
        assert time.monotonic() - started < 3
        assert client._process is None
    finally:
        client.close()


def test_closed_backend_cannot_restart(tmp_path):
    client, settings = backend(tmp_path)
    client.start()
    client.close()
    with pytest.raises(RVCCancelled):
        client.load_model(settings)


def test_cancelled_queued_request_cannot_kill_active_request(tmp_path):
    client, settings = backend(tmp_path, "slow")
    client.start()
    results, errors = [], []
    cancel = threading.Event()
    def active():
        try:
            results.append(client.convert(np.ones(100, dtype=np.float32) * .25, 32000, settings))
        except Exception as error:
            errors.append(error)
    def queued():
        try:
            client.convert(np.ones(100, dtype=np.float32), 32000, settings, cancel)
        except Exception as error:
            errors.append(error)
    first = threading.Thread(target=active)
    second = threading.Thread(target=queued)
    try:
        first.start()
        deadline = time.monotonic() + 1
        while client._request_id < 1 and time.monotonic() < deadline:
            time.sleep(.002)
        assert client._request_id == 1
        second.start()
        time.sleep(.05)
        cancel.set()
        second.join(1)
        assert not second.is_alive() and client._process.poll() is None
        first.join(1.5)
        assert not first.is_alive() and len(results) == 1
        assert len(errors) == 1 and isinstance(errors[0], RVCCancelled)
        np.testing.assert_array_equal(results[0][0][:, 0], .25)
        already_cancelled = threading.Event()
        already_cancelled.set()
        with pytest.raises(RVCCancelled):
            client.convert(np.zeros(100, dtype=np.float32), 32000, settings, already_cancelled)
        assert client._process.poll() is None
    finally:
        client.close()


def test_fragmented_writer_and_protocol():
    class Partial(io.BytesIO):
        def write(self, value):
            return super().write(value[:3])
    stream = Partial()
    _write_frame(stream, {"id": 4}, b"abcdef")
    stream.seek(0)
    header, pcm = _read_frame(stream)
    assert header["id"] == 4 and pcm == b"abcdef"
    with pytest.raises(RVCError):
        _read_frame(io.BytesIO(struct.pack("<I", 2 ** 31)))


VALID_CONFIG = [1025, 32, 192, 192, 768, 2, 6, 3, 0., "1", [3, 7, 11], [[1, 3, 5]] * 3, [10, 10, 2, 2], 512, [16, 16, 4, 4], 1, 256, 40000]


def test_network_config_accepts_official_shape():
    assert validate_config(VALID_CONFIG) == VALID_CONFIG
    values = list(VALID_CONFIG)
    values[-1] = "40k"
    assert validate_config(values)[-1] == 40000


@pytest.mark.parametrize("position,value", [(2, 1024), (4, 999999), (6, 100), (8, float("nan")), (9, "3"), (10, [999]), (11, [[1]]), (12, None), (14, [1, 1, 1, 1]), (16, 999), (17, 44100), (17, {})])
def test_unsafe_or_incompatible_network_config(position, value):
    values = list(VALID_CONFIG)
    values[position] = value
    with pytest.raises(ValueError):
        validate_config(values)


def test_vendored_code_checksum():
    root = Path(__file__).resolve().parents[1] / "vendor/rvc"
    assert verify_vendor(root) == root.resolve()


def test_modern_torch_rejects_executable_pickle_and_invalid_tensors(tmp_path):
    project = Path(__file__).resolve().parents[1]
    executable = Path(os.environ.get("SOUNDDECK_RVC_TEST_PYTHON", str(project.parents[1] / "work/rvc-venv/Scripts/python.exe")))
    if not executable.is_file():
        pytest.skip("独立 RVC 测试运行时未安装")
    script = '''
import pathlib, pickle, sys
sys.path.insert(0, sys.argv[1])
import torch
from sounddeck.rvc_worker import safe_load, validate_state, validate_checkpoint
directory = pathlib.Path(sys.argv[2])
sentinel = directory / "executed.txt"
class Executable:
    def __reduce__(self):
        return (eval, ("__import__('pathlib').Path(" + repr(str(sentinel)) + ").write_text('bad')",))
malicious = directory / "malicious.pth"
torch.save(Executable(), malicious)
try:
    safe_load(malicious, torch)
except ValueError as error:
    assert "纯权重" in str(error)
    pass
else:
    raise AssertionError("executable pickle was accepted")
assert not sentinel.exists()
for state in ({"bad":torch.tensor([float('nan')])}, {"bad":"not a tensor"}, {}):
    try:
        validate_state(state, torch)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid state was accepted")
good = directory / "safe.pth"
torch.save({"weight":{"test":torch.ones(2)}, "config":[1,2,3]}, good)
assert safe_load(good, torch)["weight"]["test"].shape == (2,)
count = validate_state({"bn.num_batches_tracked":torch.tensor(float('inf'), dtype=torch.float16)}, torch, inference_batch_counters=True)
assert count["bn.num_batches_tracked"].dtype == torch.int64 and count["bn.num_batches_tracked"].item() == 0
try:
    validate_state({"bn.running_mean":torch.tensor(float('inf'))}, torch, inference_batch_counters=True)
except ValueError:
    pass
else:
    raise AssertionError("invalid running statistics were accepted")
config = [1025,32,192,192,768,2,6,3,0.,"1",[3,7,11],[[1,3,5]]*3,[10,10,2,2],512,[16,16,4,4],308,256,40000]
speaker = torch.arange(308*256, dtype=torch.float32).reshape(308,256) / 100000
state = {"emb_g.weight":speaker, "enc_p.emb_phone.weight":torch.zeros(192,768)}
checkpoint = {"config":config,"weight":state,"version":"v2","f0":1}
prepared, clean, version, f0 = validate_checkpoint(checkpoint, torch)
assert prepared[-3] == 1 and clean["emb_g.weight"].shape == (1,256)
assert torch.equal(clean["emb_g.weight"][0], speaker[0])
assert config[-3] == 308 and state["emb_g.weight"].shape == (308,256)
state["emb_g.weight"][307,1] = float('nan')
try:
    validate_checkpoint(checkpoint, torch)
except ValueError:
    pass
else:
    raise AssertionError("unused malicious speaker row escaped validation")
state["emb_g.weight"] = torch.zeros((200000,256), dtype=torch.float32)
try:
    validate_checkpoint(checkpoint, torch)
except ValueError:
    pass
else:
    raise AssertionError("oversized unused embedding escaped validation")
print("weights-only security probe passed")
'''
    result = subprocess.run([str(executable), "-I", "-c", script, str(project), str(tmp_path)],
                            capture_output=True, text=True, timeout=60,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "security probe passed" in result.stdout
