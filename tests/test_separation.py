import json
from pathlib import Path
import sys
import threading
import time

import numpy as np
import pytest

from sounddeck.rvc_backend import RVCConfig
from sounddeck.separation import SeparationService, SeparationError, SeparationCancelled, bundled_root, find_model
from sounddeck.separation_worker import Runtime, UVR_FILES, verify_uvr


FAKE = '''
import array, json, os, struct, sys, time
MODE = "MODE_VALUE"
def exact(n):
    result = b""
    while len(result) < n:
        item = sys.stdin.buffer.read(n - len(result))
        if not item: raise EOFError()
        result += item
    return result
def reply(header, payload=b""):
    header["pcm_bytes"] = len(payload)
    metadata = json.dumps(header).encode()
    sys.stdout.buffer.write(struct.pack("<I",len(metadata)) + metadata + payload)
    sys.stdout.buffer.flush()
if MODE == "startuphang": time.sleep(30)
options=json.loads(sys.argv[sys.argv.index("--config")+1])
reply({"id":0,"ok":True,"info":{"pid":os.getpid(),"device":"cpu","model":"fake","vendor":options["rvc_root"],"model_path":options["model_path"]}})
if MODE == "blocked": time.sleep(30)
while True:
    try:
        header=json.loads(exact(struct.unpack("<I",exact(4))[0]))
        data=array.array("f"); data.frombytes(exact(header["pcm_bytes"]))
    except EOFError: break
    ident=header["id"]
    if MODE == "hang": time.sleep(30)
    if MODE == "slow": time.sleep(.3)
    if MODE == "crash": raise SystemExit(3)
    if MODE == "error": reply({"id":ident,"ok":False,"error":"模型不可用"}); continue
    reply({"id":ident,"ok":True,"type":"progress","progress":.5})
    channels=header["channels"]
    result=array.array("f")
    for n in range(0,len(data),channels):
        values=data[n:n+channels]
        result.extend(x*.7 for x in values)
        result.extend(x*.3 for x in values)
    if MODE == "nan": result[0]=float("nan")
    if MODE == "peak": result=array.array("f",(x*3 for x in result))
    frames=header["frames"]
    if MODE == "short": result=result[:-channels*2]; frames-=1
    if MODE == "wrongid": ident+=1
    reply({"id":ident,"ok":True,"rate":12345 if MODE=="badrate" else header["rate"],
           "frames":frames,"channels":channels},result.tobytes())
'''


def service(tmp_path, mode="normal", **kwargs):
    script=tmp_path/"fake.py"
    script.write_text(FAKE.replace("MODE_VALUE", mode),encoding="utf-8")
    (tmp_path/"SOURCE.json").write_text("{}")
    (tmp_path/"SOURCE_UVR.json").write_text("{}")
    model=tmp_path/"HP2_all_vocals.pth"
    model.write_bytes(b"fake")
    options={"python_executable":getattr(sys,"_base_executable",sys.executable),"rvc_root":str(tmp_path),
             "hubert_dir":"unused","rmvpe_path":"unused"}
    options.update(kwargs.pop("runtime", {}))
    return SeparationService(options,model,worker_script=script,**kwargs)


@pytest.mark.parametrize("channels",[1,2])
def test_frame_major_stems_preserve_duration_channels_and_original(tmp_path,channels):
    client=service(tmp_path)
    audio=np.linspace(-.7,.7,1000*channels,dtype=np.float32).reshape(1000,channels)
    original=audio.copy()
    updates=[]
    try:
        voice,music,rate=client.separate(audio,48000,progress=lambda value,message: updates.append((value,message)))
        assert voice.shape==audio.shape==music.shape and rate==48000
        assert voice.dtype==np.float32 and music.dtype==np.float32
        np.testing.assert_allclose(voice,audio*.7,atol=1e-7)
        np.testing.assert_allclose(music,audio*.3,atol=1e-7)
        np.testing.assert_array_equal(audio,original)
        assert not np.shares_memory(voice,audio) and not np.shares_memory(music,audio)
        assert updates[0][0]==0 and updates[-1][0]==1
        assert all(a[0]<=b[0] for a,b in zip(updates,updates[1:]))
        assert client.info["pid"]>0
    finally:
        client.close()


def test_long_clip_chunks_keep_exact_samples_and_one_worker(tmp_path):
    client=service(tmp_path,chunk_seconds=1,context_seconds=.1)
    source=np.sin(np.arange(25000,dtype=np.float32)*.01)*.5
    try:
        voice,music,rate=client.separate(source,8000)
        assert voice.shape==(len(source),1) and music.shape==voice.shape and rate==8000
        np.testing.assert_allclose(voice[:,0],source*.7,atol=1e-7)
        np.testing.assert_allclose(music[:,0],source*.3,atol=1e-7)
        assert client._request_id==4
        worker=client._process.pid
        client.separate(source[:100],8000)
        assert client._process.pid==worker
    finally:
        client.close()


def test_shared_peak_guard_keeps_relative_stem_levels(tmp_path):
    client=service(tmp_path,"peak")
    try:
        voice,music,_=client.separate(np.ones((100,2),dtype=np.float32),44100)
        assert np.max(np.abs(voice))<=1 and np.max(np.abs(music))<=1
        np.testing.assert_allclose(voice,1)
        np.testing.assert_allclose(music,.3/.7,atol=1e-7)
    finally:
        client.close()


@pytest.mark.parametrize("mode",["nan","short","wrongid","badrate","error","crash"])
def test_invalid_worker_response_fails_and_cleans_process(tmp_path,mode):
    client=service(tmp_path,mode)
    try:
        with pytest.raises(SeparationError):
            client.separate(np.zeros((100,2),dtype=np.float32),44100)
        assert client._process is None
    finally:
        client.close()


@pytest.mark.parametrize("mode,frames",[("startuphang",100),("hang",100),("blocked",2_000_000)])
def test_cancel_kills_loading_inference_and_blocked_input(tmp_path,mode,frames):
    client=service(tmp_path,mode)
    cancel=threading.Event()
    errors=[]
    def run():
        try:
            client.separate(np.zeros((frames,2),dtype=np.float32),44100,cancel=cancel)
        except Exception as error:
            errors.append(error)
    job=threading.Thread(target=run)
    job.start()
    time.sleep(.15)
    started=time.monotonic()
    cancel.set()
    job.join(2.5)
    client.close()
    assert not job.is_alive() and time.monotonic()-started<2.5
    assert len(errors)==1 and isinstance(errors[0],SeparationCancelled)
    assert client._process is None


def test_timeout_is_bounded_and_worker_removed(tmp_path):
    client=service(tmp_path,"hang",runtime={"request_timeout":1})
    try:
        with pytest.raises(SeparationError,match="超时"):
            client.separate(np.zeros(100,dtype=np.float32),8000)
        assert client._process is None
    finally:
        client.close()


def test_queued_cancellation_does_not_kill_running_clip(tmp_path):
    client=service(tmp_path,"slow")
    cancel=threading.Event()
    results,errors=[],[]
    def run(event=None):
        try: results.append(client.separate(np.ones(100,dtype=np.float32)*.2,8000,cancel=event))
        except Exception as error: errors.append(error)
    first,second=threading.Thread(target=run),threading.Thread(target=run,args=(cancel,))
    try:
        first.start()
        deadline=time.monotonic()+1
        while client._request_id<1 and time.monotonic()<deadline: time.sleep(.005)
        second.start()
        time.sleep(.05)
        cancel.set()
        second.join(1)
        first.join(1)
        assert not first.is_alive() and not second.is_alive()
        assert len(results)==1 and len(errors)==1 and isinstance(errors[0],SeparationCancelled)
        assert client._process.poll() is None
    finally:
        client.close()


def test_no_local_model_reports_clear_error_without_download(tmp_path):
    config=RVCConfig(sys.executable,tmp_path/"vendor/rvc","unused",tmp_path/"rvc-assets/rmvpe.pt")
    with pytest.raises(SeparationError,match="HP2_all_vocals"):
        find_model(config,bundle_root=tmp_path)
    weights=tmp_path/"models/rvc/assets/uvr5_weights"
    weights.mkdir(parents=True)
    (weights/"HP5_only_main_vocal.pth").write_bytes(b"x")
    assert find_model(config,bundle_root=tmp_path).name=="HP5_only_main_vocal.pth"
    (weights/"HP2_all_vocals.pth").write_bytes(b"x")
    assert find_model(config,bundle_root=tmp_path).name=="HP2_all_vocals.pth"


@pytest.mark.parametrize("frozen",[False,True])
def test_current_bundle_uvr_and_model_override_saved_old_vendor(tmp_path,monkeypatch,frozen):
    import sounddeck.separation as module
    current=tmp_path/"new-portable"
    old=tmp_path/"old-installed"
    old_vendor=old/"vendor/rvc"
    old_vendor.mkdir(parents=True)
    (old_vendor/"SOURCE.json").write_text("{}")  # Old installation has no UVR manifest.
    current_vendor=current/"vendor/rvc"
    current_vendor.mkdir(parents=True)
    for name in ("SOURCE.json","SOURCE_UVR.json"):
        (current_vendor/name).write_text("{}")
    current_model=current/"models/rvc/assets/uvr5_weights/HP2_all_vocals.pth"
    current_model.parent.mkdir(parents=True)
    current_model.write_bytes(b"current")
    old_model=old/"models/rvc/assets/uvr5_weights/HP2_all_vocals.pth"
    old_model.parent.mkdir(parents=True)
    old_model.write_bytes(b"old")
    script=tmp_path/"fake.py"
    script.write_text(FAKE.replace("MODE_VALUE","normal"),encoding="utf-8")
    if frozen:
        monkeypatch.setattr(sys,"frozen",True,raising=False)
        monkeypatch.setattr(sys,"executable",str(current/"SoundDeck.exe"))
    else:
        monkeypatch.delattr(sys,"frozen",raising=False)
        monkeypatch.setattr(module,"__file__",str(current/"source/sounddeck/separation.py"))
    monkeypatch.setattr(SeparationService,"_worker_path",lambda self:script)
    config=RVCConfig(getattr(sys,"_base_executable",sys.executable),old_vendor,"unused",old/"rvc-assets/rmvpe.pt")
    client=SeparationService(config)
    try:
        voice,music,rate=client.separate(np.ones((100,1),dtype=np.float32)*.1,44100)
        assert rate==44100 and voice.shape==music.shape==(100,1)
        assert bundled_root()==current
        assert client.vendor_root==current_vendor
        assert Path(client.info["vendor"])==current_vendor
        assert Path(client.info["model_path"])==current_model
        assert not (old_vendor/"SOURCE_UVR.json").exists()
        assert config.rvc_root==old_vendor
    finally:
        client.close()


def test_uvr_vendor_checksum_and_tamper_rejection(tmp_path):
    project=Path(__file__).resolve().parents[1]
    assert verify_uvr(project/"vendor/rvc")== (project/"vendor/rvc").resolve()
    (tmp_path/"SOURCE_UVR.json").write_text(json.dumps({"files":{name:{"sha256":"bad"} for name in UVR_FILES}}))
    with pytest.raises(ValueError): verify_uvr(tmp_path)


@pytest.mark.parametrize("audio,rate",[(np.zeros((2,3)),44100),([float("nan")],44100),([],44100),([1],True),([1],7999)])
def test_invalid_input_never_starts_worker(tmp_path,audio,rate):
    client=service(tmp_path)
    with pytest.raises(ValueError): client.separate(audio,rate)
    assert client._process is None


def test_closed_and_pre_cancelled_service_do_not_start(tmp_path):
    client=service(tmp_path)
    cancel=threading.Event(); cancel.set()
    with pytest.raises(SeparationCancelled): client.separate([.1],44100,cancel=cancel)
    client.close()
    with pytest.raises(SeparationCancelled): client.separate([.1],44100)


def test_centered_hann_fft_and_overlap_add_preserve_all_samples():
    scipy=pytest.importorskip("scipy")
    from scipy import signal,fft
    runtime=Runtime.__new__(Runtime)
    runtime.np,runtime.signal,runtime.fft=np,signal,fft
    source=np.random.default_rng(2).standard_normal((2,4001)).astype(np.float32)*.1
    for n_fft,hop in ((640,80),(320,80),(512,160),(960,480)):
        band={"n_fft":n_fft,"hl":hop}
        # Append a full synthesis window to retain the final partial hop.
        padded=np.pad(source,((0,0),(0,n_fft)))
        spectrum=runtime.spectrogram(padded,band)
        reconstructed=runtime.inverse_spectrogram(spectrum,band,source.shape[-1])
        np.testing.assert_allclose(reconstructed,source,atol=1e-7,rtol=1e-6)
