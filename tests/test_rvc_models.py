"""RVC configuration and local discovery never execute checkpoint objects."""

from dataclasses import FrozenInstanceError
import hashlib
import os
from pathlib import Path
from unittest.mock import patch
import zipfile

import pytest

from sounddeck.rvc_models import (
    RvcSettings, discover_models, inspect_model_container, model_sha256,
)


def write_file(root, name, data=b"test"):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_settings_restore_missing_models_without_touching_disk_and_are_immutable():
    with patch.object(Path, "stat", side_effect=AssertionError("Restoring settings must not inspect disk")):
        settings = RvcSettings.from_dict({"enabled": True, "model_path": " missing.pth ", "index_path": "missing.index"})
    assert settings.model_path == "missing.pth"
    assert settings.to_dict() == {"enabled": True, "model_path": "missing.pth", "index_path": "missing.index",
                                  "semitones": 0.0, "index_rate": 0.5, "protect": 0.33}
    assert RvcSettings.from_dict(settings.to_dict()) == settings
    with pytest.raises(FrozenInstanceError):
        settings.enabled = False


@pytest.mark.parametrize("parameters", [
    {"enabled": 1}, {"enabled": "true"}, {"model_path": None}, {"index_path": Path("voice.index")},
    {"model_path": "x\x00.pth"}, {"model_path": "x" * 32_768},
    {"semitones": True}, {"semitones": "3"}, {"semitones": 25}, {"semitones": -25},
    {"semitones": float("nan")}, {"semitones": float("inf")}, {"semitones": 10 ** 1000},
    {"index_rate": -0.01}, {"index_rate": 1.01}, {"index_rate": True}, {"index_rate": float("nan")},
    {"protect": -0.01}, {"protect": 0.51}, {"protect": "0.3"}, {"protect": float("inf")},
])
def test_settings_reject_invalid_types_nonfinite_values_and_ranges(parameters):
    with pytest.raises(ValueError):
        RvcSettings.from_dict(parameters)


@pytest.mark.parametrize("parameters", [
    {"semitones": -24, "index_rate": 0, "protect": 0},
    {"semitones": 24, "index_rate": 1, "protect": 0.5},
])
def test_parameter_boundaries_are_valid_and_serialized_as_numbers(parameters):
    settings = RvcSettings.from_dict(parameters)
    assert settings.semitones == parameters["semitones"]
    assert settings.index_rate == parameters["index_rate"]
    assert settings.protect == parameters["protect"]
    assert isinstance(settings.semitones, float)


@pytest.mark.parametrize("parameters", [None, [], {"unexpected": 1}])
def test_from_dict_rejects_invalid_configuration_shape(parameters):
    with pytest.raises(ValueError):
        RvcSettings.from_dict(parameters)


def test_conversion_file_validation_checks_missing_empty_and_wrong_suffixes(tmp_path):
    assert RvcSettings(model_path="moved.pth").validate_files() == (None, None)
    with pytest.raises(ValueError):
        RvcSettings(enabled=True).validate_files()
    with pytest.raises(ValueError):
        RvcSettings(enabled=True, model_path=str(tmp_path / "missing.pth")).validate_files()
    empty = write_file(tmp_path, "empty.pth", b"")
    with pytest.raises(ValueError):
        RvcSettings(enabled=True, model_path=str(empty)).validate_files()
    wrong = write_file(tmp_path, "voice.wav")
    with pytest.raises(ValueError):
        RvcSettings(enabled=True, model_path=str(wrong)).validate_files()
    model = write_file(tmp_path, "voice.PTH")
    index = write_file(tmp_path, "voice.INDEX")
    assert RvcSettings(enabled=True, model_path=str(model)).validate_files() == (model.resolve(), None)
    assert RvcSettings(enabled=True, model_path=str(model), index_path=str(index)).validate_files() == (model.resolve(), index.resolve())
    with pytest.raises(ValueError):
        RvcSettings(enabled=True, model_path=str(model), index_path=str(tmp_path / "missing.index")).validate_files()


def test_fingerprint_detects_model_and_index_replacement_without_reading_or_hashing_files(tmp_path):
    model = write_file(tmp_path, "voice.pth")
    index = write_file(tmp_path, "voice.index")
    settings = RvcSettings(enabled=True, model_path=str(model), index_path=str(index))
    with patch.object(Path, "open", side_effect=AssertionError("Render fingerprints must not read model bodies")), patch.object(hashlib, "file_digest", side_effect=AssertionError("Render fingerprints must not hash models")):
        before = settings.fingerprint()
        assert settings.fingerprint() == before
        assert hash(before)
    model.write_bytes(b"replacement with another size")
    after_model = settings.fingerprint()
    assert after_model != before
    metadata = index.stat()
    os.utime(index, ns=(metadata.st_atime_ns, metadata.st_mtime_ns + 1_000_000))
    assert settings.fingerprint() != after_model
    assert RvcSettings(enabled=True, model_path=str(model), index_path=str(index), semitones=1).fingerprint() != settings.fingerprint()


def test_missing_model_has_a_stable_fingerprint_until_it_appears(tmp_path):
    path = tmp_path / "missing.pth"
    settings = RvcSettings(enabled=True, model_path=str(path))
    missing = settings.fingerprint()
    assert missing == settings.fingerprint()
    path.write_bytes(b"now present")
    assert settings.fingerprint() != missing


def test_discovery_pairs_local_indexes_excludes_resource_forks_and_does_not_hash(tmp_path):
    first = write_file(tmp_path, "voice.PTH")
    exact = write_file(tmp_path, "voice.INDEX")
    second = write_file(tmp_path, "nested/second.pt")
    matching = write_file(tmp_path, "nested/added_IVF100_Flat_nprobe_1_second_v2.index")
    write_file(tmp_path, "nested/another.index")
    write_file(tmp_path, "__MACOSX/._fake.pth")
    write_file(tmp_path, ".AppleDouble/fake.pth")
    write_file(tmp_path, "._fake.pt")
    write_file(tmp_path, "empty.pth", b"")
    with patch.object(Path, "open", side_effect=AssertionError("Discovery must not load model bodies")):
        found = discover_models(tmp_path)
    assert {model.name for model in found} == {"voice", "second"}
    by_name = {model.name: model for model in found}
    assert by_name["voice"].path == str(first.resolve())
    assert by_name["voice"].index_path == str(exact.resolve())
    assert by_name["second"].path == str(second.resolve())
    assert by_name["second"].index_path == str(matching.resolve())
    assert by_name["voice"].size == 4
    assert [model.name for model in discover_models(tmp_path, recursive=False)] == ["voice"]
    assert discover_models(tmp_path / "missing-directory") == []


def test_ambiguous_index_choices_are_left_for_user_selection(tmp_path):
    write_file(tmp_path, "voice.pth")
    write_file(tmp_path, "added_IVF_voice_v1.index")
    write_file(tmp_path, "added_IVF_voice_v2.index")
    assert discover_models(tmp_path)[0].index_path == ""
    lone = write_file(tmp_path, "lone/model.pth")
    lone_index = write_file(tmp_path, "lone/different-name.index")
    found = next(model for model in discover_models(tmp_path) if model.path == str(lone.resolve()))
    assert found.index_path == str(lone_index.resolve())


def test_container_inspection_never_unpickles_or_extracts_members(tmp_path):
    model = tmp_path / "voice.pth"
    # Deliberately invalid executable-looking pickle bytes: inspection must only
    # use member metadata and must never try to interpret this payload.
    payload = b"cos\nsystem\n(S'do not execute'\ntR."
    with zipfile.ZipFile(model, "w") as archive:
        archive.writestr("archive/data.pkl", payload)
        archive.writestr("archive/data/0", b"tensor bytes")
        archive.writestr("archive/version", b"3")
    with patch.object(zipfile.ZipFile, "read", side_effect=AssertionError("No member bodies may be loaded")), patch.object(zipfile.ZipFile, "extract", side_effect=AssertionError("No extraction")):
        metadata = inspect_model_container(model)
    assert metadata.format == "pytorch_zip"
    assert metadata.archive_entries == 3
    assert metadata.tensor_entries == 1
    assert metadata.pickle_bytes == len(payload)
    assert metadata.path == str(model.resolve())


def test_legacy_pickle_is_identified_without_execution(tmp_path):
    model = write_file(tmp_path, "legacy.pth", b"\x80\x02not a real checkpoint")
    assert inspect_model_container(model).format == "legacy_pickle"


@pytest.mark.parametrize("kind", ["text", "broken_zip", "unrelated_zip"])
def test_invalid_container_is_rejected_without_loading_weights(tmp_path, kind):
    model = tmp_path / "invalid.pth"
    if kind == "unrelated_zip":
        with zipfile.ZipFile(model, "w") as archive:
            archive.writestr("ordinary.txt", b"not weights")
    else:
        model.write_bytes(b"PKbroken" if kind == "broken_zip" else b"environment path configuration")
    with pytest.raises(ValueError):
        inspect_model_container(model)


def test_one_off_sha256_matches_digest_and_does_not_modify_file(tmp_path):
    payload = b"checkpoint verification only"
    model = write_file(tmp_path, "voice.pth", payload)
    before = model.stat()
    assert model_sha256(model) == hashlib.sha256(payload).hexdigest()
    assert model.read_bytes() == payload
    assert model.stat().st_mtime_ns == before.st_mtime_ns
