"""Reproducible folder build; shared native libraries remain replaceable."""
from __future__ import annotations

import importlib.metadata
import shutil
import argparse
import os
import sys
from pathlib import Path

import PyInstaller.__main__

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "portable"
WORK = ROOT.parents[1] / "work" / "pyinstaller"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--dist-dir", type=Path, default=DIST)
    parser.add_argument("--rvc-runtime", type=Path)
    parser.add_argument("--rvc-assets", type=Path)
    # One folder holding models/, rvc-runtime/ and rvc-assets/, used for any
    # of the three not given explicitly.
    parser.add_argument("--assets", type=Path)
    options = parser.parse_args()
    if options.assets is not None:
        options.model_dir = options.model_dir or options.assets / "models"
        options.rvc_runtime = options.rvc_runtime or options.assets / "rvc-runtime"
        options.rvc_assets = options.rvc_assets or options.assets / "rvc-assets"
    # PyInstaller deletes the previous build folder before it starts, and the
    # large runtime and models are only copied back afterwards. Check every
    # source first so a missing folder cannot leave a gutted program behind.
    required = {"--model-dir": (options.model_dir, "base/model.bin"),
                "--rvc-runtime": (options.rvc_runtime, "python.exe"),
                "--rvc-assets": (options.rvc_assets, "rmvpe.pt")}
    problems = [f"{flag}: {folder}" for flag, (folder, marker) in required.items()
                if folder is not None and not (folder / marker).is_file()]
    if problems:
        raise SystemExit("打包已取消，没有改动任何文件。以下来源不存在或不完整：\n  " + "\n  ".join(problems))
    distribution_root = options.dist_dir.resolve()
    # Keep unrelated bundled SDKs (e.g. Poppler ICU) out of DLL resolution.
    windows = Path(os.environ.get("WINDIR", "C:/Windows"))
    os.environ["PATH"] = os.pathsep.join((str(Path(sys.executable).parent), sys.base_prefix, str(windows / "System32"), str(windows)))
    args = [
        str(ROOT / "run.py"), "--name=SoundDeck", "--noconfirm", "--clean", "--windowed", "--onedir",
        f"--distpath={distribution_root}", f"--workpath={WORK}", f"--specpath={WORK}", f"--paths={ROOT}",
        "--collect-all=pedalboard", "--collect-all=pyaudiowpatch", "--collect-all=ctranslate2",
        "--collect-all=faster_whisper", "--collect-all=tokenizers", "--collect-all=onnxruntime",
        "--collect-data=huggingface_hub", "--collect-data=certifi", "--collect-data=av", "--collect-all=opencc",
        "--exclude-module=torch", "--exclude-module=tensorflow", "--exclude-module=matplotlib",
        "--exclude-module=IPython", "--exclude-module=tkinter", "--exclude-module=pytest",
        "--exclude-module=PySide6.QtWebEngineCore", "--exclude-module=PySide6.QtWebEngineWidgets",
        "--exclude-module=PySide6.QtQml", "--exclude-module=PySide6.QtQuick",
    ]
    PyInstaller.__main__.run(args)
    folder = distribution_root / "SoundDeck"
    # Qt's Windows build uses Windows' ICU API. An SDK ICU DLL has different
    # symbol names; never shadow the system ICU with a collected SDK variant.
    for filename in ("icuuc.dll", "icudt78.dll"):
        (folder / "_internal" / filename).unlink(missing_ok=True)
    if options.model_dir is not None:
        shutil.copytree(options.model_dir, folder / "models", dirs_exist_ok=True)
    if options.rvc_runtime is not None:
        shutil.copytree(options.rvc_runtime, folder / "rvc-runtime", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if options.rvc_assets is not None:
        shutil.copytree(options.rvc_assets, folder / "rvc-assets", dirs_exist_ok=True)
    if (ROOT / "presets").is_dir():
        shutil.copytree(ROOT / "presets", folder / "presets", dirs_exist_ok=True)
    if (ROOT / "vendor").is_dir():
        shutil.copytree(ROOT / "vendor", folder / "vendor", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    source = folder / "source"
    source.mkdir(exist_ok=True)
    for name in ("sounddeck", "tests"):
        shutil.copytree(ROOT / name, source / name, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("run.py", "requirements.txt", "requirements-lock.txt", "pytest.ini", "README.md", "RVC_GUIDE.md", "TESTING.md", "THIRD_PARTY_NOTICES.md", "LICENSE", "build.py", "build.ps1", "install.ps1", "start.bat", "FEATURES_GUIDE.md"):
        if (ROOT / name).exists():
            shutil.copy2(ROOT / name, source / name)
    for name in ("README.md", "RVC_GUIDE.md", "TESTING.md", "THIRD_PARTY_NOTICES.md", "LICENSE", "PEDALBOARD_PRESETS.md", "FEATURES_GUIDE.md"):
        shutil.copy2(ROOT / name, folder / name)
    licenses = folder / "licenses"
    licenses.mkdir(exist_ok=True)
    installed = []
    for distribution in importlib.metadata.distributions():
        distribution_name = distribution.metadata.get("Name", "unknown")
        installed.append(f"{distribution_name}=={distribution.version}")
        for file in distribution.files or []:
            if any(term in Path(str(file)).name.lower() for term in ("license", "notice", "copying", "copyright")):
                original = Path(distribution.locate_file(file))
                if original.is_file():
                    safe_parts = [part for part in Path(str(file)).parts if part not in ("..", ".") and ":" not in part and part not in ("/", "\\")]
                    target = licenses / distribution_name / Path(*safe_parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(original, target)
    (licenses / "installed-versions.txt").write_text("\n".join(sorted(installed)) + "\n", encoding="utf-8")
    print(f"Built: {folder / 'SoundDeck.exe'}")


if __name__ == "__main__":
    main()
