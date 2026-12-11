"""Local RVC model discovery and configuration without importing model code.

Settings can be restored after a file was moved. File existence is checked only
when conversion is requested. Discovery reads names and sizes; container
inspection reads ZIP metadata, never pickle objects or model tensors.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path
import zipfile


_MODEL_SUFFIXES = frozenset({".pth", ".pt"})
_SETTINGS_FIELDS = frozenset({"enabled", "model_path", "index_path", "semitones", "index_rate", "protect"})


def _path_text(value: str, label: str) -> str:
    if not isinstance(value, str) or "\x00" in value or len(value) > 32_767:
        raise ValueError(f"{label}路径必须是有效文字。")
    return value.strip()


def _numeric(value: float, label: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label}必须是有限数字。")
    try:
        result = float(value)
    except (ValueError, OverflowError) as error:
        raise ValueError(f"{label}必须是有限数字。") from error
    if not math.isfinite(result) or not low <= result <= high:
        raise ValueError(f"{label}必须在 {low:g} 到 {high:g} 之间。")
    return result


def _file_stamp(text: str) -> tuple[str, int | None, int | None]:
    if not text:
        return "", None, None
    path = Path(text).expanduser().resolve(strict=False)
    try:
        metadata = path.stat()
    except OSError:
        return str(path), None, None
    return str(path), metadata.st_mtime_ns, metadata.st_size


@dataclass(frozen=True)
class RvcSettings:
    enabled: bool = False
    model_path: str = ""
    index_path: str = ""
    semitones: float = 0.0
    index_rate: float = 0.5
    protect: float = 0.33

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError("RVC 开关必须是布尔值。")
        object.__setattr__(self, "model_path", _path_text(self.model_path, "模型"))
        object.__setattr__(self, "index_path", _path_text(self.index_path, "索引"))
        object.__setattr__(self, "semitones", _numeric(self.semitones, "RVC 音调", -24.0, 24.0))
        object.__setattr__(self, "index_rate", _numeric(self.index_rate, "索引混合", 0.0, 1.0))
        object.__setattr__(self, "protect", _numeric(self.protect, "清辅音保护", 0.0, 0.5))

    @classmethod
    def from_dict(cls, values: dict) -> "RvcSettings":
        if not isinstance(values, dict) or values.keys() - _SETTINGS_FIELDS:
            raise ValueError("RVC 设置格式无效或包含未知参数。")
        # Disk access here would prevent restoring an otherwise healthy library
        # after an external model folder was renamed or disconnected.
        return cls(**values)

    def to_dict(self) -> dict:
        return asdict(self)

    def fingerprint(self) -> tuple:
        """Hashable render key; detects replacement without hashing huge files."""
        return (self.enabled, _file_stamp(self.model_path), _file_stamp(self.index_path),
                self.semitones, self.index_rate, self.protect)

    def validate_files(self) -> tuple[Path | None, Path | None]:
        """Resolve conversion inputs without loading executable checkpoint data."""
        if not self.enabled:
            return None, None
        if not self.model_path:
            raise ValueError("请选择 RVC 模型文件。")
        model = _validate_file(self.model_path, _MODEL_SUFFIXES, "模型")
        index = _validate_file(self.index_path, {".index"}, "索引") if self.index_path else None
        return model, index


def _validate_file(text: str, suffixes: set[str] | frozenset[str], label: str) -> Path:
    path = Path(text).expanduser().resolve(strict=False)
    if path.suffix.lower() not in suffixes:
        raise ValueError(f"RVC {label}扩展名无效。")
    try:
        if not path.is_file() or path.stat().st_size <= 0:
            raise ValueError(f"找不到有效的 RVC {label}文件：{path}")
    except OSError as error:
        raise ValueError(f"无法读取 RVC {label}文件：{path}") from error
    return path


@dataclass(frozen=True)
class ModelInfo:
    path: str
    name: str
    size: int
    index_path: str = ""


def _is_model_asset(path: Path) -> bool:
    return not path.name.startswith("._") and not {"__MACOSX", ".AppleDouble"}.intersection(path.parts)


def discover_models(directory: str | Path, *, recursive: bool = True) -> list[ModelInfo]:
    """Find local weights and an unambiguous index in the same directory.

    The same stem is preferred. Otherwise a lone matching index name (common
    added_IVF..._<model>_v2 naming) or the only index in the model folder is
    suggested. Ambiguous choices stay blank so the user can choose explicitly.
    macOS resource-fork files are never treated as weights.
    """
    root = Path(directory).expanduser().resolve(strict=False)
    if not root.is_dir():
        return []
    candidates = root.rglob("*") if recursive else root.iterdir()
    models: list[Path] = []
    indexes: dict[Path, list[Path]] = {}
    for path in candidates:
        if not _is_model_asset(path):
            continue
        if path.suffix.lower() not in _MODEL_SUFFIXES | {".index"}:
            continue
        try:
            if not path.is_file() or path.stat().st_size <= 0:
                continue
        except OSError:
            continue
        if path.suffix.lower() in _MODEL_SUFFIXES:
            models.append(path)
        else:
            indexes.setdefault(path.parent, []).append(path)
    result: list[ModelInfo] = []
    for path in sorted(models, key=lambda candidate: str(candidate).casefold()):
        choices = sorted(indexes.get(path.parent, []), key=lambda candidate: candidate.name.casefold())
        exact = [candidate for candidate in choices if candidate.stem.casefold() == path.stem.casefold()]
        matching = [candidate for candidate in choices if path.stem.casefold() in candidate.stem.casefold()]
        matched = exact if exact else matching
        index = matched[0] if len(matched) == 1 else (choices[0] if len(choices) == 1 else None)
        try:
            result.append(ModelInfo(str(path.resolve()), path.stem, path.stat().st_size, str(index.resolve()) if index else ""))
        except OSError:
            continue
    return result


@dataclass(frozen=True)
class ModelContainer:
    path: str
    size: int
    format: str
    archive_entries: int = 0
    tensor_entries: int = 0
    pickle_bytes: int = 0


def inspect_model_container(path: str | Path) -> ModelContainer:
    """Inspect a PyTorch ZIP or identify a legacy pickle without executing it.

    This is a container diagnostic, not proof that a checkpoint contains an RVC
    architecture. The backend must validate tensors with safe weights-only
    loading. ZIP members are never extracted and data.pkl is never unpickled.
    """
    model = _validate_file(str(path), _MODEL_SUFFIXES, "模型")
    size = model.stat().st_size
    with model.open("rb") as stream:
        header = stream.read(4)
    if header[:2] == b"PK":
        try:
            with zipfile.ZipFile(model) as archive:
                entries = archive.infolist()
                if any(info.flag_bits & 1 for info in entries):
                    raise ValueError("模型 ZIP 包含加密内容，无法检查。")
                pickle_entries = [info for info in entries if info.filename.endswith("/data.pkl") or info.filename == "data.pkl"]
                tensor_entries = sum("/data/" in info.filename and not info.is_dir() for info in entries)
                if len(pickle_entries) != 1 or not tensor_entries:
                    raise ValueError("该 ZIP 不是有效的 PyTorch 权重容器。")
                return ModelContainer(str(model), size, "pytorch_zip", len(entries),
                                      tensor_entries, pickle_entries[0].file_size)
        except (OSError, zipfile.BadZipFile) as error:
            raise ValueError("模型 ZIP 已损坏，无法读取容器元数据。") from error
    if header[:1] == b"\x80":
        return ModelContainer(str(model), size, "legacy_pickle")
    raise ValueError("模型文件不是可识别的 PyTorch 容器。")


def model_sha256(path: str | Path) -> str:
    """One-off diagnostic digest; fingerprint() avoids this during rendering."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
