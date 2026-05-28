from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from sditt.io.matlab import SparseMatrixData

PORTABLE_FORMAT = "sditt-portable-data"
PORTABLE_VERSION = 1


def portable_npz_path(path: str | Path) -> Path:
    """Return the NPZ payload path for a portable dataset base/path."""

    file_path = Path(path)
    return file_path if file_path.suffix == ".npz" else file_path.with_suffix(".npz")


def portable_meta_path(path: str | Path) -> Path:
    """Return the JSON metadata path paired with a portable NPZ payload."""

    return portable_npz_path(path).with_suffix(".json")


def save_portable_data(
    path: str | Path,
    value: Any,
    *,
    source: str | Path | None = None,
    compressed: bool = True,
) -> Path:
    """Save nested numeric/text data as a Python-readable NPZ + JSON pair.

    The payload avoids MATLAB file formats while preserving nested dict/list
    structure. Large numeric arrays go into ``.npz``; small structural metadata
    goes into the paired ``.json`` file.
    """

    npz_path = portable_npz_path(path)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    tree = _encode_value(value, arrays, ())
    metadata = {
        "format": PORTABLE_FORMAT,
        "version": PORTABLE_VERSION,
        "source": None if source is None else str(source),
        "tree": tree,
    }
    save = np.savez_compressed if compressed else np.savez
    save(npz_path, **arrays)
    portable_meta_path(npz_path).write_text(
        json.dumps(metadata, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    return npz_path


def load_portable_data(path: str | Path, names: set[str] | None = None) -> Any:
    """Load a portable NPZ + JSON pair created by :func:`save_portable_data`."""

    npz_path = portable_npz_path(path)
    metadata = json.loads(portable_meta_path(npz_path).read_text(encoding="utf-8"))
    if metadata.get("format") != PORTABLE_FORMAT:
        raise ValueError(f"unsupported portable data format: {metadata.get('format')!r}")
    if int(metadata.get("version", -1)) != PORTABLE_VERSION:
        raise ValueError(f"unsupported portable data version: {metadata.get('version')!r}")
    with np.load(npz_path, allow_pickle=False) as payload:
        return _decode_value(metadata["tree"], payload, names=names)


def summarize_portable_data(path: str | Path) -> dict[str, dict[str, Any]]:
    """Return a lightweight variable summary for a portable dataset."""

    value = load_portable_data(path)
    if not isinstance(value, dict):
        return {"value": _describe(value)}
    return {str(name): _describe(item) for name, item in value.items()}


def _encode_value(value: Any, arrays: dict[str, np.ndarray], path: tuple[str, ...]) -> dict[str, Any]:
    if isinstance(value, SparseMatrixData):
        base = _array_key(path)
        arrays[f"{base}__ir"] = np.asarray(value.ir)
        arrays[f"{base}__jc"] = np.asarray(value.jc)
        arrays[f"{base}__data"] = np.asarray(value.data)
        return {"kind": "sparse", "shape": list(value.shape), "base": base}
    if isinstance(value, dict):
        return {
            "kind": "dict",
            "items": {
                str(key): _encode_value(child, arrays, (*path, str(key)))
                for key, child in value.items()
            },
        }
    if isinstance(value, (list, tuple)):
        return {
            "kind": "list",
            "items": [
                _encode_value(child, arrays, (*path, str(index)))
                for index, child in enumerate(value)
            ],
        }
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            return {
                "kind": "list",
                "items": [
                    _encode_value(child, arrays, (*path, str(index)))
                    for index, child in enumerate(value.reshape(-1).tolist())
                ],
                "shape": list(value.shape),
            }
        key = _array_key(path)
        arrays[key] = value
        return {"kind": "array", "key": key}
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return {"kind": "scalar", "value": value}
    if hasattr(value, "__dataclass_fields__"):
        return _encode_value(asdict(value), arrays, path)
    raise TypeError(f"unsupported portable value at {'/'.join(path) or '<root>'}: {type(value).__name__}")


def _decode_value(
    node: dict[str, Any],
    arrays: np.lib.npyio.NpzFile,
    *,
    names: set[str] | None = None,
    top_level: bool = True,
) -> Any:
    kind = node["kind"]
    if kind == "dict":
        items = node["items"]
        if top_level and names is not None:
            items = {key: value for key, value in items.items() if key in names}
        return {
            key: _decode_value(child, arrays, names=None, top_level=False)
            for key, child in items.items()
        }
    if kind == "list":
        decoded = [
            _decode_value(child, arrays, names=None, top_level=False)
            for child in node["items"]
        ]
        if "shape" in node:
            return np.array(decoded, dtype=object).reshape(tuple(node["shape"]))
        return decoded
    if kind == "array":
        return np.asarray(arrays[node["key"]])
    if kind == "sparse":
        base = node["base"]
        return SparseMatrixData(
            shape=tuple(int(part) for part in node["shape"]),
            ir=np.asarray(arrays[f"{base}__ir"]),
            jc=np.asarray(arrays[f"{base}__jc"]),
            data=np.asarray(arrays[f"{base}__data"]),
        )
    if kind == "scalar":
        return node["value"]
    raise ValueError(f"unsupported portable node kind: {kind!r}")


def _array_key(path: tuple[str, ...]) -> str:
    return "__root__" if not path else "__".join(_escape_key(part) for part in path)


def _escape_key(part: str) -> str:
    return part.replace("_", "_u").replace("/", "_s").replace(".", "_d")


def _describe(value: Any) -> dict[str, Any]:
    if isinstance(value, np.ndarray):
        return {"type": "ndarray", "shape": tuple(int(part) for part in value.shape), "dtype": str(value.dtype)}
    if isinstance(value, SparseMatrixData):
        return {"type": "sparse", "shape": value.shape, "dtype": str(value.data.dtype), "nnz": value.nnz}
    if isinstance(value, dict):
        return {"type": "dict", "fields": sorted(value.keys())}
    if isinstance(value, list):
        return {"type": "list", "length": len(value)}
    return {"type": type(value).__name__}
