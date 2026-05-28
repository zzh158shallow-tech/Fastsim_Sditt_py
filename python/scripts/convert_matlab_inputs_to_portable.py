from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Iterable

PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from sditt.config import ProjectPaths
from sditt.io.matlab import load_mat_file, load_mat_variables
from sditt.io.portable import save_portable_data
from sditt.vehicle import load_vehicle_parameters, save_vehicle_parameters_json

DEFAULT_MODAL_VARIABLES = {
    "ModeFreq",
    "ModeShape",
    "Pos_Node",
    "N_Node",
    "DOF_Node",
    "Type_SpaceIron",
}


def main(argv: Iterable[str] | None = None) -> int:
    args = _parse_args(argv)
    repo_root = Path(args.repo_root).resolve() if args.repo_root else Path(__file__).resolve().parents[2]
    output_dir = Path(args.output_dir).resolve() if args.output_dir else repo_root / "python" / "data" / "portable"
    paths = ProjectPaths.from_repo_root(repo_root, use_portable=False)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, object] = {
        "format": "sditt-portable-inputs",
        "version": 1,
        "source_root": str(paths.matlab_dir),
        "files": {},
    }

    _convert_mat(
        paths.modal_turnout_mat,
        output_dir / "mat" / "Mat_FT_S8b.npz",
        variables=DEFAULT_MODAL_VARIABLES,
        manifest=manifest,
    )
    _convert_mat(paths.rail_pro_mat, output_dir / "mat" / "RailPro.npz", variables=None, manifest=manifest)
    _convert_mat(paths.baseplate_pro_mat, output_dir / "mat" / "BaseplatePro.npz", variables=None, manifest=manifest)

    vehicle = load_vehicle_parameters(paths.default_vehicle_parameters)
    vehicle_path = save_vehicle_parameters_json(
        output_dir / "vehicle" / "Par_Vehicle_CRH380A_v6.json",
        vehicle,
    )
    _record_file(manifest, paths.default_vehicle_parameters, vehicle_path)

    _copy_text_inputs(paths, output_dir, manifest)
    _copy_profile_inputs(paths.profile_dir, output_dir / paths.profile_dir.name, manifest)

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"wrote {manifest_path}")
    print("portable inputs are ready; normal Python runs will prefer them automatically")
    return 0


def _parse_args(argv: Iterable[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert SDITT MATLAB-origin inputs into Python-readable portable data.",
    )
    parser.add_argument("--repo-root", default=None, help="Repository root. Defaults to the current project root.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Portable data directory. Defaults to python/data/portable under the repo root.",
    )
    return parser.parse_args(argv)


def _convert_mat(
    source: Path,
    destination: Path,
    *,
    variables: set[str] | None,
    manifest: dict[str, object],
) -> None:
    print(f"converting {source} -> {destination}")
    mat_file = load_mat_file(source) if variables is None else load_mat_variables(source, variables)
    save_portable_data(destination, mat_file.variables, source=source)
    _record_file(manifest, source, destination)


def _copy_text_inputs(paths: ProjectPaths, output_dir: Path, manifest: dict[str, object]) -> None:
    candidates = [
        paths.matlab_dir / "Mileage_prr_2.txt",
        *sorted(paths.matlab_dir.glob("DR_S8b_*.txt")),
    ]
    for source in candidates:
        if not source.exists():
            continue
        destination = output_dir / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        _record_file(manifest, source, destination)


def _copy_profile_inputs(source_dir: Path, destination_dir: Path, manifest: dict[str, object]) -> None:
    print(f"copying profiles {source_dir} -> {destination_dir}")
    if destination_dir.exists():
        shutil.rmtree(destination_dir)
    shutil.copytree(
        source_dir,
        destination_dir,
        ignore=shutil.ignore_patterns("*.m", "*.asv", "*.autosave", ".DS_Store"),
    )
    files = [path for path in destination_dir.rglob("*") if path.is_file()]
    manifest["profile_file_count"] = len(files)
    manifest["profile_source"] = str(source_dir)


def _record_file(manifest: dict[str, object], source: Path, destination: Path) -> None:
    files = manifest.setdefault("files", {})
    assert isinstance(files, dict)
    files[str(destination)] = {
        "source": str(source),
        "source_sha256": _sha256(source),
        "source_size": source.stat().st_size,
        "destination_size": destination.stat().st_size if destination.exists() else None,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
