from __future__ import annotations

import json

import numpy as np

from sditt.config import ProjectPaths
from sditt.io.portable import load_portable_data, save_portable_data
from sditt.vehicle import VehicleParameters, load_vehicle_parameters, save_vehicle_parameters_json


def test_portable_data_round_trip_preserves_nested_arrays(tmp_path) -> None:
    payload = {
        "ModeFreq": {"FT_All": np.array([[1.0, 10.0], [2.0, 20.0]])},
        "Type_SpaceIron": ["A", "B"],
        "N_Node": {"rail": np.array([[3.0]])},
    }

    path = save_portable_data(tmp_path / "Mat_FT_S8b.npz", payload, source="Mat_FT_S8b.mat")

    loaded = load_portable_data(path)
    assert np.array_equal(loaded["ModeFreq"]["FT_All"], payload["ModeFreq"]["FT_All"])
    assert loaded["Type_SpaceIron"] == ["A", "B"]
    assert np.array_equal(loaded["N_Node"]["rail"], payload["N_Node"]["rail"])

    selected = load_portable_data(path, names={"ModeFreq"})
    assert set(selected) == {"ModeFreq"}


def test_vehicle_parameters_json_round_trip(tmp_path) -> None:
    parameters = VehicleParameters(
        path=tmp_path / "Par_Vehicle_CRH380A_v6.m",
        values={
            "Mw": 2400.0,
            "K_STy_Table": np.array([[0.0, 1.0], [2.0, 3.0]]),
        },
        unsupported_statements=("ignored_statement",),
    )

    path = save_vehicle_parameters_json(tmp_path / "Par_Vehicle_CRH380A_v6.json", parameters)
    loaded = load_vehicle_parameters(path)

    assert loaded.values["Mw"] == 2400.0
    assert np.array_equal(loaded.values["K_STy_Table"], parameters.values["K_STy_Table"])
    assert loaded.unsupported_statements == ("ignored_statement",)


def test_project_paths_prefers_portable_manifest(tmp_path) -> None:
    portable = tmp_path / "python" / "data" / "portable"
    portable.mkdir(parents=True)
    (portable / "manifest.json").write_text(json.dumps({"format": "sditt-portable-inputs"}), encoding="utf-8")

    paths = ProjectPaths.from_repo_root(tmp_path)

    assert paths.matlab_dir == portable
    assert paths.modal_turnout_mat == portable / "mat" / "Mat_FT_S8b.npz"
    assert paths.default_vehicle_parameters == portable / "vehicle" / "Par_Vehicle_CRH380A_v6.json"
