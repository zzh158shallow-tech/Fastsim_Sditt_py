from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import sditt.contact.full_case as full_case_contact
from sditt.contact import (
    FullCaseContactModelInput,
    TraditionalWheelRailContactModel,
    solve_default_wheel_rail_contact,
)
from sditt.simulation import FullCaseRailRecovery, FullDefaultCaseSettings, prepare_default_full_case
from sditt.simulation.full_case import _preload_cache_fingerprint, _run_checkpoint_fingerprint


def _zero_rail_response(preparation: Any, *, stage: str = "Cal", front_mileage: float = 54.0) -> FullCaseRailRecovery:
    zero_track = np.zeros(preparation.system.layout.n_track, dtype=float)
    n_patches = preparation.operating_case.n_wheels * preparation.operating_case.n_contact_patch
    zero_rail = np.zeros((n_patches, 6), dtype=float)
    return FullCaseRailRecovery(
        stage=stage,
        time=0.0,
        front_mileage=front_mileage,
        modal_displacement=zero_track.copy(),
        modal_velocity=zero_track.copy(),
        modal_acceleration=zero_track.copy(),
        shape_function={},
        rail_beam_motion={"Vel_Z": {}},
        dis_rail=zero_rail.copy(),
        vel_rail=zero_rail.copy(),
        acc_rail=zero_rail.copy(),
        dyn_status_rail={},
        physical_rail_recovered=True,
    )


def _contact_input(preparation: Any, *, stage: str = "Cal", front_mileage: float = 54.0) -> FullCaseContactModelInput:
    rail_response = _zero_rail_response(preparation, stage=stage, front_mileage=front_mileage)
    zero_state = np.zeros(preparation.total_dof, dtype=float)
    return FullCaseContactModelInput(
        inp_par=preparation.stage_inp_par[stage],
        vehicle_parameters=preparation.vehicle_parameters.values,
        wheel_profiles=preparation.wheel_profiles,
        rail_profile_selection=preparation.profile_selector.select(front_mileage),
        rail_response=rail_response,
        displacement=zero_state,
        velocity=zero_state,
        front_mileage=front_mileage,
        track_parameters=preparation.track_contact_parameters,
    )


def test_traditional_contact_model_matches_direct_default_solver() -> None:
    preparation = prepare_default_full_case(settings=FullDefaultCaseSettings(cut_freq=50.0))
    inputs = _contact_input(preparation)

    via_model = TraditionalWheelRailContactModel().solve(inputs)
    direct = solve_default_wheel_rail_contact(
        inputs.inp_par,
        inputs.vehicle_parameters,
        inputs.wheel_profiles,
        inputs.rail_profile_selection,
        inputs.rail_response,
        inputs.displacement,
        inputs.velocity,
        front_mileage=inputs.front_mileage,
        track_parameters=inputs.track_parameters,
        xlcs=inputs.xlcs,
        fixed_d0_by_wheelset=inputs.fixed_d0_by_wheelset,
        previous_relvel_max_by_wheelset=inputs.previous_relvel_max_by_wheelset,
        use_cal_d0_trace=inputs.use_cal_d0_trace,
    )

    assert via_model.xlcs == direct.xlcs
    for field_name in ("pjc", "pjch", "pjcc", "prhx", "prhxf"):
        assert np.allclose(getattr(via_model, field_name), getattr(direct, field_name))
    assert via_model.d0_by_wheelset.keys() == direct.d0_by_wheelset.keys()
    for wheelset, d0 in via_model.d0_by_wheelset.items():
        assert d0 == pytest.approx(direct.d0_by_wheelset[wheelset])
    assert via_model.relvel_max_by_wheelset.keys() == direct.relvel_max_by_wheelset.keys()


def test_default_contact_model_uses_hertz_normal_and_fastsim_tangential(monkeypatch: pytest.MonkeyPatch) -> None:
    preparation = prepare_default_full_case(settings=FullDefaultCaseSettings(cut_freq=50.0))
    inputs = _contact_input(preparation)
    calls = {"count": 0}
    original = full_case_contact.fastsim_tangential_creep_force

    def wrapped_fastsim(*args: Any, **kwargs: Any):
        calls["count"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(full_case_contact, "fastsim_tangential_creep_force", wrapped_fastsim)

    result = TraditionalWheelRailContactModel().solve(inputs)

    assert inputs.inp_par["Type_Normal"] == "Hertz"
    assert calls["count"] > 0
    assert np.linalg.norm(result.prhxf) > 0.0


class FingerprintContactModel:
    model_id = "test:fingerprint-contact-model:v1"

    def solve(self, inputs: FullCaseContactModelInput):  # pragma: no cover - fingerprint only
        return TraditionalWheelRailContactModel().solve(inputs)


def test_contact_model_id_is_part_of_cache_and_checkpoint_fingerprints() -> None:
    model = FingerprintContactModel()
    preparation = prepare_default_full_case(
        settings=FullDefaultCaseSettings(
            cut_freq=50.0,
            contact_model=model,
        )
    )

    preload_fingerprint = _preload_cache_fingerprint(preparation)
    checkpoint_fingerprint = _run_checkpoint_fingerprint(preparation)

    assert preload_fingerprint["settings"]["contact_model_id"] == model.model_id
    assert checkpoint_fingerprint["settings"]["contact_model_id"] == model.model_id
