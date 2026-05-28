from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sditt.contact import (
    FullCaseContactModelInput,
    TraditionalWheelRailContactModel,
    solve_default_wheel_rail_contact,
)
from sditt.simulation import FullCaseRailRecovery, FullDefaultCaseSettings, prepare_default_full_case
from sditt.simulation.full_case import _preload_cache_fingerprint, _run_checkpoint_fingerprint
from sditt.track import rail_dyn_modal_ft


def _zero_rail_response(preparation: Any, *, stage: str = "Cal", front_mileage: float = 54.0) -> FullCaseRailRecovery:
    shape_function, rail_beam_motion = preparation.shape_function_context.evaluate(front_mileage)
    zero_track = np.zeros(preparation.system.layout.n_track, dtype=float)
    dis_rail, vel_rail, acc_rail, dyn_status_rail = rail_dyn_modal_ft(
        preparation.stage_inp_par[stage],
        zero_track,
        zero_track,
        zero_track,
        shape_function,
    )
    return FullCaseRailRecovery(
        stage=stage,
        time=0.0,
        front_mileage=front_mileage,
        modal_displacement=zero_track.copy(),
        modal_velocity=zero_track.copy(),
        modal_acceleration=zero_track.copy(),
        shape_function=shape_function,
        rail_beam_motion=rail_beam_motion,
        dis_rail=dis_rail,
        vel_rail=vel_rail,
        acc_rail=acc_rail,
        dyn_status_rail=dyn_status_rail,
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
