from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol

import numpy as np

from sditt.profiles.geometry import WheelProfileSet

from .full_case import (
    DefaultTrackContactParameters,
    FullCaseWheelRailContactResult,
    solve_default_wheel_rail_contact,
)


@dataclass(frozen=True)
class FullCaseContactModelInput:
    """Inputs for one full-case wheel-rail contact model evaluation."""

    inp_par: Mapping[str, Any]
    vehicle_parameters: Mapping[str, Any]
    wheel_profiles: WheelProfileSet
    rail_profile_selection: Mapping[str, Any]
    rail_response: Any
    displacement: np.ndarray
    velocity: np.ndarray
    front_mileage: float
    track_parameters: DefaultTrackContactParameters
    xlcs: int = 1
    fixed_d0_by_wheelset: Mapping[str, float] | None = None
    previous_relvel_max_by_wheelset: Mapping[str, Mapping[str, float]] | None = None
    use_cal_d0_trace: bool = True


class WheelRailContactModel(Protocol):
    """Replaceable full-case wheel-rail contact model interface."""

    @property
    def model_id(self) -> str:
        """Stable identifier used in cache/checkpoint fingerprints."""

    def solve(self, inputs: FullCaseContactModelInput) -> FullCaseWheelRailContactResult:
        """Return MATLAB-compatible contact arrays for force mapping."""


@dataclass(frozen=True)
class TraditionalWheelRailContactModel:
    """Adapter around the migrated MATLAB default contact routine."""

    model_id: str = "traditional:solve_default_wheel_rail_contact:v1"

    def solve(self, inputs: FullCaseContactModelInput) -> FullCaseWheelRailContactResult:
        return solve_default_wheel_rail_contact(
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
