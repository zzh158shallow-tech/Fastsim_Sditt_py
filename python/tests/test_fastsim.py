from __future__ import annotations

import pytest
import numpy as np

from sditt.contact import FastSimInputs, Fastsim, fastsim_forces, fastsim_tangential_creep_force


@pytest.mark.parametrize(
    ("inputs", "dy", "tolerance", "expected"),
    [
        (FastSimInputs(0.0, -2.0, 2.0, 4.0, 5.0, 5.0), 0.4, 3.0, (0.0, 0.1843)),
        (FastSimInputs(0.0, -2.0, 2.0, 4.0, 5.0, 5.0), 0.4, 0.09, (0.0, 0.1850)),
        (FastSimInputs(1.0, -2.0, 2.0, 4.0, 5.0, 5.0), 0.4, 0.09, (0.5720, 0.1838)),
        (FastSimInputs(1.0, -2.0, 2.0, 4.0, 5.0, 5.0), 0.4, 3.0, (0.5684, 0.1857)),
        (FastSimInputs(1.0, -2.0, 2.0, 1.0, 5.0, 5.0), 0.4, 0.09, (0.4530, 0.8299)),
    ],
)
def test_fastsim_forces_match_kalker_1982_reference_cases(
    inputs: FastSimInputs,
    dy: float,
    tolerance: float,
    expected: tuple[float, float],
) -> None:
    result = fastsim_forces(inputs, dy=dy, tolerance=tolerance)

    assert result.tx == pytest.approx(expected[0], abs=1e-2)
    assert result.ty == pytest.approx(expected[1], abs=1e-2)


def test_fastsim_class_keeps_original_t_vector_shape() -> None:
    solver = Fastsim(FastSimInputs(1.0, -2.0, 2.0, 4.0, 5.0, 5.0))

    result = solver.v1(dy=0.4, tolerance=0.09)

    assert solver.t == (result.tx, result.ty)


def test_fastsim_rejects_invalid_mesh_inputs() -> None:
    with pytest.raises(ValueError, match="mx and my"):
        fastsim_forces(FastSimInputs(0.0, -2.0, 2.0, 4.0, 0.0, 5.0))

    with pytest.raises(ZeroDivisionError, match="fx"):
        fastsim_forces(FastSimInputs(0.0, -2.0, 0.0, 4.0, 5.0, 5.0))


def test_fastsim_tangential_creep_force_returns_zero_for_open_contact() -> None:
    result = fastsim_tangential_creep_force(
        normal_force=np.array([0.0]),
        creepage=np.array([[0.1, 0.2, 0.0]]),
        rolling_radius_sum=np.array([0.5]),
        wheel_rolling_radius=np.array([0.43]),
        m=np.array([2.0]),
        n=np.array([0.5]),
        elastic_modulus=2.14e11,
        poisson_ratio=0.3,
        friction_coefficient=0.4,
        vehicle_speed=80.0,
        contact_to_track=np.eye(3),
    )

    assert np.allclose(result.saturated_force, 0.0)
    assert np.allclose(result.force_track, 0.0)


def test_fastsim_tangential_creep_force_respects_friction_limit() -> None:
    normal = 1.0e5
    friction = 0.35
    result = fastsim_tangential_creep_force(
        normal_force=np.array([normal]),
        creepage=np.array([[0.5, 0.25, 0.0]]),
        rolling_radius_sum=np.array([0.5]),
        wheel_rolling_radius=np.array([0.43]),
        m=np.array([2.0]),
        n=np.array([0.5]),
        elastic_modulus=2.14e11,
        poisson_ratio=0.3,
        friction_coefficient=friction,
        vehicle_speed=80.0,
    )

    assert result.linear_tangent_norm[0] > friction * normal
    assert result.saturated_tangent_norm[0] <= friction * normal + 1.0e-9
    assert np.linalg.norm(result.saturated_force[0, :2]) <= friction * normal + 1.0e-9


def test_fastsim_tangential_creep_force_matches_linear_small_creep_region() -> None:
    result = fastsim_tangential_creep_force(
        normal_force=np.array([1.0e5]),
        creepage=np.array([[1.0e-7, 2.0e-7, 0.0]]),
        rolling_radius_sum=np.array([0.5]),
        wheel_rolling_radius=np.array([0.43]),
        m=np.array([2.0]),
        n=np.array([0.5]),
        elastic_modulus=2.14e11,
        poisson_ratio=0.3,
        friction_coefficient=0.4,
        vehicle_speed=80.0,
    )

    assert np.allclose(result.saturated_force, result.linear_force)
    assert result.saturation_scale[0] == pytest.approx(1.0)


def test_fastsim_tangential_creep_force_maps_contact_force_to_track_coordinates() -> None:
    transform = np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    result = fastsim_tangential_creep_force(
        normal_force=np.array([1.0e5]),
        creepage=np.array([[1.0e-5, 2.0e-5, 1.0e-5]]),
        rolling_radius_sum=np.array([0.5]),
        wheel_rolling_radius=np.array([0.43]),
        m=np.array([2.0]),
        n=np.array([0.5]),
        elastic_modulus=2.14e11,
        poisson_ratio=0.3,
        friction_coefficient=0.4,
        vehicle_speed=80.0,
        contact_to_track=transform,
    )

    assert result.force_track is not None
    assert result.force_track.shape == (1, 6)
    assert np.allclose(result.force_track[0, :3], np.array([result.saturated_force[0, 0], result.saturated_force[0, 1], 0.0]) @ transform)
    assert np.allclose(result.force_track[0, 3:], np.array([0.0, 0.0, result.saturated_force[0, 2]]) @ transform)
