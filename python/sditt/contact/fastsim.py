from __future__ import annotations

from dataclasses import dataclass
from math import floor, pi, sqrt


@dataclass(frozen=True)
class FastSimInputs:
    """Inputs for Kalker's FASTSIM simplified rolling-contact algorithm."""

    ux: float
    uy: float
    fx: float
    fy: float
    mx: float
    my: float


@dataclass(frozen=True)
class FastSimResult:
    """FASTSIM force result in the same normalized convention as the C++ code."""

    tx: float
    ty: float
    accumulated_tx: float
    accumulated_ty: float


def fastsim_forces(inputs: FastSimInputs, *, dy: float = 0.4, tolerance: float = 0.09) -> FastSimResult:
    """Compute FASTSIM tangential forces for one elliptical contact patch.

    This is a direct Python port of
    ``criogenox/C_Cpp-version_FastSim_Algo_Railway``. The returned ``tx`` and
    ``ty`` match the original C++ ``Fastsim::T`` values:
    ``[2 * -Tx / pi, 2 * Ty / pi]``.
    """

    return Fastsim(inputs).v1(dy=dy, tolerance=tolerance)


class Fastsim:
    """Stateful FASTSIM solver mirroring the original C++ class shape."""

    def __init__(self, inputs: FastSimInputs) -> None:
        _validate_inputs(inputs)
        self.inputs = inputs
        self.accumulated_tx = 0.0
        self.accumulated_ty = 0.0
        self.t: tuple[float, float] | None = None

    def v1(self, dy: float, tolerance: float) -> FastSimResult:
        """Run the original ``Fastsim::v1`` algorithm."""

        if dy <= 0.0:
            raise ValueError("dy must be positive")
        if tolerance <= 0.0:
            raise ValueError("tolerance must be positive")

        s = 1.0
        while s > -2.0:
            if abs(self.inputs.ux) > abs(self.inputs.fx) or abs(self.inputs.uy) > abs(self.inputs.fy):
                control = False
                dy = 2.0 / self.inputs.my
                ymi = -1.0
                s = -1.0
            else:
                control = True
                if self.inputs.fx == 0.0:
                    raise ZeroDivisionError("fx must be non-zero in the regular FASTSIM branch")
                ux_fx = self.inputs.ux / self.inputs.fx
                dy = (1.0 - (ux_fx * s)) / (floor((1.0 - (ux_fx * s)) * self.inputs.my / 2.0) + 1.0)
                ymi = (ux_fx * s) + dy

            nk = 1
            y = (1.0 + dy / 2.0) * s
            while nk != 0:
                y -= dy * s
                if y * s < ymi and not control:
                    nk = 0
                elif y * s < ymi:
                    if tolerance < (dy / 2.0):
                        dy /= 2.0
                        y += (dy / 2.0) * s
                        self._sr_v1(dy, y)
                        nk = 1
                    else:
                        self._sr_v1(dy, y)
                        nk = 0
                else:
                    self._sr_v1(dy, y)
            s -= 2.0

        tx = 2.0 * -self.accumulated_tx / pi
        ty = 2.0 * self.accumulated_ty / pi
        self.t = (tx, ty)
        return FastSimResult(tx=tx, ty=ty, accumulated_tx=self.accumulated_tx, accumulated_ty=self.accumulated_ty)

    def _sr_v1(self, dy: float, y: float) -> None:
        px = 0.0
        py = 0.0
        x0 = sqrt(1.0 - y**2)
        dx = 2.0 * x0 / self.inputs.mx
        area = dx * dy
        boundary = x0
        x = x0 - dx / 2.0
        sx = self.inputs.ux - y * self.inputs.fx

        while -(x + boundary) < 0.0:
            sy = self.inputs.uy + self.inputs.fy * (x0 + x) / 2.0
            px = _pressure(px, sx, x0, x)
            py = _pressure(py, sy, x0, x)

            denominator = 1.0 - y**2 - x**2
            if denominator <= 0.0:
                raise ZeroDivisionError("FASTSIM pressure denominator became non-positive")
            pressure_ratio = sqrt(px**2 + py**2) / denominator
            if pressure_ratio > 1.0:
                px /= pressure_ratio
                py /= pressure_ratio

            self.accumulated_tx = _force(self.accumulated_tx, area, px)
            self.accumulated_ty = _force(self.accumulated_ty, area, py)
            x0 = x
            x -= dx


def _pressure(previous: float, slope: float, x0: float, x: float) -> float:
    return previous - slope * (x0 - x)


def _force(previous: float, area: float, pressure: float) -> float:
    return previous + area * pressure


def _validate_inputs(inputs: FastSimInputs) -> None:
    if inputs.mx <= 0.0 or inputs.my <= 0.0:
        raise ValueError("mx and my must be positive")
