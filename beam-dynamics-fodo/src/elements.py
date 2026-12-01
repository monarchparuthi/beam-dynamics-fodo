"""Beamline elements: drifts and hard-edge quadrupoles.

Each element knows its length, its Hill's-equation coefficients (K_x, K_y) and
its 2x2 transfer matrices in both planes. Quadrupoles carry a *signed*
normalised strength ``k`` (m^-2): k > 0 focuses horizontally, k < 0 defocuses
horizontally. In both cases K_x = +k, K_y = -k (Maxwell: a quadrupole that
focuses in x defocuses in y).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .transfer_matrices import block_diag_4x4, drift_matrix, quad_matrix


@dataclass(frozen=True)
class Element:
    name: str
    length: float

    # Hill coefficients ----------------------------------------------------
    @property
    def K_x(self) -> float:  # pragma: no cover - overridden
        return 0.0

    @property
    def K_y(self) -> float:  # pragma: no cover - overridden
        return 0.0

    @property
    def kind(self) -> str:
        return "element"

    # Maps -----------------------------------------------------------------
    def matrix_x(self) -> np.ndarray:
        return quad_matrix(self.K_x, self.length)

    def matrix_y(self) -> np.ndarray:
        return quad_matrix(self.K_y, self.length)

    def matrix(self, plane: str = "x") -> np.ndarray:
        return self.matrix_x() if plane == "x" else self.matrix_y()

    def matrix_4x4(self) -> np.ndarray:
        return block_diag_4x4(self.matrix_x(), self.matrix_y())

    def sliced(self, n: int) -> list["Element"]:
        """Split into n identical sub-elements (for fine-grained optics plots)."""
        n = max(int(n), 1)
        return [replace(self, name=f"{self.name}[{i}]", length=self.length / n) for i in range(n)]


@dataclass(frozen=True)
class Drift(Element):
    """Field-free region of length L."""

    @property
    def K_x(self) -> float:
        return 0.0

    @property
    def K_y(self) -> float:
        return 0.0

    @property
    def kind(self) -> str:
        return "drift"

    def matrix_x(self) -> np.ndarray:
        return drift_matrix(self.length)

    def matrix_y(self) -> np.ndarray:
        return drift_matrix(self.length)


@dataclass(frozen=True)
class Quadrupole(Element):
    """Hard-edge thick quadrupole with signed normalised strength k = qG/p0 (m^-2)."""

    k: float = 0.0

    @property
    def K_x(self) -> float:
        return self.k

    @property
    def K_y(self) -> float:
        return -self.k

    @property
    def kind(self) -> str:
        return "QF" if self.k > 0 else ("QD" if self.k < 0 else "quad0")

    @property
    def integrated_strength(self) -> float:
        """k L (m^-1); the thin-lens focal length is f = 1/(k L)."""
        return self.k * self.length

    @property
    def thin_lens_focal_length(self) -> float:
        return np.inf if self.k == 0 else 1.0 / (self.k * self.length)

    def gradient(self, rigidity_Tm: float, charge_sign: int = +1) -> float:
        """Physical field gradient G = k * B*rho / sign(q)  (T/m)."""
        return self.k * rigidity_Tm / charge_sign

    def scaled(self, factor: float) -> "Quadrupole":
        """Same magnet seen by an off-momentum particle: k -> k * factor."""
        return replace(self, k=self.k * factor)
