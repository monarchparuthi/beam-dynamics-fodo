"""Twiss (Courant-Snyder) parameters: periodic solution and propagation (Stage 4).

Conventions
-----------
For a stable 2x2 one-period matrix with cos(mu) = Tr(M)/2,

    M = I cos(mu) + [[alpha, beta], [-gamma, -alpha]] sin(mu)

so  beta = M12 / sin(mu),  alpha = (M11 - M22) / (2 sin(mu)),
gamma = -M21 / sin(mu) = (1 + alpha^2)/beta.

The beam (sigma) matrix of an ellipse with rms emittance eps is
Sigma = eps [[beta, -alpha], [-alpha, gamma]] and transforms as
Sigma_out = M Sigma_in M^T. Twiss parameters are propagated element by element
with exactly this rule; the betatron phase advance through an element of map M
is  dpsi = atan2(M12, beta0 M11 - alpha0 M12).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .lattice import Lattice
from .transfer_matrices import phase_advance


@dataclass(frozen=True)
class Twiss:
    beta: float
    alpha: float

    @property
    def gamma(self) -> float:
        return (1.0 + self.alpha**2) / self.beta

    def invariant_residual(self) -> float:
        """beta*gamma - alpha^2 - 1 (zero by construction; kept for validation)."""
        return self.beta * self.gamma - self.alpha**2 - 1.0

    def sigma(self, emittance: float) -> np.ndarray:
        return emittance * np.array([[self.beta, -self.alpha], [-self.alpha, self.gamma]])

    def courant_snyder(self, u, up) -> np.ndarray:
        """Single-particle invariant  J = gamma u^2 + 2 alpha u u' + beta u'^2  (= 2 x action)."""
        return self.gamma * u * u + 2.0 * self.alpha * u * up + self.beta * up * up


def periodic_twiss(M: np.ndarray) -> Twiss:
    """Matched (periodic) Twiss parameters at the start of a period with map M."""
    mu = phase_advance(M)
    if not np.isfinite(mu):
        raise ValueError(f"unstable period: |Tr M| = {abs(np.trace(M)):.6f} >= 2, no periodic solution")
    s = np.sin(mu)
    beta = M[0, 1] / s
    alpha = (M[0, 0] - M[1, 1]) / (2.0 * s)
    return Twiss(beta=float(beta), alpha=float(alpha))


def twiss_from_sigma(S: np.ndarray) -> tuple[Twiss, float]:
    """Return (Twiss, rms emittance) of a 2x2 beam matrix."""
    eps = float(np.sqrt(np.linalg.det(S)))
    return Twiss(beta=float(S[0, 0] / eps), alpha=float(-S[0, 1] / eps)), eps


def twiss_transfer_matrix(M: np.ndarray) -> np.ndarray:
    """3x3 map of (beta, alpha, gamma), equivalent to Sigma -> M Sigma M^T."""
    C, S = M[0, 0], M[0, 1]
    Cp, Sp = M[1, 0], M[1, 1]
    return np.array(
        [
            [C * C, -2 * C * S, S * S],
            [-C * Cp, C * Sp + S * Cp, -S * Sp],
            [Cp * Cp, -2 * Cp * Sp, Sp * Sp],
        ]
    )


def propagate_twiss(
    lattice: Lattice,
    twiss0_x: Twiss,
    twiss0_y: Twiss,
    *,
    slices_per_element: int = 20,
) -> pd.DataFrame:
    """Propagate Twiss parameters and phase advance through the lattice.

    Returns a DataFrame with columns s, beta_x, alpha_x, gamma_x, mu_x, beta_y,
    alpha_y, gamma_y, mu_y, K_x, K_y, element. Phases mu are cumulative (rad).
    """
    rows = []
    state = {
        "x": [twiss0_x.beta, twiss0_x.alpha, 0.0],
        "y": [twiss0_y.beta, twiss0_y.alpha, 0.0],
    }

    def record(s, name, Kx, Ky):
        bx, ax, mx = state["x"]
        by, ay, my = state["y"]
        rows.append(
            dict(
                s=s,
                beta_x=bx,
                alpha_x=ax,
                gamma_x=(1 + ax * ax) / bx,
                mu_x=mx,
                beta_y=by,
                alpha_y=ay,
                gamma_y=(1 + ay * ay) / by,
                mu_y=my,
                K_x=Kx,
                K_y=Ky,
                element=name,
            )
        )

    first = lattice.elements[0]
    record(0.0, first.name, first.K_x, first.K_y)
    s = 0.0
    for e in lattice.elements:
        n = max(int(slices_per_element), 1)
        sl = e.sliced(n)[0]
        maps = {"x": sl.matrix_x(), "y": sl.matrix_y()}
        for _ in range(n):
            for p in ("x", "y"):
                b0, a0, mu = state[p]
                M = maps[p]
                S0 = np.array([[b0, -a0], [-a0, (1 + a0 * a0) / b0]])
                S1 = M @ S0 @ M.T
                dpsi = np.arctan2(M[0, 1], b0 * M[0, 0] - a0 * M[0, 1])
                state[p] = [S1[0, 0], -S1[0, 1], mu + dpsi]
            s += sl.length
            record(s, e.name, e.K_x, e.K_y)
    return pd.DataFrame(rows)


def lattice_twiss(lattice: Lattice, *, slices_per_element: int = 20) -> pd.DataFrame:
    """Matched (periodic) Twiss functions of a periodic lattice, both planes."""
    tx = periodic_twiss(lattice.one_cell_matrix("x"))
    ty = periodic_twiss(lattice.one_cell_matrix("y"))
    return propagate_twiss(lattice, tx, ty, slices_per_element=slices_per_element)


def tunes(lattice: Lattice) -> tuple[float, float]:
    """Betatron tunes Q = (total phase advance)/(2 pi) = n_cells * mu_cell / (2 pi)."""
    n = lattice.n_periods
    mux = phase_advance(lattice.one_cell_matrix("x"))
    muy = phase_advance(lattice.one_cell_matrix("y"))
    return n * mux / (2 * np.pi), n * muy / (2 * np.pi)


def bmag(t0: Twiss, t1: Twiss) -> float:
    """Mismatch factor B_mag = (beta0 gamma1 - 2 alpha0 alpha1 + gamma0 beta1)/2 >= 1.

    B_mag = 1 for a matched beam; after full filamentation a mismatched beam's
    emittance grows by exactly this factor.
    """
    return 0.5 * (t0.beta * t1.gamma - 2 * t0.alpha * t1.alpha + t0.gamma * t1.beta)
