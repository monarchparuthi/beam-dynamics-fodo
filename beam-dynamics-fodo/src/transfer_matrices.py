"""Linear transfer matrices for transverse beam optics.

Every function here implements an analytic solution of Hill's equation

    u''(s) + K u(s) = 0 ,      u in {x, y},

over a region of constant K and length L, written as a 2x2 map acting on the
phase-space vector (u, u').

* K = 0          : drift                       (straight line)
* K > 0          : focusing quadrupole         (harmonic oscillator)
* K < 0          : defocusing quadrupole       (hyperbolic solution)

All matrices are exactly symplectic (det M = 1 for 2x2, M^T J M = J in 4x4) up
to floating-point round-off; this is checked in ``validation/``.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

# 2x2 symplectic form
J2 = np.array([[0.0, 1.0], [-1.0, 0.0]])


# ---------------------------------------------------------------------------
# Elementary 2x2 matrices (functions requested in the project brief, Stage 2)
# ---------------------------------------------------------------------------
def drift_matrix(L: float) -> np.ndarray:
    """Drift of length L:  [[1, L], [0, 1]]."""
    return np.array([[1.0, L], [0.0, 1.0]])


def focusing_quad_matrix(k: float, L: float) -> np.ndarray:
    """Thick focusing quadrupole, strength k > 0 (m^-2), length L (m).

    [[cos(phi),          sin(phi)/sqrt(k)],
     [-sqrt(k) sin(phi), cos(phi)       ]],   phi = sqrt(k) L
    """
    if k <= 0:
        raise ValueError("focusing_quad_matrix expects k > 0; use quad_matrix for signed K")
    sk = np.sqrt(k)
    phi = sk * L
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, s / sk], [-sk * s, c]])


def defocusing_quad_matrix(k: float, L: float) -> np.ndarray:
    """Thick defocusing quadrupole, |k| > 0 (m^-2), length L (m).

    [[cosh(phi),         sinh(phi)/sqrt(k)],
     [sqrt(k) sinh(phi), cosh(phi)        ]],  phi = sqrt(k) L
    """
    if k <= 0:
        raise ValueError("defocusing_quad_matrix expects the magnitude |k| > 0")
    sk = np.sqrt(k)
    phi = sk * L
    ch, sh = np.cosh(phi), np.sinh(phi)
    return np.array([[ch, sh / sk], [sk * sh, ch]])


def quad_matrix(K: float, L: float, *, k_zero_tol: float = 1e-14) -> np.ndarray:
    """General region of constant *signed* K (Hill's-equation coefficient).

    Dispatches to the focusing / defocusing / drift solution. Used for both
    planes: a quadrupole with signed strength k has K_x = +k and K_y = -k.
    """
    if abs(K) < k_zero_tol:
        return drift_matrix(L)
    if K > 0:
        return focusing_quad_matrix(K, L)
    return defocusing_quad_matrix(-K, L)


def quad_matrix_vectorized(K: np.ndarray, L: float) -> np.ndarray:
    """Vectorised version of :func:`quad_matrix` for an array of K values.

    Returns an array of shape (2, 2, N). Used for chromatic tracking, where
    each particle sees K / (1 + delta).
    """
    K = np.asarray(K, dtype=float)
    out = np.empty((2, 2) + K.shape)
    sk = np.sqrt(np.abs(K))
    phi = sk * L
    foc = K > 1e-14
    defoc = K < -1e-14
    zero = ~(foc | defoc)
    # focusing
    c, s = np.cos(phi[foc]), np.sin(phi[foc])
    out[0, 0, foc], out[0, 1, foc] = c, s / sk[foc]
    out[1, 0, foc], out[1, 1, foc] = -sk[foc] * s, c
    # defocusing
    ch, sh = np.cosh(phi[defoc]), np.sinh(phi[defoc])
    out[0, 0, defoc], out[0, 1, defoc] = ch, sh / sk[defoc]
    out[1, 0, defoc], out[1, 1, defoc] = sk[defoc] * sh, ch
    # drift
    out[0, 0, zero], out[0, 1, zero] = 1.0, L
    out[1, 0, zero], out[1, 1, zero] = 0.0, 1.0
    return out


def thin_lens_matrix(f: float) -> np.ndarray:
    """Thin lens of focal length f (f > 0 focusing):  [[1, 0], [-1/f, 1]]."""
    return np.array([[1.0, 0.0], [-1.0 / f, 1.0]])


def block_diag_4x4(Mx: np.ndarray, My: np.ndarray) -> np.ndarray:
    """Uncoupled 4x4 map acting on (x, x', y, y')."""
    M = np.zeros((4, 4))
    M[:2, :2] = Mx
    M[2:, 2:] = My
    return M


# ---------------------------------------------------------------------------
# Products, stability, phase advance
# ---------------------------------------------------------------------------
def chain(matrices_in_beam_order: Iterable[np.ndarray]) -> np.ndarray:
    """Compose element maps given in the order the beam traverses them.

    For elements E1, E2, ..., En traversed in that order the total map is
    M = M_n ... M_2 M_1 (the first element acts first, so it sits rightmost).
    """
    M = None
    for Mi in matrices_in_beam_order:
        M = Mi.copy() if M is None else Mi @ M
    if M is None:
        raise ValueError("empty element sequence")
    return M


def cell_matrix(lattice, plane: str = "x") -> np.ndarray:
    """One-cell transfer matrix of a periodic lattice.

    For the FODO sequence QF -> O1 -> QD -> O2 this is
    M_cell = M_O2 M_QD M_O1 M_QF  (matrix multiplication is not commutative).
    """
    return lattice.one_cell_matrix(plane)


def symplectic_error(M: np.ndarray) -> float:
    """Frobenius norm of M^T J M - J  (0 for an exactly symplectic matrix)."""
    n = M.shape[0] // 2
    J = np.kron(np.eye(n), J2)
    return float(np.linalg.norm(M.T @ J @ M - J))


def is_symplectic(M: np.ndarray, tol: float = 1e-12) -> bool:
    return symplectic_error(M) < tol


def stability_parameter(M: np.ndarray) -> float:
    """Half-trace  Tr(M)/2 ; the periodic motion is stable iff |Tr M|/2 <= 1."""
    return 0.5 * float(np.trace(M))


def is_stable(M: np.ndarray) -> bool:
    """Strict linear stability |Tr M| < 2 (the marginal case |Tr|=2 is excluded)."""
    return abs(np.trace(M)) < 2.0


def phase_advance(M: np.ndarray) -> float:
    """Betatron phase advance per period mu in radians, in (0, pi) or (pi, 2pi).

    cos(mu) = Tr(M)/2. The branch is fixed by requiring beta = M12/sin(mu) > 0,
    i.e. sign(sin mu) = sign(M12). Returns NaN if the cell is unstable.
    """
    c = stability_parameter(M)
    if abs(c) >= 1.0:
        return float("nan")
    mu = np.arccos(c)  # in (0, pi)
    if M[0, 1] < 0:
        mu = 2.0 * np.pi - mu
    return float(mu)


def stability_report(M_x: np.ndarray, M_y: np.ndarray) -> dict:
    """Compact dictionary of trace, determinant, stability and phase advance."""
    out = {}
    for p, M in (("x", M_x), ("y", M_y)):
        mu = phase_advance(M)
        out[f"trace_{p}"] = float(np.trace(M))
        out[f"det_{p}"] = float(np.linalg.det(M))
        out[f"stable_{p}"] = bool(is_stable(M))
        out[f"mu_{p}_rad"] = mu
        out[f"mu_{p}_deg"] = float(np.degrees(mu))
    return out


def matrix_power_periodic(M: np.ndarray, n: int) -> np.ndarray:
    """M^n via repeated squaring (used for many-cell maps)."""
    return np.linalg.matrix_power(M, n)


def thin_lens_fodo_phase_advance(f: float, L_cell: float) -> float:
    """Analytic thin-lens FODO result  sin(mu/2) = L_cell / (4 f)  (equal |f|, symmetric drifts)."""
    x = L_cell / (4.0 * f)
    if abs(x) >= 1:
        return float("nan")
    return float(2.0 * np.arcsin(x))


def thin_lens_fodo_beta(f: float, L_cell: float) -> tuple[float, float]:
    """Analytic thin-lens FODO beta at the F and D lens centres.

    beta_max/min = L_cell (1 +/- sin(mu/2)) / sin(mu).
    """
    mu = thin_lens_fodo_phase_advance(f, L_cell)
    s2 = np.sin(mu / 2)
    return (L_cell * (1 + s2) / np.sin(mu), L_cell * (1 - s2) / np.sin(mu))


__all__: Sequence[str] = [
    "drift_matrix",
    "focusing_quad_matrix",
    "defocusing_quad_matrix",
    "quad_matrix",
    "quad_matrix_vectorized",
    "thin_lens_matrix",
    "block_diag_4x4",
    "chain",
    "cell_matrix",
    "symplectic_error",
    "is_symplectic",
    "stability_parameter",
    "is_stable",
    "phase_advance",
    "stability_report",
    "matrix_power_periodic",
    "thin_lens_fodo_phase_advance",
    "thin_lens_fodo_beta",
]
