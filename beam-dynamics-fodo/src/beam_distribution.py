"""Particle distributions (Stage 5).

A matched Gaussian beam is X ~ N(0, Sigma) with
Sigma = blockdiag(eps_x [[beta_x, -alpha_x], [-alpha_x, gamma_x]],
                  eps_y [[beta_y, -alpha_y], [-alpha_y, gamma_y]]).

Sampling uses the Cholesky factor of Sigma. Optionally the finite-sample
covariance is corrected to equal Sigma exactly ("moment matching"), which
removes O(1/sqrt(N)) sampling noise from emittance and mismatch studies.
"""

from __future__ import annotations

import numpy as np

from .transfer_matrices import block_diag_4x4
from .twiss_parameters import Twiss


def sigma_matrix_4d(tw_x: Twiss, tw_y: Twiss, eps_x: float, eps_y: float) -> np.ndarray:
    return block_diag_4x4(tw_x.sigma(eps_x), tw_y.sigma(eps_y))


def gaussian_beam(
    n_particles: int,
    tw_x: Twiss,
    tw_y: Twiss,
    eps_x: float,
    eps_y: float,
    *,
    seed: int | None = 12345,
    exact_moments: bool = False,
    delta_rms: float = 0.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Sample N particles from N(0, Sigma).

    Returns (X, delta) with X of shape (4, N) and delta (N,) relative momentum
    deviations (None if delta_rms == 0). The momentum spread is uncorrelated
    with the transverse coordinates (no dispersion in a straight FODO channel).
    """
    rng = np.random.default_rng(seed)
    S = sigma_matrix_4d(tw_x, tw_y, eps_x, eps_y)
    Z = rng.standard_normal((4, n_particles))
    if exact_moments:
        Z -= Z.mean(axis=1, keepdims=True)
        C = Z @ Z.T / n_particles
        Z = np.linalg.solve(np.linalg.cholesky(C), Z)  # whiten exactly
    L = np.linalg.cholesky(S)
    X = L @ Z
    delta = rng.normal(0.0, delta_rms, n_particles) if delta_rms > 0 else None
    return X, delta


def single_particles(x0_list_m, xp0: float = 0.0, y0: float | None = None, yp0: float | None = None) -> np.ndarray:
    """Convenience constructor of an array of test particles (4, N).

    By default the vertical coordinates equal the horizontal ones so both planes
    are exercised with the same initial amplitudes.
    """
    x0 = np.asarray(x0_list_m, dtype=float)
    N = x0.size
    y = x0 if y0 is None else np.full(N, y0)
    yp = np.full(N, xp0) if yp0 is None else np.full(N, yp0)
    return np.vstack([x0, np.full(N, xp0), y, yp])
