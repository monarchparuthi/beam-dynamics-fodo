"""Emittance diagnostics.

eps_rms = sqrt(<x^2><x'^2> - <x x'>^2)  computed from *centred* second moments.
Under any linear symplectic map the beam matrix transforms as M S M^T, and
det(M S M^T) = det(S) because det M = 1: the rms emittance of a linear,
conservative, uncoupled system is an exact invariant (Liouville).
"""

from __future__ import annotations

import numpy as np


def rms_emittance(u: np.ndarray, up: np.ndarray) -> float:
    """Geometric rms emittance of a 1-D projection (centred moments)."""
    u = np.asarray(u, float) - np.mean(u)
    up = np.asarray(up, float) - np.mean(up)
    a = np.mean(u * u)
    b = np.mean(up * up)
    c = np.mean(u * up)
    return float(np.sqrt(max(a * b - c * c, 0.0)))


def beam_matrix(X: np.ndarray) -> np.ndarray:
    """Centred 4x4 second-moment matrix of particles X (4, N)."""
    D = X - X.mean(axis=1, keepdims=True)
    return D @ D.T / X.shape[1]


def emittances(X: np.ndarray) -> dict:
    """Horizontal, vertical and 4-D rms emittances of X (4, N)."""
    S = beam_matrix(X)
    ex = float(np.sqrt(np.linalg.det(S[:2, :2])))
    ey = float(np.sqrt(np.linalg.det(S[2:, 2:])))
    e4 = float(np.sqrt(np.sqrt(max(np.linalg.det(S), 0.0))))
    return {"eps_x": ex, "eps_y": ey, "eps_4d_root": e4}


def normalized_emittance(eps_geo: float, beta_gamma: float) -> float:
    """eps_n = beta*gamma * eps_geo (invariant under acceleration)."""
    return eps_geo * beta_gamma


def courant_snyder_amplitudes(u, up, beta: float, alpha: float) -> np.ndarray:
    """Per-particle action-like invariant J = gamma u^2 + 2 alpha u u' + beta u'^2."""
    gamma = (1 + alpha * alpha) / beta
    return gamma * u * u + 2 * alpha * u * up + beta * up * up


def fraction_inside_ellipse(u, up, beta: float, alpha: float, eps: float, n_sigma: float = 1.0) -> float:
    """Fraction of particles inside the n-sigma ellipse J <= n^2 eps.

    In normalised coordinates J/eps = r^2 ~ chi^2(2) for a Gaussian beam, so the
    expected fraction is 1 - exp(-n^2/2) (39.3 % for n = 1, 86.5 % for n = 2).
    """
    J = courant_snyder_amplitudes(u, up, beta, alpha)
    return float(np.mean(J <= eps * n_sigma**2))
