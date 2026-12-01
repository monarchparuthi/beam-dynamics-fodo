"""Particle tracking through a lattice (Stages 3 and 5).

Three independent solvers are provided, in increasing order of physical
fidelity and computational cost:

1. ``track_matrix``   - linear transfer-matrix tracking  X_{n+1} = M_n X_n
                        (exact solution of the linearised, paraxial equations).
2. ``track_hill_ode`` - direct numerical integration of Hill's equations
                        x'' + K_x(s) x = 0, y'' + K_y(s) y = 0 with SciPy's
                        adaptive 8th-order Dormand-Prince integrator (DOP853).
                        Same physics as (1), entirely different numerics.
3. ``track_lorentz``  - numerical integration of the *exact* relativistic
                        Lorentz-force equation  dp/dt = q v x B  in the hard-edge
                        quadrupole field  B = G (y, x, 0), using s as the
                        independent variable. No paraxial or linear
                        approximation; tests the derivation k = qG/p0 itself.

Phase-space coordinates are (x, x', y, y') with x' = dx/ds in metres/radians.
Arrays of particles have shape (4, N).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from .beam import E_CHARGE, C_LIGHT, ReferenceParticle
from .elements import Quadrupole
from .lattice import Lattice
from .transfer_matrices import quad_matrix_vectorized


@dataclass
class TrackingResult:
    """Output of a tracking run.

    s     : (n_obs,) longitudinal positions of the observation points (m)
    X     : (n_obs, 4, N) particle coordinates, or None if not stored
    mean  : (n_obs, 4) beam centroid
    cov   : (n_obs, 4, 4) beam second-moment (covariance) matrix
    """

    s: np.ndarray
    X: np.ndarray | None
    mean: np.ndarray
    cov: np.ndarray

    @property
    def sigma_x(self) -> np.ndarray:
        return np.sqrt(self.cov[:, 0, 0])

    @property
    def sigma_y(self) -> np.ndarray:
        return np.sqrt(self.cov[:, 2, 2])

    @property
    def sigma_xp(self) -> np.ndarray:
        return np.sqrt(self.cov[:, 1, 1])

    @property
    def sigma_yp(self) -> np.ndarray:
        return np.sqrt(self.cov[:, 3, 3])

    def emittance(self, plane: str = "x") -> np.ndarray:
        i = 0 if plane == "x" else 2
        C = self.cov[:, i : i + 2, i : i + 2]
        return np.sqrt(np.clip(np.linalg.det(C), 0, None))


def _as_particles(X0) -> np.ndarray:
    X = np.array(X0, dtype=float)
    if X.ndim == 1:
        X = X.reshape(4, 1)
    if X.shape[0] != 4:
        raise ValueError("particle array must have shape (4, N) = (x, x', y, y')")
    return X


def _moments(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = X.mean(axis=1)
    if X.shape[1] > 1:
        D = X - mean[:, None]
        cov = D @ D.T / X.shape[1]
    else:
        cov = np.zeros((4, 4))
    return mean, cov


# ---------------------------------------------------------------------------
# 1. Transfer-matrix tracking
# ---------------------------------------------------------------------------
def track_matrix(
    lattice: Lattice,
    X0,
    *,
    slices_per_element: int = 1,
    delta: np.ndarray | float | None = None,
    store_particles: bool = True,
) -> TrackingResult:
    """Track particles element by element with X_{n+1} = M_n X_n.

    Parameters
    ----------
    lattice : Lattice
    X0 : (4,) or (4, N) initial coordinates (x, x', y, y').
    slices_per_element : observation points per element (the map of each slice
        is exact, so slicing changes only the output resolution, not accuracy).
    delta : optional relative momentum deviation(s) dp/p0 per particle. Off-
        momentum particles see K/(1+delta) in every quadrupole (linear
        chromatic effect); drifts are unaffected.
    store_particles : keep full coordinates (memory ~ 32 bytes x N x n_obs).
    """
    X = _as_particles(X0).copy()
    N = X.shape[1]
    if delta is not None:
        delta = np.broadcast_to(np.asarray(delta, dtype=float), (N,))
        chroma = 1.0 / (1.0 + delta)

    s_list = [0.0]
    m, c = _moments(X)
    means, covs = [m], [c]
    Xs = [X.copy()] if store_particles else None

    s = 0.0
    for e in lattice.elements:
        n = max(int(slices_per_element), 1)
        ds = e.length / n
        if delta is None or not isinstance(e, Quadrupole):
            Mx = e.sliced(n)[0].matrix_x()
            My = e.sliced(n)[0].matrix_y()
            for _ in range(n):
                X[0:2] = Mx @ X[0:2]
                X[2:4] = My @ X[2:4]
                s += ds
                s_list.append(s)
                m, c = _moments(X)
                means.append(m)
                covs.append(c)
                if store_particles:
                    Xs.append(X.copy())
        else:
            Mx = quad_matrix_vectorized(e.K_x * chroma, ds)
            My = quad_matrix_vectorized(e.K_y * chroma, ds)
            for _ in range(n):
                x, xp, y, yp = X
                X = np.array(
                    [
                        Mx[0, 0] * x + Mx[0, 1] * xp,
                        Mx[1, 0] * x + Mx[1, 1] * xp,
                        My[0, 0] * y + My[0, 1] * yp,
                        My[1, 0] * y + My[1, 1] * yp,
                    ]
                )
                s += ds
                s_list.append(s)
                m, c = _moments(X)
                means.append(m)
                covs.append(c)
                if store_particles:
                    Xs.append(X.copy())

    return TrackingResult(
        s=np.array(s_list),
        X=np.array(Xs) if store_particles else None,
        mean=np.array(means),
        cov=np.array(covs),
    )


def track_periodic_map(M: np.ndarray, X0, n_turns: int) -> np.ndarray:
    """Apply a one-period map n_turns times; returns (n_turns+1, dim, N) Poincare section."""
    X = _as_particles(X0) if M.shape[0] == 4 else np.atleast_2d(np.array(X0, dtype=float))
    if X.shape[0] != M.shape[0]:
        X = X.reshape(M.shape[0], -1)
    out = [X.copy()]
    for _ in range(n_turns):
        X = M @ X
        out.append(X.copy())
    return np.array(out)


# ---------------------------------------------------------------------------
# 2. Numerical integration of Hill's equation
# ---------------------------------------------------------------------------
def track_hill_ode(
    lattice: Lattice,
    X0,
    *,
    points_per_element: int = 1,
    rtol: float = 1e-11,
    atol: float = 1e-15,
    method: str = "DOP853",
    delta: np.ndarray | float | None = None,
) -> TrackingResult:
    """Integrate x'' = -K_x(s) x, y'' = -K_y(s) y numerically, element by element.

    K(s) is discontinuous at hard magnet edges, so each element is integrated
    as a separate initial-value problem and the state is handed over at the
    boundary (the same strategy used by production codes). The integrator does
    not use, or know about, the analytic transfer matrices.
    """
    X = _as_particles(X0).copy()
    N = X.shape[1]
    chroma = np.ones(N) if delta is None else 1.0 / (1.0 + np.broadcast_to(np.asarray(delta, float), (N,)))

    s_list = [0.0]
    m, c = _moments(X)
    means, covs, Xs = [m], [c], [X.copy()]

    s0 = 0.0
    for e in lattice.elements:
        Kx = e.K_x * chroma
        Ky = e.K_y * chroma

        def rhs(_s, u, Kx=Kx, Ky=Ky):
            x, xp, y, yp = u.reshape(4, N)
            return np.concatenate([xp, -Kx * x, yp, -Ky * y])

        n = max(int(points_per_element), 1)
        t_eval = s0 + e.length * np.arange(1, n + 1) / n
        sol = solve_ivp(rhs, (s0, s0 + e.length), X.ravel(), method=method, rtol=rtol, atol=atol, t_eval=t_eval)
        if not sol.success:  # pragma: no cover
            raise RuntimeError(sol.message)
        for j in range(n):
            Xj = sol.y[:, j].reshape(4, N)
            s_list.append(sol.t[j])
            m, c = _moments(Xj)
            means.append(m)
            covs.append(c)
            Xs.append(Xj.copy())
        X = sol.y[:, -1].reshape(4, N).copy()
        s0 += e.length

    return TrackingResult(np.array(s_list), np.array(Xs), np.array(means), np.array(covs))


# ---------------------------------------------------------------------------
# 3. Exact relativistic Lorentz-force integration
# ---------------------------------------------------------------------------
def track_lorentz(
    lattice: Lattice,
    particle: ReferenceParticle,
    X0,
    *,
    delta: np.ndarray | float = 0.0,
    points_per_element: int = 1,
    rtol: float = 1e-11,
    atol: float = 1e-16,
    method: str = "DOP853",
    return_momentum_error: bool = False,
):
    """Integrate dp/dt = q v x B exactly, using s as the independent variable.

    With v = p/(gamma m) and ds = v_z dt:

        dx/ds = p_x/p_z,   dy/ds = p_y/p_z,   dp/ds = q (p x B) / p_z .

    Momenta are scaled by the reference momentum p0. Inside a quadrupole the
    hard-edge field is B = G (y, x, 0) with G = k B*rho / sign(q); outside it is
    zero. Initial slopes x', y' are converted to momenta exactly:
    p_z = P / sqrt(1 + x'^2 + y'^2), p_x = x' p_z, p_y = y' p_z, P = (1+delta) p0.

    Returns a TrackingResult whose x', y' are the exact slopes p_x/p_z, p_y/p_z.
    Magnetic fields do no work, so |p| must be conserved: the maximum relative
    error is returned as a diagnostic if ``return_momentum_error``.
    """
    X = _as_particles(X0).copy()
    N = X.shape[1]
    P = (1.0 + np.broadcast_to(np.asarray(delta, float), (N,))).copy()
    x, xp, y, yp = X
    pz = P / np.sqrt(1.0 + xp**2 + yp**2)
    state = np.concatenate([x, y, xp * pz, yp * pz, pz])

    q = particle.charge_number * E_CHARGE
    p0_SI = particle.momentum_MeV_c * 1e6 * E_CHARGE / C_LIGHT  # kg m / s
    q_over_p0 = q / p0_SI  # (T m)^-1, signed

    def to_X(u):
        x_, y_, px_, py_, pz_ = u.reshape(5, N)
        return np.array([x_, px_ / pz_, y_, py_ / pz_])

    s_list = [0.0]
    m, c = _moments(X)
    means, covs, Xs = [m], [c], [X.copy()]
    max_dp = 0.0

    s0 = 0.0
    for e in lattice.elements:
        G = particle.gradient_from_k(e.k) if isinstance(e, Quadrupole) else 0.0
        # gradient_from_k uses |q|; restore the sign so that q*G = k*p0 for either species
        G = G * np.sign(particle.charge_number)

        def rhs(_s, u, G=G):
            x_, y_, px_, py_, pz_ = u.reshape(5, N)
            Bx, By = G * y_, G * x_  # Bz = 0
            inv = q_over_p0 / pz_
            # p x B with Bz = 0:  (py*0 - pz*By, pz*Bx - px*0, px*By - py*Bx)
            dpx = inv * (-pz_ * By)
            dpy = inv * (pz_ * Bx)
            dpz = inv * (px_ * By - py_ * Bx)
            return np.concatenate([px_ / pz_, py_ / pz_, dpx, dpy, dpz])

        n = max(int(points_per_element), 1)
        t_eval = s0 + e.length * np.arange(1, n + 1) / n
        sol = solve_ivp(rhs, (s0, s0 + e.length), state, method=method, rtol=rtol, atol=atol, t_eval=t_eval)
        if not sol.success:  # pragma: no cover
            raise RuntimeError(sol.message)
        for j in range(n):
            u = sol.y[:, j]
            Xj = to_X(u)
            s_list.append(sol.t[j])
            m, c = _moments(Xj)
            means.append(m)
            covs.append(c)
            Xs.append(Xj)
            _, _, px_, py_, pz_ = u.reshape(5, N)
            max_dp = max(max_dp, float(np.max(np.abs(np.sqrt(px_**2 + py_**2 + pz_**2) / P - 1.0))))
        state = sol.y[:, -1].copy()
        s0 += e.length

    res = TrackingResult(np.array(s_list), np.array(Xs), np.array(means), np.array(covs))
    return (res, max_dp) if return_momentum_error else res
