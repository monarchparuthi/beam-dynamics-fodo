"""Analytic checks of the transfer matrices and the FODO cell map (Stage 2)."""

import numpy as np
import pytest

from src.analysis import thin_lens_trace
from src.elements import Quadrupole
from src.lattice import FODOLattice, FODOParameters
from src.transfer_matrices import (
    chain,
    defocusing_quad_matrix,
    drift_matrix,
    focusing_quad_matrix,
    phase_advance,
    quad_matrix,
    thin_lens_fodo_beta,
    thin_lens_fodo_phase_advance,
    thin_lens_matrix,
)
from src.twiss_parameters import lattice_twiss, periodic_twiss

TOL = 1e-13


def test_drift_composition():
    """Drift(L1) followed by Drift(L2) == Drift(L1 + L2)."""
    for L1, L2 in [(0.3, 0.7), (1e-6, 5.0), (2.5, 2.5)]:
        np.testing.assert_allclose(drift_matrix(L2) @ drift_matrix(L1), drift_matrix(L1 + L2), atol=TOL)


@pytest.mark.parametrize("k", [0.1, 1.2, 7.0])
def test_quad_composition(k):
    """Two halves of a quad compose to the whole quad (exact group property)."""
    for f in (focusing_quad_matrix, defocusing_quad_matrix):
        np.testing.assert_allclose(f(k, 0.07) @ f(k, 0.13), f(k, 0.20), atol=TOL)


def test_zero_strength_limit_is_drift():
    for k in (1e-6, 1e-8):
        np.testing.assert_allclose(focusing_quad_matrix(k, 0.4), drift_matrix(0.4), atol=1e-6)
        np.testing.assert_allclose(defocusing_quad_matrix(k, 0.4), drift_matrix(0.4), atol=1e-6)
    np.testing.assert_allclose(quad_matrix(0.0, 0.4), drift_matrix(0.4), atol=0)


def test_quad_matrix_solves_hill_equation():
    """Columns of M(s) are the cosine- and sine-like solutions: C'' + K C = 0, C(0)=1, C'(0)=0 ..."""
    for K in (1.2, -1.2):
        L, h = 0.37, 1e-4
        Mm, M0, Mp = quad_matrix(K, L - h), quad_matrix(K, L), quad_matrix(K, L + h)
        second = (Mp[0] - 2 * M0[0] + Mm[0]) / h**2
        np.testing.assert_allclose(second, -K * M0[0], rtol=1e-5)
        first = (Mp[0] - Mm[0]) / (2 * h)
        np.testing.assert_allclose(first, M0[1], rtol=1e-7)
    np.testing.assert_allclose(quad_matrix(1.2, 0.0), np.eye(2), atol=0)


@pytest.mark.parametrize("k", [0.5, 1.2, 4.0])
def test_thin_lens_limit(k):
    """L -> 0 at fixed integrated strength kL approaches a thin lens f = 1/(kL).

    Comparing with a thin lens between two half drifts, the leading deviation is
    in M21:  -sqrt(k) sin(sqrt(k) L) = -kL (1 - kL^2/6 + ...), i.e. an error of
    (kL)^2 L / 6 -> first-order convergence with a known coefficient.
    """
    kl = k * 0.2
    for L in (0.1, 0.01, 0.001):
        M = focusing_quad_matrix(kl / L, L)
        T = drift_matrix(L / 2) @ thin_lens_matrix(1 / kl) @ drift_matrix(L / 2)
        err = np.max(np.abs(M - T))
        assert np.isclose(err, kl**2 * L / 6, rtol=0.05)


def test_planes_are_mirror_images():
    """A horizontally focusing quad is vertically defocusing with the same |k|."""
    q = Quadrupole("q", 0.2, 1.2)
    np.testing.assert_allclose(q.matrix_x(), focusing_quad_matrix(1.2, 0.2), atol=0)
    np.testing.assert_allclose(q.matrix_y(), defocusing_quad_matrix(1.2, 0.2), atol=0)


def test_cell_order_matters():
    """M_cell = M_O2 M_QD M_O1 M_QF; the reverse product is a different matrix."""
    lat = FODOLattice(n_cells=1)
    QF = focusing_quad_matrix(1.2, 0.2)
    QD = defocusing_quad_matrix(1.2, 0.2)
    D = drift_matrix(0.5)
    M = D @ QD @ D @ QF
    np.testing.assert_allclose(lat.one_cell_matrix("x"), M, atol=TOL)
    assert np.max(np.abs(QF @ D @ QD @ D - M)) > 1e-3
    # ... but the trace (and hence mu) is invariant under cyclic permutation
    assert np.isclose(np.trace(QF @ D @ QD @ D), np.trace(M))


def test_baseline_is_stable_both_planes():
    lat = FODOLattice()
    st = lat.stability()
    assert st["stable_x"] and st["stable_y"]
    assert abs(st["det_x"] - 1) < 1e-14 and abs(st["det_y"] - 1) < 1e-14


def test_thin_lens_fodo_analytics():
    """Thick-lens results converge to sin(mu/2) = L/4f and beta_max/min formulas."""
    f, Lc = 4.0, 2.0
    mu_th = thin_lens_fodo_phase_advance(f, Lc)
    bmax_th, bmin_th = thin_lens_fodo_beta(f, Lc)
    Lq = 1e-4
    p = FODOParameters(n_cells=1, L_qf=Lq, L_qd=Lq, drift_1=Lc / 2 - Lq, drift_2=Lc / 2 - Lq, k_f=1 / (f * Lq), k_d=1 / (f * Lq))
    lat = FODOLattice(p, symmetric=True)
    # residual thick-lens corrections are O(L_q / f) ~ 2.5e-5
    assert abs(phase_advance(lat.one_cell_matrix("x")) - mu_th) / mu_th < 1e-4
    tw = lattice_twiss(lat, slices_per_element=4)
    assert abs(tw.beta_x.iloc[0] - bmax_th) / bmax_th < 1e-4
    assert abs(tw.beta_y.iloc[0] - bmin_th) / bmin_th < 1e-4


def test_thin_lens_trace_formula():
    for (ff, fd, d1, d2) in [(3.0, 3.0, 1.0, 1.0), (2.0, 5.0, 0.4, 1.7)]:
        M = drift_matrix(d2) @ thin_lens_matrix(-fd) @ drift_matrix(d1) @ thin_lens_matrix(ff)
        assert np.isclose(np.trace(M), thin_lens_trace(ff, fd, d1, d2), atol=1e-14)


def test_unstable_configuration_detected():
    p = FODOParameters(k_f=30.0, k_d=30.0)
    lat = FODOLattice(p)
    assert not lat.stability()["stable_x"]
    with pytest.raises(ValueError):
        periodic_twiss(lat.one_cell_matrix("x"))


def test_one_cell_map_reconstructs_from_twiss():
    """M = I cos mu + J_twiss sin mu with the periodic Twiss parameters."""
    M = FODOLattice().one_cell_matrix("x")
    t = periodic_twiss(M)
    mu = phase_advance(M)
    Jt = np.array([[t.alpha, t.beta], [-t.gamma, -t.alpha]])
    np.testing.assert_allclose(np.eye(2) * np.cos(mu) + Jt * np.sin(mu), M, atol=1e-13)


def test_chain_is_beam_order():
    A, B = drift_matrix(1.0), focusing_quad_matrix(1.0, 0.3)
    np.testing.assert_allclose(chain([A, B]), B @ A)
