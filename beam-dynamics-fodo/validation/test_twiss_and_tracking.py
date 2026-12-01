"""Twiss propagation and cross-validation of the three tracking solvers (Stages 3-5)."""

import numpy as np
import pytest

from src.beam import ReferenceParticle
from src.beam_distribution import gaussian_beam, single_particles
from src.emittance import fraction_inside_ellipse
from src.lattice import FODOLattice, FODOParameters
from src.particle_tracking import track_hill_ode, track_lorentz, track_matrix, track_periodic_map
from src.twiss_parameters import Twiss, bmag, lattice_twiss, periodic_twiss, propagate_twiss, tunes, twiss_from_sigma


@pytest.fixture(scope="module")
def lat():
    return FODOLattice()


def test_twiss_identity_everywhere(lat):
    tw = lattice_twiss(lat)
    resid = tw.beta_x * tw.gamma_x - tw.alpha_x**2 - 1
    assert np.max(np.abs(resid)) < 1e-12


def test_twiss_periodic(lat):
    """After each full cell the matched Twiss parameters return to their start values."""
    tw = lattice_twiss(lat, slices_per_element=10)
    per = 4 * 10
    ends = tw.iloc[::per]
    assert np.allclose(ends.beta_x, ends.beta_x.iloc[0], rtol=1e-12)
    assert np.allclose(ends.alpha_y, ends.alpha_y.iloc[0], atol=1e-12)


def test_phase_advance_and_tune(lat):
    tw = lattice_twiss(lat, slices_per_element=10)
    Qx, Qy = tunes(lat)
    assert np.isclose(tw.mu_x.iloc[-1] / (2 * np.pi), Qx, rtol=1e-12)
    assert np.isclose(tw.mu_y.iloc[-1] / (2 * np.pi), Qy, rtol=1e-12)


def test_slicing_does_not_change_optics(lat):
    t0x = periodic_twiss(lat.one_cell_matrix("x"))
    t0y = periodic_twiss(lat.one_cell_matrix("y"))
    a = propagate_twiss(lat, t0x, t0y, slices_per_element=1)
    b = propagate_twiss(lat, t0x, t0y, slices_per_element=17).iloc[::17]
    np.testing.assert_allclose(a.beta_x.values, b.beta_x.values, rtol=1e-12)
    np.testing.assert_allclose(a.mu_y.values, b.mu_y.values, rtol=1e-12)


def test_symmetric_cell_has_alpha_zero_at_quad_centre():
    lat = FODOLattice(symmetric=True)
    t = periodic_twiss(lat.one_cell_matrix("x"))
    assert abs(t.alpha) < 1e-13
    # and beta at QF centre equals the max of the non-symmetric lattice's beta_x
    tw = lattice_twiss(FODOLattice(), slices_per_element=200)
    assert np.isclose(t.beta, tw.beta_x.max(), rtol=1e-5)


def test_sigma_propagation_matches_ensemble(lat):
    """Sigma_out = M Sigma M^T equals the sample covariance of tracked particles."""
    tx = periodic_twiss(lat.one_cell_matrix("x"))
    ty = periodic_twiss(lat.one_cell_matrix("y"))
    eps = 2e-6
    X, _ = gaussian_beam(20_000, tx, ty, eps, eps, seed=3, exact_moments=True)
    res = track_matrix(lat, X, slices_per_element=5, store_particles=False)
    tw = lattice_twiss(lat, slices_per_element=5)
    np.testing.assert_allclose(res.sigma_x**2, eps * tw.beta_x.values, rtol=1e-10)
    np.testing.assert_allclose(res.sigma_y**2, eps * tw.beta_y.values, rtol=1e-10)


def test_matched_gaussian_statistics(lat):
    tx = periodic_twiss(lat.one_cell_matrix("x"))
    ty = periodic_twiss(lat.one_cell_matrix("y"))
    X, _ = gaussian_beam(200_000, tx, ty, 2e-6, 2e-6, seed=4)
    S = np.cov(X, bias=True)
    t, eps = twiss_from_sigma(S[:2, :2])
    assert abs(eps / 2e-6 - 1) < 0.01 and abs(t.beta / tx.beta - 1) < 0.01
    f1 = fraction_inside_ellipse(X[0], X[1], tx.beta, tx.alpha, 2e-6, 1.0)
    assert abs(f1 - (1 - np.exp(-0.5))) < 0.005


def test_courant_snyder_invariant(lat):
    """Single-particle invariant J is constant cell-to-cell (Poincare section)."""
    M = lat.one_cell_matrix("x")
    t = periodic_twiss(M)
    pts = track_periodic_map(M, np.array([[1e-3], [0.2e-3]]), 500)[:, :, 0]
    J = t.courant_snyder(pts[:, 0], pts[:, 1])
    assert np.max(np.abs(J / J[0] - 1)) < 1e-11


def test_matrix_vs_hill_ode(lat):
    X0 = single_particles([0.1e-3, 0.5e-3, 1e-3, 2e-3], xp0=0.1e-3)
    a = track_matrix(lat, X0, slices_per_element=4)
    b = track_hill_ode(lat, X0, points_per_element=4, rtol=1e-12, atol=1e-16)
    scale = np.abs(a.X).max(axis=(0, 2))
    err = np.abs(a.X - b.X).max(axis=(0, 2)) / scale
    assert np.all(err < 1e-9)


def test_matrix_vs_exact_lorentz_small_amplitude(lat):
    """Exact relativistic Lorentz-force integration agrees with linear optics to O(amplitude^2)."""
    ref = ReferenceParticle(100.0, "proton")
    X0 = single_particles([1e-6], xp0=1e-7)
    a = track_matrix(lat, X0)
    b, dp = track_lorentz(lat, ref, X0, return_momentum_error=True)
    assert dp < 1e-10  # |p| conserved: magnetic fields do no work
    rel = np.abs(a.X[-1, :, 0] - b.X[-1, :, 0]) / np.abs(a.X[:, :, 0]).max(axis=0)
    assert np.all(rel < 1e-6)


def test_nonlinear_deviation_scales_as_amplitude_cubed(lat):
    """Lorentz minus linear deviation is a third-order (kinematic) effect: ratio ~ 1000 per decade."""
    ref = ReferenceParticle(100.0, "proton")
    devs = []
    for a0 in (1e-3, 1e-2):
        X0 = single_particles([a0], xp0=0.0)
        lin = track_matrix(lat, X0).X[-1, 0, 0]
        ex = track_lorentz(lat, ref, X0, rtol=1e-12, atol=1e-18).X[-1, 0, 0]
        devs.append(abs(ex - lin))
    slope = np.log10(devs[1] / devs[0])
    assert 2.7 < slope < 3.3


def test_lorentz_electron_same_optics(lat):
    """Charge sign is handled through G = k B rho / sign(q): electrons see the same optics for the same k."""
    X0 = single_particles([1e-6], xp0=0.0)
    a = track_lorentz(lat, ReferenceParticle(100.0, "proton"), X0).X[-1, :, 0]
    b = track_lorentz(lat, ReferenceParticle(100.0, "electron"), X0).X[-1, :, 0]
    np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-15)


def test_bmag():
    t = Twiss(5.0, 0.3)
    assert np.isclose(bmag(t, t), 1.0)
    assert bmag(t, Twiss(10.0, 0.3)) > 1.0


def test_kinematics():
    ref = ReferenceParticle(100.0, "proton")
    assert np.isclose(ref.momentum_MeV_c, 444.583, atol=1e-3)
    assert np.isclose(ref.rigidity_Tm, 1.48296, atol=1e-4)
    assert np.isclose(ref.beta, ref.momentum_MeV_c / ref.total_energy_MeV)
    assert np.isclose(ref.k_from_gradient(ref.gradient_from_k(1.2)), 1.2)


def test_chromatic_tracking_on_momentum_equals_linear(lat):
    X0 = single_particles([1e-3], xp0=0.0)
    a = track_matrix(lat, X0).X
    b = track_matrix(lat, X0, delta=np.zeros(1)).X
    np.testing.assert_allclose(a, b, atol=1e-18)


def test_chromatic_matches_scaled_lattice():
    p = FODOParameters()
    d = 0.01
    X0 = single_particles([1e-3], xp0=0.0)
    a = track_matrix(FODOLattice(p), X0, delta=np.array([d])).X[-1]
    b = track_matrix(FODOLattice(p.__class__(k_f=p.k_f / (1 + d), k_d=p.k_d / (1 + d))), X0).X[-1]
    np.testing.assert_allclose(a, b, rtol=1e-12)


@pytest.mark.parametrize("k", [1.2, 6.0, 11.2])
def test_chromaticity_exact_vs_perturbative(k):
    """d(mu)/d(delta) from exact matrices equals -(1/4pi) * int beta K ds (first-order perturbation theory)."""
    from src.analysis import chromaticity

    c = chromaticity(FODOParameters(k_f=k, k_d=k))
    assert np.isclose(c["xi_x_exact"], c["xi_x_perturbative"], rtol=1e-5)
    assert np.isclose(c["xi_y_exact"], c["xi_y_perturbative"], rtol=1e-5)
