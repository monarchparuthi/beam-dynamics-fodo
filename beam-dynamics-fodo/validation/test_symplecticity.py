"""Symplecticity / Liouville checks (Stage 2, Stage 5)."""

import numpy as np
import pytest

from src.beam_distribution import gaussian_beam
from src.emittance import emittances
from src.lattice import FODOLattice, FODOParameters
from src.particle_tracking import track_matrix
from src.transfer_matrices import (
    defocusing_quad_matrix,
    drift_matrix,
    focusing_quad_matrix,
    symplectic_error,
)
from src.twiss_parameters import periodic_twiss


@pytest.mark.parametrize("k", [1e-3, 0.5, 1.2, 10.0, 50.0])
@pytest.mark.parametrize("L", [0.01, 0.2, 1.0])
def test_elements_symplectic(k, L):
    for M in (drift_matrix(L), focusing_quad_matrix(k, L), defocusing_quad_matrix(k, L)):
        assert abs(np.linalg.det(M) - 1) < 1e-11 * max(1, np.abs(M).max() ** 2)
        assert symplectic_error(M) < 1e-11 * max(1, np.abs(M).max() ** 2)


def test_full_lattice_4x4_symplectic():
    lat = FODOLattice(n_cells=50)
    M4 = np.eye(4)
    for e in lat.elements:
        M4 = e.matrix_4x4() @ M4
    assert symplectic_error(M4) < 1e-12


def test_random_lattices_symplectic():
    rng = np.random.default_rng(0)
    for _ in range(50):
        p = FODOParameters(
            n_cells=int(rng.integers(1, 30)),
            L_qf=rng.uniform(0.05, 0.5),
            L_qd=rng.uniform(0.05, 0.5),
            drift_1=rng.uniform(0.1, 2),
            drift_2=rng.uniform(0.1, 2),
            k_f=rng.uniform(0.1, 10),
            k_d=rng.uniform(0.1, 10),
        )
        M = FODOLattice(p).total_matrix("x")
        assert abs(np.linalg.det(M) - 1) < 1e-9 * max(1.0, np.abs(M).max() ** 2)


def test_rms_emittance_conserved_matched_beam():
    lat = FODOLattice()
    tx = periodic_twiss(lat.one_cell_matrix("x"))
    ty = periodic_twiss(lat.one_cell_matrix("y"))
    X, _ = gaussian_beam(10_000, tx, ty, 2e-6, 2e-6, seed=1)
    e0 = emittances(X)
    res = track_matrix(lat, X, slices_per_element=4, store_particles=False)
    for p in ("x", "y"):
        eps = res.emittance(p)
        assert np.max(np.abs(eps / e0[f"eps_{p}"] - 1)) < 1e-12


def test_rms_emittance_conserved_mismatched_beam():
    """Liouville: rms emittance is invariant even for a badly mismatched beam (linear optics)."""
    from src.twiss_parameters import Twiss

    lat = FODOLattice(n_cells=40)
    X, _ = gaussian_beam(5_000, Twiss(3.0, 1.5), Twiss(25.0, -2.0), 2e-6, 1e-6, seed=2)
    e0 = emittances(X)
    res = track_matrix(lat, X, store_particles=False)
    assert np.max(np.abs(res.emittance("x") / e0["eps_x"] - 1)) < 1e-11
    assert np.max(np.abs(res.emittance("y") / e0["eps_y"] - 1)) < 1e-11
