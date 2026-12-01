"""Generate the four exploration notebooks (nbformat v4 JSON, no outputs).

Each notebook is also executed headlessly by ``tools/check_notebooks.py`` by
concatenating its code cells, so the notebooks are guaranteed to run.
"""

import json
from pathlib import Path

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"

SETUP = """import sys, numpy as np, pandas as pd, matplotlib.pyplot as plt
sys.path.insert(0, '..')
from src.plotting import set_style, draw_lattice, shade_quads, CX, CY, COLORS
set_style()"""


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)}


NOTEBOOKS = {
    "01_lattice_construction.ipynb": [
        md("""
# 01 · Lattice construction and the one-cell matrix
Stages 1–2 of the brief: build the FODO lattice, form $M_\\text{cell} = M_{O_2}M_{QD}M_{O_1}M_{QF}$,
check $\\det M = 1$ and the stability criterion $|\\mathrm{Tr}\\,M|<2$ in both planes.
"""),
        code(SETUP),
        code("""
from src import FODOLattice, FODOParameters, ReferenceParticle
from src.transfer_matrices import drift_matrix, focusing_quad_matrix, defocusing_quad_matrix, symplectic_error

ref = ReferenceParticle(100.0, 'proton')
print(ref.summary())
params = FODOParameters()          # brief: 10 cells, Lq = 0.2 m, Ld = 0.5 m, |k| = 1.2 m^-2
lat = FODOLattice(params)
print(lat, '| cell length', params.cell_length, 'm | G =', round(ref.gradient_from_k(params.k_f), 4), 'T/m')
lat.table().head(8)
"""),
        md("Build the cell matrix by hand from the three element functions and compare with the lattice object:"),
        code("""
QF = focusing_quad_matrix(1.2, 0.2); QD = defocusing_quad_matrix(1.2, 0.2); O = drift_matrix(0.5)
M_hand = O @ QD @ O @ QF
M_lat = lat.one_cell_matrix('x')
print(M_hand); print('max |difference| =', np.abs(M_hand - M_lat).max())
print('det =', np.linalg.det(M_lat), ' symplectic error =', symplectic_error(M_lat))
print('reverse order gives a different matrix:\\n', QF @ O @ QD @ O)
lat.stability()
"""),
        code("""
fig, ax = plt.subplots(2, 1, figsize=(8, 3.2), sharex=True)
draw_lattice(ax[0], lat, labels=True)
s = np.linspace(0, lat.total_length, 4000)
ax[1].step(s, lat.K_profile(s, 'x'), where='post', color=CX, label='$K_x$')
ax[1].step(s, lat.K_profile(s, 'y'), where='post', color=CY, ls='--', label='$K_y$')
ax[1].set_xlabel('s (m)'); ax[1].legend(); plt.show()
"""),
        md("Drift composition and thin-lens limit (more in `validation/test_matrices.py`):"),
        code("""
print(np.allclose(drift_matrix(0.3) @ drift_matrix(0.7), drift_matrix(1.0)))
for L in (0.1, 0.01, 0.001):
    kl = 0.24
    M = focusing_quad_matrix(kl / L, L)
    print(f'L = {L:6.3f} m   M21 = {M[1,0]: .8f}   thin lens -1/f = {-kl}')
"""),
    ],
    "02_single_particle_tracking.ipynb": [
        md("""
# 02 · Single-particle tracking
Stage 3: $X_{n+1} = M_n X_n$ for particles with $x_0 = 0.1, 0.5, 1, 2$ mm, compared with
direct numerical integration of Hill's equation and of the exact Lorentz force.
"""),
        code(SETUP),
        code("""
from src import FODOLattice, ReferenceParticle
from src.beam_distribution import single_particles
from src.particle_tracking import track_matrix, track_hill_ode, track_lorentz, track_periodic_map
from src.twiss_parameters import periodic_twiss
lat = FODOLattice(); ref = ReferenceParticle(100.0)
X0 = single_particles(np.array([0.1, 0.5, 1.0, 2.0]) * 1e-3, xp0=0.1e-3)
res = track_matrix(lat, X0, slices_per_element=20)
fig, ax = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True)
for j in range(4):
    ax[0].plot(res.s, 1e3 * res.X[:, 0, j], color=COLORS[j]); ax[1].plot(res.s, 1e3 * res.X[:, 2, j], color=COLORS[j])
for a in ax: shade_quads(a, lat)
ax[0].set_ylabel('x (mm)'); ax[1].set_ylabel('y (mm)'); ax[1].set_xlabel('s (m)'); plt.show()
"""),
        md("Three solvers, same particles:"),
        code("""
h = track_hill_ode(lat, X0, points_per_element=20)
l = track_lorentz(lat, ref, X0, points_per_element=20)
print('max |Hill - matrix|    =', np.abs(h.X - res.X).max(), 'm')
print('max |Lorentz - matrix| =', np.abs(l.X - res.X).max(), 'm  (paraxial / kinematic error)')
"""),
        md("Poincaré section: one point per cell lies on the Courant–Snyder ellipse."),
        code("""
M = lat.one_cell_matrix('x'); t = periodic_twiss(M)
P = track_periodic_map(M, np.array([[1e-3], [0.0]]), 400)[:, :, 0]
J = t.courant_snyder(P[:, 0], P[:, 1])
print('relative spread of J over 400 cells:', np.ptp(J) / J.mean())
plt.figure(figsize=(4, 4)); plt.plot(1e3 * P[:, 0], 1e3 * P[:, 1], '.', ms=3)
plt.xlabel('x (mm)'); plt.ylabel("x' (mrad)"); plt.show()
"""),
    ],
    "03_twiss_analysis.ipynb": [
        md("""
# 03 · Twiss analysis
Stage 4: periodic $\\beta,\\alpha,\\gamma$ from the one-cell matrix, propagated with
$\\Sigma_\\text{out} = M\\Sigma_\\text{in}M^T$; phase advance, tune and chromaticity.
"""),
        code(SETUP),
        code("""
from src import FODOLattice, FODOParameters
from src.twiss_parameters import lattice_twiss, periodic_twiss, tunes
from src.analysis import chromaticity, stability_limit_k, k_for_phase_advance
lat = FODOLattice()
tw = lattice_twiss(lat, slices_per_element=40)
print('Q =', tunes(lat), ' beta range x:', tw.beta_x.min(), tw.beta_x.max())
print('max |beta*gamma - alpha^2 - 1| =', np.abs(tw.beta_x * tw.gamma_x - tw.alpha_x**2 - 1).max())
fig, ax = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True)
ax[0].plot(tw.s, tw.beta_x, color=CX, label=r'$\\beta_x$'); ax[0].plot(tw.s, tw.beta_y, color=CY, ls='--', label=r'$\\beta_y$')
ax[1].plot(tw.s, tw.alpha_x, color=CX); ax[1].plot(tw.s, tw.alpha_y, color=CY, ls='--')
for a in ax: shade_quads(a, lat)
ax[0].legend(); ax[1].set_xlabel('s (m)'); plt.show()
"""),
        md("Symmetric cell (period starting at the QF centre) has $\\alpha = 0$ at the boundary, where $\\beta = \\hat\\beta$:"),
        code("""
t = periodic_twiss(FODOLattice(symmetric=True).one_cell_matrix('x'))
print(t, ' tw.beta_x.max() =', tw.beta_x.max())
"""),
        md("Stability limit and the 90° working point by Brent root finding; chromaticity two ways:"),
        code("""
p = FODOParameters()
print('k_c =', stability_limit_k(p), ' k(90 deg) =', k_for_phase_advance(p, 90))
chromaticity(p)
"""),
    ],
    "04_beam_dynamics.ipynb": [
        md("""
# 04 · Beam dynamics of a 10⁴-particle Gaussian beam
Stage 5: matched beam, envelope, phase space and rms-emittance conservation; mismatch
and chromatic filamentation.
"""),
        code(SETUP),
        code("""
from src import FODOLattice, ReferenceParticle
from src.beam_distribution import gaussian_beam
from src.emittance import emittances
from src.particle_tracking import track_matrix
from src.twiss_parameters import periodic_twiss, lattice_twiss
ref = ReferenceParticle(100.0); lat = FODOLattice()
eps = ref.geometric_emittance(1e-6)       # eps_n = 1 mm mrad
tx, ty = periodic_twiss(lat.one_cell_matrix('x')), periodic_twiss(lat.one_cell_matrix('y'))
X, _ = gaussian_beam(10_000, tx, ty, eps, eps, seed=2026)
res = track_matrix(lat, X, slices_per_element=10)
tw = lattice_twiss(lat, slices_per_element=10)
plt.figure(figsize=(8, 3))
plt.plot(tw.s, 1e3*np.sqrt(eps*tw.beta_x), color=CX); plt.plot(res.s, 1e3*res.sigma_x, 'o', ms=2, color=CX)
plt.plot(tw.s, -1e3*np.sqrt(eps*tw.beta_y), color=CY); plt.plot(res.s, -1e3*res.sigma_y, 'o', ms=2, color=CY)
plt.xlabel('s (m)'); plt.ylabel('rms size (mm)'); plt.show()
e = res.emittance('x'); print('max relative emittance change:', np.abs(e / e[0] - 1).max())
"""),
        code("""
fig, ax = plt.subplots(1, 2, figsize=(8, 3.5))
for a, i in zip(ax, (0, -1)):
    a.hexbin(1e3 * res.X[i, 0], 1e3 * res.X[i, 1], gridsize=40, cmap='Blues', mincnt=1)
    a.set_xlabel('x (mm)'); a.set_ylabel("x' (mrad)"); a.set_title(f's = {res.s[i]:.1f} m')
plt.show()
"""),
        md("Mismatch + momentum spread → filamentation to $B_\\text{mag}\\,\\epsilon$ (full study in `simulations/baseline.py`):"),
        code("""
from src.twiss_parameters import Twiss, bmag
t_mis = Twiss(2 * tx.beta, tx.alpha)
Xm, d = gaussian_beam(5000, t_mis, ty, eps, eps, seed=1, delta_rms=5e-3, exact_moments=True)
long = FODOLattice(n_cells=1500)
r = track_matrix(long, Xm, delta=d, store_particles=False)
print('eps_final/eps_0 =', r.emittance('x')[-1] / r.emittance('x')[0], '  B_mag =', bmag(tx, t_mis))
"""),
    ],
}

if __name__ == "__main__":
    NB_DIR.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        nb = {
            "cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        (NB_DIR / name).write_text(json.dumps(nb, indent=1))
        print("wrote", name)
