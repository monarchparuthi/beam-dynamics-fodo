"""Study B: beam energy at fixed quadrupole gradient.

The gradient is fixed at the value that gives k = 1.2 m^-2 for 100 MeV protons
(G = 1.78 T/m). Since k = G/(B rho), lowering the energy *strengthens* the
focusing until the lattice is over-focused (mu -> 180 deg) and unstable;
raising it weakens the focusing and beta grows. The beam size is shown for a
fixed *normalised* emittance (adiabatic damping included) and for a fixed
geometric emittance, to separate optics from kinematics.

Additionally a cross-check is run: the full Lorentz-force tracker (which uses
G and p0, not k) is compared with matrix tracking at several energies.
Figure fig12_energy_sweep; data energy_sweep.csv.
"""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt
from scipy.optimize import brentq

from _common import DATA_DIR, EPS_N, store
from src.analysis import cell_optics, energy_scan, stability_limit_k
from src.beam import ReferenceParticle
from src.beam_distribution import single_particles
from src.lattice import FODOLattice, FODOParameters
from src.particle_tracking import track_lorentz, track_matrix
from src.plotting import COLORS, CX, INK2, plain_log_ticks, savefig

base = FODOParameters()
ref100 = ReferenceParticle(100.0)
G = ref100.gradient_from_k(base.k_f)
T = np.geomspace(0.3, 10_000, 320)
df = energy_scan(base, G, T, eps_n=EPS_N)
df.to_csv(DATA_DIR / "energy_scan.csv", index=False)

# threshold energy: k(T) = k_c
k_c = stability_limit_k(base)
T_c = brentq(lambda t: ReferenceParticle(t).k_from_gradient(G) - k_c, 0.01, 100.0, xtol=1e-12)
T_90 = brentq(lambda t: cell_optics(base.__class__(k_f=ReferenceParticle(t).k_from_gradient(G), k_d=ReferenceParticle(t).k_from_gradient(G)), slices=1)["mu_x_deg"] - 90, T_c * 1.0001, 100.0)
row1 = df.iloc[(df.T_MeV - 1000).abs().argmin()]
store(G_fixed=G, T_c=T_c, T_90=T_90, k_at_1GeV=row1.k, mu_at_1GeV=row1.mu_x_deg, sigma_at_1GeV=row1.sigma_x_max_mm)
print(f"G = {G:.4f} T/m; unstable below T = {T_c:.4f} MeV; 90 deg at T = {T_90:.4f} MeV")

# Lorentz-force cross-check of the energy dependence: G fixed, energy varied
chk = []
for t in (5.0, 20.0, 100.0, 1000.0):
    r = ReferenceParticle(t)
    k = r.k_from_gradient(G)
    lat = FODOLattice(FODOParameters(k_f=k, k_d=k))
    X0 = single_particles([1e-5], xp0=1e-6)
    a = track_matrix(lat, X0).X[-1, :, 0]
    b = track_lorentz(lat, r, X0).X[-1, :, 0]
    chk.append(np.max(np.abs(a - b)) / 1e-5)
store(energy_lorentz_max_rel_dev=max(chk))

fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.4), sharex=True)
st = df.stable
ax = axes[0, 0]
ax.loglog(df.T_MeV, df.k, color=CX)
ax.axhline(k_c, color=COLORS[7], ls="--", lw=0.9)
ax.text(2e3, k_c * 1.15, "$k_c$", color=COLORS[7], fontsize=8)
ax.set_ylabel(r"$k = G/(B\rho)$ (m$^{-2}$)")
ax.set_title(f"(a) focusing strength, G = {G:.3f} T/m fixed")
ax = axes[0, 1]
ax.semilogx(df.T_MeV[st], df.mu_x_deg[st], color=CX)
ax.axhline(90, color=INK2, lw=0.5)
ax.set_ylabel(r"$\mu$ per cell (deg)")
ax.set_title("(b) phase advance per cell")
ax = axes[1, 0]
ax.loglog(df.T_MeV[st], df.beta_x_max[st], color=CX, label=r"$\hat\beta_x$")
ax.loglog(df.T_MeV[st], df.beta_x_min[st], color=CX, ls=":", label=r"$\check\beta_x$")
ax.set_ylabel(r"$\beta$ (m)")
ax.set_xlabel("kinetic energy $T$ (MeV)")
ax.legend()
ax.set_title("(c) beta extrema")
ax = axes[1, 1]
ax.loglog(df.T_MeV[st], df.sigma_x_max_mm[st], color=CX, label=r"fixed $\epsilon_n$ = 1 mm mrad")
ax.loglog(df.T_MeV[st], df.sigma_x_max_fixed_eps_mm[st], color=COLORS[1], ls="--", label=r"fixed $\epsilon$ (value at 100 MeV)")
ax.set_ylabel(r"$\hat\sigma_x$ (mm)")
ax.set_xlabel("kinetic energy $T$ (MeV)")
ax.legend(fontsize=7.5)
ax.set_title("(d) maximum rms beam size")
plain_log_ticks(ax, "y")
for a in axes.ravel():
    a.axvspan(T.min(), T_c, color=COLORS[7], alpha=0.08, lw=0)
    a.axvline(100, color=INK2, lw=0.7, ls="-.")
axes[0, 1].text(T_c * 1.1, 20, f"unstable\nbelow\n{T_c:.2f} MeV", fontsize=7, color=COLORS[7])
savefig(fig, "fig12_energy_sweep")
print("energy sweep done")
