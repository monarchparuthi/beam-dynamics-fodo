"""Study C: lattice geometry.

(a) quadrupole length at fixed k                     (more integrated focusing)
(b) quadrupole length at fixed integrated strength kL (pure thick-lens effect)
(c) drift length                                     (cell length at fixed magnets)
(d) F-to-D spacing asymmetry r = d1/(d1+d2) at fixed cell length,
    compared with the thin-lens result Tr M = 2 - d1 d2 / f^2.
Figure fig13_lattice_sweep; data lattice_sweep_*.csv.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from matplotlib import pyplot as plt

from _common import DATA_DIR, store
from src.analysis import scan, thin_lens_trace
from src.lattice import FODOParameters
from src.plotting import COLORS, CX, CY, INK2, savefig

# Use a stronger working point (90 deg/cell) so geometry effects are visible;
# the brief's baseline (8.7 deg/cell) is also shown in (c).
from src.analysis import k_for_phase_advance

base0 = FODOParameters()
k90 = k_for_phase_advance(base0, 90.0)
base = replace(base0, k_f=k90, k_d=k90)

Lq = np.linspace(0.02, 0.40, 120)
dA = scan(base, lambda p, v: replace(p, L_qf=v, L_qd=v), Lq, "L_q")
kl = k90 * base.L_qf
dB = scan(base, lambda p, v: replace(p, L_qf=v, L_qd=v, k_f=kl / v, k_d=kl / v), Lq, "L_q")
Ld = np.linspace(0.05, 2.0, 160)
dC = scan(base, lambda p, v: replace(p, drift_1=v, drift_2=v), Ld, "L_d")
dC0 = scan(base0, lambda p, v: replace(p, drift_1=v, drift_2=v), Ld, "L_d")
r = np.linspace(0.02, 0.98, 97)
tot = base.drift_1 + base.drift_2
dD = scan(base, lambda p, v: replace(p, drift_1=v * tot, drift_2=(1 - v) * tot), r, "r")
# thin-lens prediction at the same f = 1/(kL) and drifts measured centre-to-centre
f = 1 / kl
cc = tot + base.L_qf + base.L_qd
thin = np.array([thin_lens_trace(f, f, v * tot + base.L_qf / 2 + base.L_qd / 2, (1 - v) * tot + base.L_qf / 2 + base.L_qd / 2) for v in r])
for name, d in (("quad_length_fixed_k", dA), ("quad_length_fixed_kL", dB), ("drift_length", dC), ("drift_length_baseline", dC0), ("asymmetry", dD)):
    d.to_csv(DATA_DIR / f"lattice_sweep_{name}.csv", index=False)

fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.6))
ax = axes[0, 0]
ax.plot(dA.L_q, dA.mu_x_deg, color=CX, label=r"fixed $k$: $\mu$")
ax.plot(dB.L_q, dB.mu_x_deg, color=COLORS[2], ls="--", label=r"fixed $kL$: $\mu$")
ax.set_ylabel(r"$\mu$ per cell (deg)")
ax.set_xlabel("quadrupole length $L_q$ (m)")
ax.axvline(base.L_qf, color=INK2, lw=0.6, ls="-.")
ax.legend(fontsize=7.5, loc="upper left")
ax.set_title("(a) quadrupole length, 90° working point")
ax = axes[0, 1]
ax.plot(dA.L_q, dA.beta_x_max, color=CX, label=r"fixed $k$")
ax.plot(dB.L_q, dB.beta_x_max, color=COLORS[2], ls="--", label=r"fixed $kL$")
ax.set_ylabel(r"$\hat\beta_x$ (m)")
ax.set_xlabel("quadrupole length $L_q$ (m)")
ax.set_ylim(0, 15)
ax.axvline(base.L_qf, color=INK2, lw=0.6, ls="-.")
ax.legend(fontsize=7.5)
ax.set_title("(b) maximum beta")
ax = axes[1, 0]
ax.plot(dC.cell_length, dC.beta_x_max, color=CX, label=r"$\hat\beta_x$, $k$ = %.2f" % k90)
ax.plot(dC.cell_length, dC.beta_x_min, color=CX, ls=":", label=r"$\check\beta_x$")
ax.plot(dC0.cell_length, dC0.beta_x_max, color=COLORS[1], label=r"$\hat\beta_x$, $k$ = 1.2 (brief)")
ax.set_yscale("log")
ax.set_ylabel(r"$\beta$ (m)")
ax.set_xlabel("cell length $L_c = 2(L_q + L_d)$ (m)")
ax.axvline(base.cell_length, color=INK2, lw=0.6, ls="-.")
ax.legend(fontsize=7, loc="center right")
ax.set_title("(c) drift length / cell length")
ax = axes[1, 1]
ax.plot(dD.r, dD.trace_x / 2, color=CX, label=r"thick, $x$")
ax.plot(dD.r, dD.trace_y / 2, color=CY, ls="--", label=r"thick, $y$")
ax.plot(r, thin / 2, color=INK2, ls=":", label=r"thin: $1-d_1d_2/2f^2$")
ax.axhline(-1, color=COLORS[7], lw=0.7)
ax.set_xlabel(r"spacing asymmetry $r = d_1/(d_1+d_2)$")
ax.set_ylabel(r"$\frac{1}{2}{\rm Tr}\,M$")
ax.legend(fontsize=7, loc="upper center")
ax.set_title("(d) F–D spacing at fixed cell length")
savefig(fig, "fig13_lattice_sweep")

i_unst = dC[~dC.stable].index.min()
store(
    k90_geom=k90,
    geomC_stability_cell_length=float(dC.cell_length[i_unst]) if np.isfinite(i_unst) else float("nan"),
    geomD_mu_r05=float(dD.mu_x_deg.iloc[(dD.r - 0.5).abs().argmin()]),
    geomD_mu_r02=float(dD.mu_x_deg.iloc[(dD.r - 0.2).abs().argmin()]),
    geomB_mu_spread=float(dB.mu_x_deg.max() - dB.mu_x_deg.min()),
)
print("lattice sweep done")
