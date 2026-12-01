"""Study D: initial beam emittance.

Emittance sets the beam size, sigma = sqrt(eps * beta), but leaves the linear
optics (beta, mu, stability) untouched. Both statements are verified with
10^4-particle ensembles tracked through the baseline lattice for a decade of
emittances. Figure fig14_emittance_sweep; data emittance_sweep.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from _common import DATA_DIR, store
from src.beam import ReferenceParticle
from src.beam_distribution import gaussian_beam
from src.lattice import FODOLattice
from src.particle_tracking import track_matrix
from src.plotting import COLORS, CX, INK2, plain_log_ticks, savefig, shade_quads
from src.twiss_parameters import lattice_twiss, periodic_twiss, tunes, twiss_from_sigma

ref = ReferenceParticle(100.0)
lat = FODOLattice()
tx = periodic_twiss(lat.one_cell_matrix("x"))
ty = periodic_twiss(lat.one_cell_matrix("y"))
tw = lattice_twiss(lat, slices_per_element=10)
eps_n_list = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 8.0]) * 1e-6
rows, envs = [], {}
for i, en in enumerate(eps_n_list):
    eps = ref.geometric_emittance(en)
    X, _ = gaussian_beam(10_000, tx, ty, eps, eps, seed=100 + i)
    res = track_matrix(lat, X, slices_per_element=10, store_particles=False)
    t_out, e_out = twiss_from_sigma(res.cov[-1, :2, :2])
    t_in, e_in = twiss_from_sigma(res.cov[0, :2, :2])
    envs[en] = res
    rows.append(
        dict(
            eps_n=en,
            eps_geo=eps,
            sigma_x_max_mm=1e3 * res.sigma_x.max(),
            sigma_xp_max_mrad=1e3 * res.sigma_xp.max(),
            sigma_x_max_theory_mm=1e3 * np.sqrt(eps * tw.beta_x.max()),
            beta_from_beam_exit=t_out.beta,
            beta_from_beam_entry=t_in.beta,
            emit_rel_change=e_out / e_in - 1,
            Qx=tunes(lat)[0],
        )
    )
df = pd.DataFrame(rows)
df.to_csv(DATA_DIR / "emittance_sweep.csv", index=False)
slope = np.polyfit(np.log(df.eps_geo), np.log(df.sigma_x_max_mm), 1)[0]
store(
    emit_sweep_slope=slope,
    emit_sweep_beta_spread=float(df.beta_from_beam_exit.std() / df.beta_from_beam_exit.mean()),
    emit_sweep_max_emit_change=float(df.emit_rel_change.abs().max()),
)

fig, axes = plt.subplots(1, 3, figsize=(7.8, 2.9), gridspec_kw=dict(width_ratios=[1.6, 1, 1]))
ax = axes[0]
for j, en in enumerate(eps_n_list):
    r = envs[en]
    ax.plot(r.s, 1e3 * r.sigma_x, color=COLORS[j], lw=1.1, label=f"{1e6 * en:g}")
shade_quads(ax, lat)
ax.set_xlabel("$s$ (m)")
ax.set_ylabel(r"$\sigma_x$ (mm)")
ax.legend(title=r"$\epsilon_n$ (mm mrad)", fontsize=6.5, title_fontsize=7, ncol=3, loc="upper center")
ax.set_ylim(0, 22)
ax.set_title("(a) envelope vs emittance")
ax = axes[1]
ax.loglog(1e6 * df.eps_geo, df.sigma_x_max_mm, "o", color=CX, ms=5, label="ensemble")
ax.loglog(1e6 * df.eps_geo, df.sigma_x_max_theory_mm, color=INK2, lw=0.8, label=r"$\sqrt{\epsilon\hat\beta}$")
ax.set_xlabel(r"$\epsilon$ (mm mrad)")
ax.set_ylabel(r"$\hat\sigma_x$ (mm)")
ax.set_title(f"(b) slope {slope:.3f}")
plain_log_ticks(ax, "y")
plain_log_ticks(ax, "x")
ax.legend(fontsize=7)
ax = axes[2]
ax.semilogx(1e6 * df.eps_geo, df.beta_from_beam_exit, "s", color=COLORS[2], ms=5, label=r"$\beta_x$ from beam, exit")
b_l = tw.beta_x.iloc[-1]
ax.axhline(b_l, color=INK2, lw=0.8, label="lattice $\\beta_x$")
ax.axhspan(b_l * (1 - np.sqrt(2 / 1e4)), b_l * (1 + np.sqrt(2 / 1e4)), color=INK2, alpha=0.1, lw=0, label=r"$\pm\sqrt{2/N}$ sampling")
ax.set_ylim(tw.beta_x.iloc[-1] * 0.95, tw.beta_x.iloc[-1] * 1.05)
ax.set_xlabel(r"$\epsilon$ (mm mrad)")
ax.set_ylabel(r"$\beta_x$ (m)")
ax.set_title("(c) optics unchanged")
ax.legend(fontsize=7)
savefig(fig, "fig14_emittance_sweep")
print(df.to_string())
