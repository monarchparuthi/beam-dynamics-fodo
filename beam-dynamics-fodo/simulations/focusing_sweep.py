"""Study A: magnetic focusing strength.

* equal |k_f| = |k_d| swept from weak focusing to beyond the stability limit:
  half-trace, phase advance (thick vs thin lens), beta extrema, envelope;
* stability limit and the 90-degree working point found by root finding;
* the classic (k_f, k_d) stability 'necktie' diagram.
Figures fig10_focusing_sweep, fig11_necktie; data focusing_sweep.csv, necktie.csv.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from matplotlib import pyplot as plt

from _common import DATA_DIR, EPS_N, store
from src.analysis import add_envelope, k_for_phase_advance, necktie, scan, stability_limit_k
from src.beam import ReferenceParticle
from src.lattice import FODOParameters
from src.plotting import COLORS, CX, CY, INK2, savefig
from src.transfer_matrices import thin_lens_fodo_phase_advance

base = FODOParameters()
ref = ReferenceParticle(100.0)
eps = ref.geometric_emittance(EPS_N)

k_c = stability_limit_k(base)
k_90 = k_for_phase_advance(base, 90.0)
k_60 = k_for_phase_advance(base, 60.0)
# thin-lens prediction: L_cell/(4 f) = 1 -> k L_q = 4 / L_cell
k_c_thin = 4.0 / base.cell_length / base.L_qf
print(f"stability limit k_c = {k_c:.6f} m^-2 (thin lens {k_c_thin:.4f});  k(90 deg) = {k_90:.6f};  k(60 deg) = {k_60:.6f}")

ks = np.unique(np.concatenate([np.linspace(0.05, 18.0, 360), [k_c * (1 - 1e-6)]]))
df = scan(base, lambda p, k: replace(p, k_f=k, k_d=k), ks, "k", slices=60)
df = add_envelope(df, eps, eps)
df["mu_thin_deg"] = [np.degrees(thin_lens_fodo_phase_advance(1 / (k * base.L_qf), base.cell_length)) for k in df.k]
df.to_csv(DATA_DIR / "focusing_sweep.csv", index=False)

opt90 = df.iloc[(df.k - k_90).abs().argmin()]
# minimum beta_max over the stable range
stable = df[df.stable]
i_min = stable.beta_x_max.idxmin()
store(
    k_c=k_c,
    k_c_thin=k_c_thin,
    G_c=ref.gradient_from_k(k_c),
    k_90=k_90,
    k_60=k_60,
    G_90=ref.gradient_from_k(k_90),
    beta_max_90=opt90.beta_x_max,
    beta_min_90=opt90.beta_x_min,
    sigma_max_90_mm=opt90.sigma_x_max_mm,
    k_best_beta=stable.k[i_min],
    mu_best_beta=stable.mu_x_deg[i_min],
    beta_max_best=stable.beta_x_max[i_min],
)

fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.6), sharex=True)
ax = axes[0, 0]
ax.plot(df.k, df.trace_x / 2, color=CX, label=r"$\frac{1}{2}{\rm Tr}\,M_x$")
ax.plot(df.k, df.trace_y / 2, color=CY, ls="--", label=r"$\frac{1}{2}{\rm Tr}\,M_y$")
ax.axhspan(-1, 1, color=COLORS[2], alpha=0.08, lw=0)
ax.axhline(1, color=INK2, lw=0.6)
ax.axhline(-1, color=INK2, lw=0.6)
ax.set_ylim(-3, 1.3)
ax.set_ylabel("half trace")
ax.legend(loc="lower left")
ax.set_title("(a) stability: $|{\\rm Tr}\\,M|<2$ (shaded)")
ax = axes[0, 1]
ax.plot(df.k, df.mu_x_deg, color=CX, label="thick lens (this code)")
ax.plot(df.k, df.mu_thin_deg, color=INK2, ls=":", label="thin lens, $\\sin(\\mu/2)=L_c/4f$")
ax.axhline(90, color=INK2, lw=0.5)
ax.plot([k_90], [90], "o", color=COLORS[1], ms=5)
ax.annotate(f"90° at k = {k_90:.2f}", (k_90, 90), xytext=(1.0, 130), fontsize=7.5, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
ax.set_ylabel(r"$\mu$ per cell (deg)")
ax.set_ylim(0, 185)
ax.legend(loc="upper left", fontsize=7.5)
ax.set_title("(b) phase advance per cell")
ax = axes[1, 0]
ax.semilogy(df.k, df.beta_x_max, color=CX, label=r"$\hat\beta_x$")
ax.semilogy(df.k, df.beta_x_min, color=CX, ls=":", label=r"$\check\beta_x$")
ax.semilogy(df.k, df.beta_y_max, color=CY, ls="--", label=r"$\hat\beta_y$")
ax.set_ylabel(r"$\beta$ (m)")
ax.set_xlabel(r"$|k_f| = |k_d|$ (m$^{-2}$)")
ax.legend(loc="upper center", ncol=3, fontsize=7.5)
ax.set_title("(c) beta-function extrema")
ax = axes[1, 1]
ax.semilogy(df.k, df.sigma_x_max_mm, color=CX, label=r"$\hat\sigma_x$")
ax.semilogy(df.k, 1e3 * np.sqrt(eps * df.beta_x_min), color=CX, ls=":", label=r"$\check\sigma_x$")
ax.set_ylabel("rms beam size (mm)")
ax.set_xlabel(r"$|k_f| = |k_d|$ (m$^{-2}$)")
ax.legend(loc="upper center", ncol=2, fontsize=7.5)
ax.set_title(r"(d) envelope, $\epsilon_n$ = 1 mm mrad, 100 MeV p")
for a in axes.ravel():
    a.axvline(k_c, color=COLORS[7], lw=0.9, ls="--")
    a.axvline(base.k_f, color=INK2, lw=0.7, ls="-.")
axes[1, 0].text(k_c - 0.2, 2e-3, f"$k_c$ = {k_c:.2f}", color=COLORS[7], fontsize=7.5, ha="right")
axes[1, 0].text(base.k_f + 0.2, 2e-3, "baseline", color=INK2, fontsize=7.5)
savefig(fig, "fig10_focusing_sweep")

# ------------------------------------------------------------------ necktie
kf = np.linspace(0.05, 20, 401)
kd = np.linspace(0.05, 20, 401)
nt = necktie(base, kf, kd)
nt.to_csv(DATA_DIR / "necktie.csv", index=False)
KF, KD = np.meshgrid(kf, kd, indexing="ij")
mux = nt.mu_x_deg.values.reshape(KF.shape)
muy = nt.mu_y_deg.values.reshape(KF.shape)
stab = nt.stable.values.reshape(KF.shape)
fig, ax = plt.subplots(figsize=(4.9, 4.4))
ax.contourf(KF, KD, stab.astype(float), levels=[0.5, 1.5], colors=[COLORS[2]], alpha=0.15)
ax.contour(KF, KD, stab.astype(float), levels=[0.5], colors=[COLORS[2]], linewidths=1.2)
lev = [30, 60, 90, 120, 150]
cx = ax.contour(KF, KD, np.where(stab, mux, np.nan), levels=lev, colors=[CX], linewidths=0.8)
cy = ax.contour(KF, KD, np.where(stab, muy, np.nan), levels=lev, colors=[CY], linewidths=0.8, linestyles="--")
ax.clabel(cx, fmt="%d°", fontsize=6.5)
ax.clabel(cy, fmt="%d°", fontsize=6.5)
ax.plot([base.k_f], [base.k_d], "k*", ms=8)
ax.text(base.k_f + 0.4, base.k_d + 0.2, "baseline", fontsize=7.5)
ax.plot([0, 20], [0, 20], color=INK2, lw=0.5, ls=":")
ax.set_xlabel(r"$k_f$ (m$^{-2}$)")
ax.set_ylabel(r"$|k_d|$ (m$^{-2}$)")
ax.set_title("Stable region (shaded); $\\mu_x$ solid, $\\mu_y$ dashed", fontsize=9)
ax.set_aspect("equal")
ax.grid(False)
savefig(fig, "fig11_necktie")
store(necktie_stable_fraction=float(stab.mean()))
print("focusing sweep done")
