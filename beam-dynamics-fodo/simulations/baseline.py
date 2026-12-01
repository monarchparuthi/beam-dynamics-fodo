"""Baseline study: 100 MeV protons in the 10-cell FODO lattice of the brief.

Produces (results/figures):
  fig01_lattice            lattice layout and K(s)
  fig02_trajectories       single-particle x(s), y(s) (zero and finite initial angle)
  fig03_phase_space_single phase-space trajectories and Poincare section with CS ellipses
  fig04_twiss              beta, alpha and phase advance in both planes
  fig05_envelope           sigma_x, sigma_y from Twiss (line) vs 10k-particle ensemble (markers)
  fig06_phase_space_beam   ensemble phase space at three locations, with 1/2-sigma ellipses
  fig07_emittance          rms emittance conservation, three independent solvers
  fig08_solver_agreement   solver differences along s and nonlinear amplitude scaling
  fig09_filamentation      mismatch + chromatic filamentation over 2000 cells
and CSV data in results/data.
"""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from _common import DATA_DIR, EPS_N, store
from src.analysis import cell_optics, chromaticity
from src.beam import ReferenceParticle
from src.beam_distribution import gaussian_beam, single_particles
from src.emittance import emittances, fraction_inside_ellipse
from src.lattice import FODOLattice, FODOParameters
from src.particle_tracking import track_hill_ode, track_lorentz, track_matrix, track_periodic_map
from src.plotting import COLORS, CX, CY, INK2, draw_lattice, savefig, shade_quads
from src.transfer_matrices import quad_matrix_vectorized, stability_report, symplectic_error
from src.twiss_parameters import Twiss, bmag, lattice_twiss, periodic_twiss, tunes

t_start = time.time()
ref = ReferenceParticle(100.0, "proton")
params = FODOParameters()  # brief, Stage 1 values
lat = FODOLattice(params)
eps = ref.geometric_emittance(EPS_N)

# ---------------------------------------------------------------- Stage 1/2
print(ref.summary())
st = stability_report(lat.one_cell_matrix("x"), lat.one_cell_matrix("y"))
Qx, Qy = tunes(lat)
Mx = lat.one_cell_matrix("x")
print("one-cell Mx =\n", Mx)
print({k: v for k, v in st.items()})
lat.table().to_csv(DATA_DIR / "baseline_lattice_table.csv", index=False)
pd.DataFrame(Mx, columns=["c1", "c2"]).to_csv(DATA_DIR / "baseline_cell_matrix_x.csv", index=False)

opt = cell_optics(params, slices=400)
chrom = chromaticity(params)
store(
    T_MeV=ref.kinetic_energy_MeV,
    gamma_rel=ref.gamma,
    beta_rel=ref.beta,
    pc_MeV=ref.momentum_MeV_c,
    Brho=ref.rigidity_Tm,
    G_baseline=ref.gradient_from_k(params.k_f),
    f_thin=1 / (params.k_f * params.L_qf),
    cell_length=params.cell_length,
    total_length=lat.total_length,
    eps_n=EPS_N,
    eps_geo=eps,
    M11=Mx[0, 0], M12=Mx[0, 1], M21=Mx[1, 0], M22=Mx[1, 1],
    trace_x=st["trace_x"], trace_y=st["trace_y"],
    det_err_x=abs(st["det_x"] - 1), det_err_y=abs(st["det_y"] - 1),
    mu_x_deg=st["mu_x_deg"], mu_y_deg=st["mu_y_deg"],
    Qx=Qx, Qy=Qy,
    beta_x_max=opt["beta_x_max"], beta_x_min=opt["beta_x_min"],
    beta_y_max=opt["beta_y_max"], beta_y_min=opt["beta_y_min"],
    beta_x0=opt["beta_x_start"], alpha_x0=opt["alpha_x_start"],
    xi_x=chrom["xi_x_exact"], xi_x_pert=chrom["xi_x_perturbative"],
    sigma_x_max_mm=1e3 * np.sqrt(eps * opt["beta_x_max"]),
    sigma_x_min_mm=1e3 * np.sqrt(eps * opt["beta_x_min"]),
)
M4 = np.eye(4)
for e in lat.elements:
    M4 = e.matrix_4x4() @ M4
store(symplectic_err_total=symplectic_error(M4))

# Figure 1: lattice layout
fig, axes = plt.subplots(2, 1, figsize=(7.2, 3.2), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.4]))
draw_lattice(axes[0], lat, labels=True)
axes[0].set_title("FODO lattice: 10 cells, QF (up) / QD (down), $L_q$ = 0.2 m, $L_d$ = 0.5 m")
s_fine = np.linspace(0, lat.total_length, 5000)
axes[1].step(s_fine, lat.K_profile(s_fine, "x"), where="post", color=CX, label="$K_x(s)$")
axes[1].step(s_fine, lat.K_profile(s_fine, "y"), where="post", color=CY, ls="--", label="$K_y(s)$")
axes[1].set_ylabel("$K$ (m$^{-2}$)")
axes[1].set_xlabel("$s$ (m)")
axes[1].legend(loc="upper right", ncol=2)
savefig(fig, "fig01_lattice")

# ---------------------------------------------------------------- Stage 3
x0s = np.array([0.1, 0.5, 1.0, 2.0]) * 1e-3
fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.8), sharex=True)
for col, xp0 in enumerate([0.0, 0.1e-3]):
    X0 = single_particles(x0s, xp0=xp0)
    res = track_matrix(lat, X0, slices_per_element=20)
    for j, x0 in enumerate(x0s):
        axes[0, col].plot(res.s, 1e3 * res.X[:, 0, j], color=COLORS[j], label=f"$x_0$ = {1e3 * x0:.1f} mm")
        axes[1, col].plot(res.s, 1e3 * res.X[:, 2, j], color=COLORS[j])
    for r in range(2):
        shade_quads(axes[r, col], lat)
    axes[0, col].set_title(f"$x_0' = y_0'$ = {1e3 * xp0:.1f} mrad")
    axes[1, col].set_xlabel("$s$ (m)")
axes[0, 0].set_ylabel("$x$ (mm)")
axes[1, 0].set_ylabel("$y$ (mm)  [$y_0 = x_0$]")
axes[0, 0].legend(fontsize=7.5, loc="lower left")
savefig(fig, "fig02_trajectories")

# Figure 3: phase space, single particles
tx = periodic_twiss(lat.one_cell_matrix("x"))
ty = periodic_twiss(lat.one_cell_matrix("y"))
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))
n_per = int(np.ceil(2 * np.pi / st["mu_x_rad"]))  # cells in one betatron period
X0 = single_particles(x0s, xp0=0.0)
res = track_matrix(FODOLattice(replace(params, n_cells=n_per)), X0, slices_per_element=20)
for j in range(len(x0s)):
    axes[0].plot(1e3 * res.X[:, 0, j], 1e3 * res.X[:, 1, j], color=COLORS[j], lw=0.8)
axes[0].set_xlabel("$x$ (mm)")
axes[0].set_ylabel("$x'$ (mrad)")
axes[0].set_title(f"continuous $(x,x')$ path, {n_per} cells (≈1 betatron period)", fontsize=8.5)
# Poincare section at the cell entrance, 300 cells
P = track_periodic_map(lat.one_cell_matrix("x"), np.vstack([x0s, np.zeros_like(x0s)]), 300)
th = np.linspace(0, 2 * np.pi, 400)
J_err = []
for j, x0 in enumerate(x0s):
    J = tx.courant_snyder(x0, 0.0)
    axes[1].scatter(1e3 * P[:, 0, j], 1e3 * P[:, 1, j], s=6, color=COLORS[j], zorder=3, lw=0)
    # ellipse  x = sqrt(J beta) cos th, x' = -sqrt(J/beta)(alpha cos th + sin th)
    xe = np.sqrt(J * tx.beta) * np.cos(th)
    xpe = -np.sqrt(J / tx.beta) * (tx.alpha * np.cos(th) + np.sin(th))
    axes[1].plot(1e3 * xe, 1e3 * xpe, color=INK2, lw=0.6, zorder=2)
    Jt = tx.courant_snyder(P[:, 0, j], P[:, 1, j])
    J_err.append(np.max(np.abs(Jt / J - 1)))
axes[1].set_xlabel("$x$ (mm)")
axes[1].set_ylabel("$x'$ (mrad)")
axes[1].set_title("Poincaré section at QF entrance, 300 cells")
savefig(fig, "fig03_phase_space_single")
store(cs_invariant_rel_err=max(J_err))

# ---------------------------------------------------------------- Stage 4
tw = lattice_twiss(lat, slices_per_element=40)
tw.to_csv(DATA_DIR / "baseline_twiss.csv", index=False)
fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.2), sharex=True)
axes[0].plot(tw.s, tw.beta_x, color=CX, label=r"$\beta_x$")
axes[0].plot(tw.s, tw.beta_y, color=CY, ls="--", label=r"$\beta_y$")
axes[0].set_ylabel(r"$\beta$ (m)")
axes[1].plot(tw.s, tw.alpha_x, color=CX, label=r"$\alpha_x$")
axes[1].plot(tw.s, tw.alpha_y, color=CY, ls="--", label=r"$\alpha_y$")
axes[1].set_ylabel(r"$\alpha$")
axes[2].plot(tw.s, tw.mu_x / (2 * np.pi), color=CX, label=r"$\psi_x/2\pi$")
axes[2].plot(tw.s, tw.mu_y / (2 * np.pi), color=CY, ls="--", label=r"$\psi_y/2\pi$")
axes[2].set_ylabel(r"$\psi/2\pi$")
axes[2].set_xlabel("$s$ (m)")
for a in axes:
    shade_quads(a, lat)
    a.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
axes[0].set_title(rf"Matched Twiss functions; $\mu$ = {st['mu_x_deg']:.2f}$^\circ$/cell, $Q_x = Q_y$ = {Qx:.4f}")
savefig(fig, "fig04_twiss")

# ---------------------------------------------------------------- Stage 5
N = 10_000
Xb, _ = gaussian_beam(N, tx, ty, eps, eps, seed=2026)
e0 = emittances(Xb)
res_b = track_matrix(lat, Xb, slices_per_element=10, store_particles=True)
tw10 = lattice_twiss(lat, slices_per_element=10)

fig, ax = plt.subplots(figsize=(7.2, 3.4))
for k_sig, a in ((1, 1.0),):
    ax.plot(tw10.s, 1e3 * np.sqrt(eps * tw10.beta_x), color=CX, label=r"$\sigma_x=\sqrt{\epsilon\beta_x}$ (Twiss)")
    ax.plot(tw10.s, -1e3 * np.sqrt(eps * tw10.beta_y), color=CY, label=r"$-\sigma_y=-\sqrt{\epsilon\beta_y}$ (Twiss)")
ax.fill_between(tw10.s, 0, 3e3 * np.sqrt(eps * tw10.beta_x), color=CX, alpha=0.10, lw=0, label=r"$3\sigma$ envelope")
ax.fill_between(tw10.s, 0, -3e3 * np.sqrt(eps * tw10.beta_y), color=CY, alpha=0.10, lw=0)
ax.plot(res_b.s[::5], 1e3 * res_b.sigma_x[::5], "o", ms=3.2, mfc="white", mec=CX, label="ensemble rms, $N=10^4$")
ax.plot(res_b.s[::5], -1e3 * res_b.sigma_y[::5], "o", ms=3.2, mfc="white", mec=CY)
shade_quads(ax, lat)
ax.axhline(0, color=INK2, lw=0.6)
ax.set_xlabel("$s$ (m)")
ax.set_ylabel("beam size (mm)")
ax.set_title(rf"Beam envelope, 100 MeV p, $\epsilon_{{n,rms}}$ = 1 mm mrad ($\epsilon$ = {eps * 1e6:.3f} mm mrad)")
ax.set_ylim(-17, 17)
ax.legend(fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
savefig(fig, "fig05_envelope")
env_dev = np.max(np.abs(res_b.sigma_x / np.sqrt(eps * tw10.beta_x.values) - 1))
store(N_particles=N, envelope_ensemble_max_rel_dev=env_dev)

# Figure 6: phase space at three locations
idx_qf_mid = 5  # 10 slices per element -> slice 5 is QF centre in cell 1
s_targets = {"QF centre (cell 1)": 0.1, "QD centre (cell 5)": 4 * 1.4 + 0.2 + 0.5 + 0.1, "exit (cell 10)": lat.total_length}
fig, axes = plt.subplots(2, 3, figsize=(7.6, 5.0))
tw_full = lattice_twiss(lat, slices_per_element=10)
for c, (lab, s_t) in enumerate(s_targets.items()):
    i = int(np.argmin(np.abs(res_b.s - s_t)))
    for r, (pl, iu, col) in enumerate((("x", 0, CX), ("y", 2, CY))):
        u, up = res_b.X[i, iu], res_b.X[i, iu + 1]
        ax = axes[r, c]
        ax.grid(False)
        ax.hexbin(1e3 * u, 1e3 * up, gridsize=45, cmap="Blues" if pl == "x" else "Oranges", mincnt=1, linewidths=0)
        b, a = tw_full[f"beta_{pl}"].iloc[i], tw_full[f"alpha_{pl}"].iloc[i]
        for nsig in (1, 2):
            J = eps * nsig**2
            ax.plot(1e3 * np.sqrt(J * b) * np.cos(th), -1e3 * np.sqrt(J / b) * (a * np.cos(th) + np.sin(th)), color="#191919", lw=0.8, ls="-" if nsig == 1 else ":")
        fr = fraction_inside_ellipse(u, up, b, a, eps, 1.0)
        ax.text(0.03, 0.95, f"in 1σ: {100 * fr:.1f}%", transform=ax.transAxes, fontsize=7, va="top")
        ax.set_xlabel(f"${pl}$ (mm)")
        if c == 0:
            ax.set_ylabel(f"${pl}'$ (mrad)")
        if r == 0:
            ax.set_title(lab, fontsize=8.5)
fig.suptitle("Ensemble phase space ($10^4$ particles) with 1σ (solid) and 2σ (dotted) Courant–Snyder ellipses", fontsize=9)
savefig(fig, "fig06_phase_space_beam")

# ---------------------------------------------------------------- emittance, 3 solvers
t0 = time.time()
res_h = track_hill_ode(lat, Xb, points_per_element=2, rtol=1e-11, atol=1e-16)
t_h = time.time() - t0
t0 = time.time()
res_l = track_lorentz(lat, ref, Xb, points_per_element=2, rtol=1e-11, atol=1e-17)
t_l = time.time() - t0
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
for res, lab, col in ((res_b, "transfer matrix", COLORS[0]), (res_h, "Hill ODE (DOP853)", COLORS[2]), (res_l, "exact Lorentz force", COLORS[1])):
    for ax, pl, e_ref in ((axes[0], "x", e0["eps_x"]), (axes[1], "y", e0["eps_y"])):
        d = np.abs(res.emittance(pl) / e_ref - 1)
        ax.semilogy(res.s, np.maximum(d, 1e-17), color=col, label=lab)
for ax, pl in zip(axes, "xy"):
    ax.set_xlabel("$s$ (m)")
    ax.set_ylabel(rf"$|\epsilon_{pl}(s)/\epsilon_{pl}(0)-1|$")
    ax.axhline(np.finfo(float).eps, color=INK2, lw=0.6, ls=":")
    ax.set_ylim(1e-17, 1e-5)
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3, fontsize=7.5)
axes[0].set_title("horizontal")
axes[1].set_title("vertical")
savefig(fig, "fig07_emittance")
store(
    emit_dev_matrix=max(np.max(np.abs(res_b.emittance(p) / e0[f"eps_{p}"] - 1)) for p in "xy"),
    emit_dev_hill=max(np.max(np.abs(res_h.emittance(p) / e0[f"eps_{p}"] - 1)) for p in "xy"),
    emit_dev_lorentz=max(np.max(np.abs(res_l.emittance(p) / e0[f"eps_{p}"] - 1)) for p in "xy"),
    eps_x_sample=e0["eps_x"],
    t_hill_s=t_h,
    t_lorentz_s=t_l,
)

# ---------------------------------------------------------------- solver agreement
X0 = single_particles(x0s, xp0=0.1e-3)
a = track_matrix(lat, X0, slices_per_element=4)
h = track_hill_ode(lat, X0, points_per_element=4, rtol=1e-12, atol=1e-16)
l, dp = track_lorentz(lat, ref, X0, points_per_element=4, rtol=1e-12, atol=1e-18, return_momentum_error=True)
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
for j in range(len(x0s)):
    axes[0].semilogy(a.s, np.maximum(np.abs(h.X[:, 0, j] - a.X[:, 0, j]), 1e-20), color=COLORS[2], lw=0.9, alpha=0.4 + 0.15 * j)
    axes[0].semilogy(a.s, np.maximum(np.abs(l.X[:, 0, j] - a.X[:, 0, j]), 1e-20), color=COLORS[1], lw=0.9, alpha=0.4 + 0.15 * j)
axes[0].legend(handles=[Line2D([], [], color=COLORS[2], label="Hill ODE − matrix"), Line2D([], [], color=COLORS[1], label="Lorentz − matrix")], fontsize=7.5, loc="lower right")
axes[0].set_xlabel("$s$ (m)")
axes[0].set_ylabel(r"$|\Delta x|$ (m)")
axes[0].set_title("$x_0$ = 0.1 – 2 mm (light → dark)")
amps = np.geomspace(1e-4, 3e-2, 10)
dev_l, dev_h = [], []
for a0 in amps:
    Xa = single_particles([a0], xp0=0.0)
    lin = track_matrix(lat, Xa).X[-1, 0, 0]
    dev_l.append(abs(track_lorentz(lat, ref, Xa, rtol=1e-12, atol=1e-19).X[-1, 0, 0] - lin) / a0)
    dev_h.append(abs(track_hill_ode(lat, Xa, rtol=1e-12, atol=1e-19).X[-1, 0, 0] - lin) / a0)
slope = np.polyfit(np.log10(amps[3:]), np.log10(np.array(dev_l)[3:]), 1)[0]
axes[1].loglog(1e3 * amps, dev_l, "o-", color=COLORS[1], ms=4, label=f"Lorentz (fit slope {slope:.2f})")
axes[1].loglog(1e3 * amps, np.maximum(dev_h, 1e-16), "s-", color=COLORS[2], ms=4, label="Hill ODE")
axes[1].loglog(1e3 * amps, dev_l[-1] * (amps / amps[-1]) ** 2, color=INK2, ls=":", lw=0.8, label=r"$\propto x_0^2$")
axes[1].set_xlabel("$x_0$ (mm)")
axes[1].set_ylabel(r"$|\Delta x_{\rm exit}|/x_0$")
axes[1].set_title("deviation from linear optics after 14 m")
axes[1].legend(fontsize=7.5)
savefig(fig, "fig08_solver_agreement")
store(
    max_dx_hill=float(np.max(np.abs(h.X - a.X))),
    max_dx_lorentz=float(np.max(np.abs(l.X - a.X))),
    lorentz_dp_err=dp,
    nonlinear_slope_relative=slope,
    nonlinear_rel_dev_at_1mm=float(np.interp(1e-3, amps, dev_l)),
    nonlinear_rel_dev_at_10mm=float(np.interp(1e-2, amps, dev_l)),
)

# ---------------------------------------------------------------- filamentation
lat_s = FODOLattice(FODOParameters(n_cells=1), symmetric=True)
t_m = periodic_twiss(lat_s.one_cell_matrix("x"))
t_mis = Twiss(beta=2.0 * t_m.beta, alpha=0.0)
Bm = bmag(t_m, t_mis)
N_f, n_turn = 20_000, 3000
cases = {
    r"matched, $\delta=0$": (t_m, 0.0),
    r"matched, $\delta_{rms}=0.5\%$": (t_m, 5e-3),
    r"mismatched $\beta=2\beta_m$, $\delta=0$": (t_mis, 0.0),
    r"mismatched $\beta=2\beta_m$, $\delta_{rms}=0.5\%$": (t_mis, 5e-3),
}
fil = {}
for name, (t0w, drms) in cases.items():
    X, delta = gaussian_beam(N_f, t0w, t0w, eps, eps, seed=7, exact_moments=True, delta_rms=drms)
    x = X[:2].copy()
    d = np.zeros(N_f) if delta is None else delta
    # per-particle one-cell map (chromatic: k -> k/(1+delta) in each quad)
    Mcell = np.broadcast_to(np.eye(2)[:, :, None], (2, 2, N_f)).copy()
    for e in lat_s.elements:
        Me = quad_matrix_vectorized(np.full(N_f, e.K_x) / (1 + d), e.length)
        Mcell = np.einsum("ijn,jkn->ikn", Me, Mcell)
    ex, sx = [], []
    for n in range(n_turn + 1):
        ex.append(np.sqrt(np.linalg.det(np.cov(x, bias=True))))
        sx.append(np.std(x[0]))
        x = np.einsum("ijn,jn->in", Mcell, x)
    fil[name] = (np.array(ex), np.array(sx))
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
cols = [COLORS[0], COLORS[2], COLORS[1], COLORS[6]]
for (name, (ex, sx)), c in zip(fil.items(), cols):
    axes[0].plot(np.arange(n_turn + 1), ex / eps, color=c, label=name, lw=1.2)
    axes[1].plot(np.arange(n_turn + 1), 1e3 * sx, color=c, lw=0.6)
axes[0].axhline(Bm, color=INK2, ls=":", lw=0.8)
axes[0].text(n_turn * 0.98, Bm + 0.01, f"$B_{{mag}}$ = {Bm:.3f}", ha="right", va="bottom", fontsize=7.5, color=INK2)
axes[0].set_xlabel("cell number")
axes[0].set_ylabel(r"$\epsilon_x/\epsilon_0$")
axes[0].legend(fontsize=7, loc="center right")
axes[1].set_xlabel("cell number")
axes[1].set_ylabel(r"$\sigma_x$ at QF centre (mm)")
axes[1].set_xlim(0, 600)
axes[0].set_title("rms emittance")
axes[1].set_title("beam-size beating (first 600 cells)")
savefig(fig, "fig09_filamentation")
name_mc = r"mismatched $\beta=2\beta_m$, $\delta_{rms}=0.5\%$"
store(
    bmag_mismatch=Bm,
    filament_final_ratio=fil[name_mc][0][-1] / eps,
    filament_matched_chrom_final=fil[r"matched, $\delta_{rms}=0.5\%$"][0][-1] / eps,
    filament_nochrom_max_dev=float(np.max(np.abs(fil[r"mismatched $\beta=2\beta_m$, $\delta=0$"][0] / eps - 1))),
    filament_cells=n_turn,
    beta_sym_QF=t_m.beta,
)
print(f"baseline done in {time.time() - t_start:.1f} s")
