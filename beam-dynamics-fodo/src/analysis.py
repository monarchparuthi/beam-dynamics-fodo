"""Cell-level optics summaries, parameter scans and root finding (Stage 6)."""

from __future__ import annotations

from dataclasses import replace
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .beam import ReferenceParticle
from .lattice import FODOLattice, FODOParameters
from .transfer_matrices import phase_advance
from .twiss_parameters import lattice_twiss


def cell_optics(params: FODOParameters, *, slices: int = 40, symmetric: bool = False) -> dict:
    """Trace, phase advance, tune and beta extrema for one FODO configuration.

    Unstable configurations return NaN for every optics quantity (no periodic
    Twiss solution exists) but still report the traces.
    """
    one = replace(params, n_cells=1)
    lat = FODOLattice(one, symmetric=symmetric)
    Mx, My = lat.one_cell_matrix("x"), lat.one_cell_matrix("y")
    out = dict(
        trace_x=float(np.trace(Mx)),
        trace_y=float(np.trace(My)),
        stable_x=bool(abs(np.trace(Mx)) < 2),
        stable_y=bool(abs(np.trace(My)) < 2),
    )
    out["stable"] = out["stable_x"] and out["stable_y"]
    mux, muy = phase_advance(Mx), phase_advance(My)
    out.update(
        mu_x_deg=np.degrees(mux),
        mu_y_deg=np.degrees(muy),
        Q_x=params.n_cells * mux / (2 * np.pi),
        Q_y=params.n_cells * muy / (2 * np.pi),
    )
    if out["stable"]:
        tw = lattice_twiss(lat, slices_per_element=slices)
        out.update(
            beta_x_max=tw.beta_x.max(),
            beta_x_min=tw.beta_x.min(),
            beta_y_max=tw.beta_y.max(),
            beta_y_min=tw.beta_y.min(),
            beta_x_start=tw.beta_x.iloc[0],
            alpha_x_start=tw.alpha_x.iloc[0],
        )
    else:
        for key in ("beta_x_max", "beta_x_min", "beta_y_max", "beta_y_min", "beta_x_start", "alpha_x_start"):
            out[key] = np.nan
    return out


def scan(base: FODOParameters, setter: Callable[[FODOParameters, float], FODOParameters], values, name: str, **kw) -> pd.DataFrame:
    """Generic one-parameter scan; ``setter(base, v)`` returns the modified parameters."""
    rows = []
    for v in values:
        p = setter(base, float(v))
        row = cell_optics(p, **kw)
        row[name] = float(v)
        row["cell_length"] = p.cell_length
        rows.append(row)
    return pd.DataFrame(rows)


def add_envelope(df: pd.DataFrame, eps_x: float, eps_y: float) -> pd.DataFrame:
    df = df.copy()
    df["sigma_x_max_mm"] = 1e3 * np.sqrt(eps_x * df.beta_x_max)
    df["sigma_y_max_mm"] = 1e3 * np.sqrt(eps_y * df.beta_y_max)
    return df


def stability_limit_k(base: FODOParameters, k_lo: float = 1e-3, k_hi: float = 200.0) -> float:
    """Smallest equal strength |k_f| = |k_d| at which either plane reaches |Tr M| = 2.

    Root-finds g(k) = max(|Tr Mx|, |Tr My|)/2 - 1 with Brent's method after a
    coarse bracketing scan.
    """

    def g(k):
        o = cell_optics(replace(base, k_f=k, k_d=k, n_cells=1), slices=1)
        return max(abs(o["trace_x"]), abs(o["trace_y"])) / 2.0 - 1.0

    ks = np.geomspace(k_lo, k_hi, 400)
    vals = np.array([g(k) for k in ks])
    idx = np.where((vals[:-1] < 0) & (vals[1:] >= 0))[0]
    if idx.size == 0:
        return float("nan")
    i = idx[0]
    return float(brentq(g, ks[i], ks[i + 1], xtol=1e-12))


def k_for_phase_advance(base: FODOParameters, mu_deg: float, plane: str = "x") -> float:
    """Equal strength |k| that gives the requested phase advance per cell (Brent root find)."""
    key = f"mu_{plane}_deg"

    def g(k):
        o = cell_optics(replace(base, k_f=k, k_d=k, n_cells=1), slices=1)
        return o[key] - mu_deg

    k_max = stability_limit_k(base)
    return float(brentq(g, 1e-4, k_max * (1 - 1e-9), xtol=1e-12))


def necktie(base: FODOParameters, kf_values, kd_values) -> pd.DataFrame:
    """Stability ('necktie') map over independent k_f, k_d."""
    rows = []
    for kf in kf_values:
        for kd in kd_values:
            p = replace(base, k_f=float(kf), k_d=float(kd), n_cells=1)
            lat = FODOLattice(p)
            Mx, My = lat.one_cell_matrix("x"), lat.one_cell_matrix("y")
            rows.append(
                dict(
                    k_f=kf,
                    k_d=kd,
                    half_trace_x=np.trace(Mx) / 2,
                    half_trace_y=np.trace(My) / 2,
                    mu_x_deg=np.degrees(phase_advance(Mx)),
                    mu_y_deg=np.degrees(phase_advance(My)),
                )
            )
    df = pd.DataFrame(rows)
    df["stable"] = (df.half_trace_x.abs() < 1) & (df.half_trace_y.abs() < 1)
    return df


def energy_scan(
    base: FODOParameters,
    G: float,
    energies_MeV,
    species: str = "proton",
    eps_n: float = 1e-6,
) -> pd.DataFrame:
    """Fixed physical gradient G (T/m), varying kinetic energy (Study B).

    k = G/(B rho) and the geometric emittance eps = eps_n/(beta gamma) both fall
    with momentum; the envelope reflects both effects.
    """
    rows = []
    for T in energies_MeV:
        ref = ReferenceParticle(float(T), species)
        k = ref.k_from_gradient(G)
        row = cell_optics(replace(base, k_f=k, k_d=k))
        eps = ref.geometric_emittance(eps_n)
        row.update(
            T_MeV=float(T),
            pc_MeV=ref.momentum_MeV_c,
            Brho_Tm=ref.rigidity_Tm,
            beta_rel=ref.beta,
            gamma_rel=ref.gamma,
            k=k,
            eps_geo=eps,
            sigma_x_max_mm=1e3 * np.sqrt(eps * row["beta_x_max"]),
            sigma_y_max_mm=1e3 * np.sqrt(eps * row["beta_y_max"]),
            sigma_x_max_fixed_eps_mm=1e3 * np.sqrt(ReferenceParticle(100.0, species).geometric_emittance(eps_n) * row["beta_x_max"]),
        )
        rows.append(row)
    return pd.DataFrame(rows)


def thin_lens_trace(f_f: float, f_d: float, d1: float, d2: float) -> float:
    """Analytic thin-lens trace of a QF(f_f) - d1 - QD(-f_d) - d2 cell.

    With lens powers a = 1/f_f and b = -1/f_d and M = D(d2) L(b) D(d1) L(a):
        Tr M = 2 - (a + b)(d1 + d2) + a b d1 d2 .
    For f_f = f_d = f this reduces to Tr M = 2 - d1 d2 / f^2: at fixed total
    drift d1 + d2 the focusing is strongest for symmetric spacing d1 = d2.
    """
    a, b = 1.0 / f_f, -1.0 / f_d
    return 2.0 - (a + b) * (d1 + d2) + a * b * d1 * d2


def chromaticity(params: FODOParameters, h: float = 1e-5) -> dict:
    """Natural chromaticity of one cell, xi = d(mu/2pi)/d(delta).

    Computed two independent ways:
    * exact   : central finite difference of the phase advance with k -> k/(1+delta);
    * perturbative : xi = -(1/4pi) * integral beta(s) K(s) ds over the cell.
    """
    one = replace(params, n_cells=1)
    out = {}
    for plane in ("x", "y"):
        mus = []
        for d in (-h, +h):
            p = replace(one, k_f=one.k_f / (1 + d), k_d=one.k_d / (1 + d))
            mus.append(phase_advance(FODOLattice(p).one_cell_matrix(plane)))
        out[f"xi_{plane}_exact"] = (mus[1] - mus[0]) / (2 * h) / (2 * np.pi)
        tw = lattice_twiss(FODOLattice(one), slices_per_element=400)
        beta = tw[f"beta_{plane}"].values
        K = tw[f"K_{plane}"].values
        s = tw.s.values
        # K is constant within each element; use slice midpoints
        bm = 0.5 * (beta[1:] + beta[:-1])
        out[f"xi_{plane}_perturbative"] = -np.sum(bm * K[1:] * np.diff(s)) / (4 * np.pi)
    return out
