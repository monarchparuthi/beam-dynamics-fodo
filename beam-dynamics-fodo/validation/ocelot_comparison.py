"""Independent cross-check of the in-house optics against OCELOT.

OCELOT (https://github.com/ocelot-collab/ocelot) is used here *only* as a
reference: the same FODO lattice is built in both codes and the one-cell
transfer matrix, periodic Twiss functions and phase advance are compared.

Run:
    pip install ocelot
    python validation/ocelot_comparison.py

Writes results/data/ocelot_comparison.csv and prints the maximum deviations.
If OCELOT is not installed the script says so and exits with status 0, and
``pytest`` marks the corresponding test as skipped (never silently passed).

OCELOT conventions used: Quadrupole(l, k1) with k1 > 0 focusing horizontally
(same sign convention as this package); R-matrix ordering (x, x', y, y', tau, dE/E).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.lattice import FODOLattice, FODOParameters  # noqa: E402
from src.twiss_parameters import lattice_twiss  # noqa: E402


def ocelot_available() -> bool:
    try:
        import ocelot  # noqa: F401

        return True
    except Exception:
        return False


def build_ocelot_cell(p: FODOParameters):
    from ocelot import Drift, MagneticLattice, Quadrupole

    qf = Quadrupole(l=p.L_qf, k1=+p.k_f, eid="QF")
    o1 = Drift(l=p.drift_1, eid="O1")
    qd = Quadrupole(l=p.L_qd, k1=-p.k_d, eid="QD")
    o2 = Drift(l=p.drift_2, eid="O2")
    return MagneticLattice((qf, o1, qd, o2))


def ocelot_one_cell_R(lat_oc, energy_GeV: float = 1.0) -> np.ndarray:
    try:
        from ocelot.cpbd.optics import lattice_transfer_map
    except ImportError:  # older layouts
        from ocelot import lattice_transfer_map
    return np.asarray(lattice_transfer_map(lat_oc, energy=energy_GeV))


def compare(p: FODOParameters, n_points: int = 200) -> dict:
    from ocelot import twiss as oc_twiss

    ours = FODOLattice(FODOParameters(**{**p.__dict__, "n_cells": 1}))
    M_x, M_y = ours.one_cell_matrix("x"), ours.one_cell_matrix("y")

    lat_oc = build_ocelot_cell(p)
    R = ocelot_one_cell_R(lat_oc)
    dM_x = np.max(np.abs(R[:2, :2] - M_x))
    dM_y = np.max(np.abs(R[2:4, 2:4] - M_y))

    tws = oc_twiss(lat_oc, nPoints=n_points)  # periodic solution when tws0 is None
    s_oc = np.array([t.s for t in tws])
    bx_oc = np.array([t.beta_x for t in tws])
    by_oc = np.array([t.beta_y for t in tws])
    ax_oc = np.array([t.alpha_x for t in tws])
    mux_oc = np.array([t.mux for t in tws])

    tw = lattice_twiss(ours, slices_per_element=400)
    bx = np.interp(s_oc, tw.s, tw.beta_x)
    by = np.interp(s_oc, tw.s, tw.beta_y)
    ax = np.interp(s_oc, tw.s, tw.alpha_x)
    mux = np.interp(s_oc, tw.s, tw.mu_x)
    return dict(
        k=p.k_f,
        max_abs_dM_x=dM_x,
        max_abs_dM_y=dM_y,
        max_rel_dbeta_x=float(np.max(np.abs(bx / bx_oc - 1))),
        max_rel_dbeta_y=float(np.max(np.abs(by / by_oc - 1))),
        max_abs_dalpha_x=float(np.max(np.abs(ax - ax_oc))),
        d_mu_x_cell_rad=float(abs(mux[-1] - mux_oc[-1])),
    )


def main() -> int:
    if not ocelot_available():
        print("OCELOT is not installed: cross-check NOT performed.")
        print("Install it with `pip install ocelot` and re-run this script.")
        return 0
    rows = []
    for k in (0.3, 1.2, 3.0, 6.0, 11.2, 15.0):
        rows.append(compare(FODOParameters(k_f=k, k_d=k)))
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "data" / "ocelot_comparison.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    pd.set_option("display.float_format", "{:.3e}".format)
    print(df.to_string(index=False))
    print(f"\nwritten: {out}")
    # acceptance thresholds (interpolation error dominates beta/alpha comparison)
    ok = (df.max_abs_dM_x < 1e-10).all() and (df.max_rel_dbeta_x < 1e-4).all()
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
