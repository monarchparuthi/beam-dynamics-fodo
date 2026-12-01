"""Beamline and FODO lattice construction (Stage 1).

``Lattice`` is a general ordered sequence of elements with longitudinal
positions. ``FODOLattice`` builds the periodic QF - O - QD - O structure from
a small set of physical parameters, optionally from a magnetic field gradient
and a reference particle (so that k = qG/p0 is computed, not assumed).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

from .beam import ReferenceParticle
from .elements import Drift, Element, Quadrupole
from .transfer_matrices import chain, stability_report


class Lattice:
    """Ordered sequence of beamline elements.

    Parameters
    ----------
    elements : elements in the order the beam traverses them.
    period : number of elements in one period (for periodic lattices).
    """

    def __init__(self, elements: Sequence[Element], period: int | None = None):
        self.elements: list[Element] = list(elements)
        self.period = period if period is not None else len(self.elements)
        lengths = np.array([e.length for e in self.elements])
        self.s_end = np.cumsum(lengths)
        self.s_start = self.s_end - lengths

    # ------------------------------------------------------------------
    @property
    def total_length(self) -> float:
        return float(self.s_end[-1]) if self.elements else 0.0

    @property
    def n_periods(self) -> int:
        return len(self.elements) // self.period

    @property
    def period_elements(self) -> list[Element]:
        return self.elements[: self.period]

    @property
    def period_length(self) -> float:
        return float(sum(e.length for e in self.period_elements))

    # ------------------------------------------------------------------
    def one_cell_matrix(self, plane: str = "x") -> np.ndarray:
        return chain(e.matrix(plane) for e in self.period_elements)

    def total_matrix(self, plane: str = "x") -> np.ndarray:
        return chain(e.matrix(plane) for e in self.elements)

    def one_cell_matrix_4x4(self) -> np.ndarray:
        return chain(e.matrix_4x4() for e in self.period_elements)

    def stability(self) -> dict:
        return stability_report(self.one_cell_matrix("x"), self.one_cell_matrix("y"))

    def sliced(self, n_per_element: int = 20, max_slice_length: float | None = None) -> "Lattice":
        """Return a copy in which every element is split into thin slices."""
        out: list[Element] = []
        for e in self.elements:
            n = n_per_element
            if max_slice_length is not None:
                n = max(n, int(np.ceil(e.length / max_slice_length)))
            out.extend(e.sliced(n))
        return Lattice(out, period=None)

    def table(self):
        """Element table as a pandas DataFrame."""
        import pandas as pd

        rows = []
        for e, s0, s1 in zip(self.elements, self.s_start, self.s_end):
            rows.append(
                dict(
                    name=e.name,
                    kind=e.kind,
                    s_start=s0,
                    s_end=s1,
                    length=e.length,
                    K_x=e.K_x,
                    K_y=e.K_y,
                )
            )
        return pd.DataFrame(rows)

    def K_profile(self, s: np.ndarray, plane: str = "x") -> np.ndarray:
        """Piecewise-constant K(s) (value at s; element boundaries belong to the downstream element)."""
        idx = np.searchsorted(self.s_end, s, side="right")
        idx = np.clip(idx, 0, len(self.elements) - 1)
        attr = "K_x" if plane == "x" else "K_y"
        return np.array([getattr(self.elements[i], attr) for i in idx])

    def __len__(self) -> int:
        return len(self.elements)

    def __iter__(self):
        return iter(self.elements)

    def __repr__(self) -> str:
        return f"Lattice({len(self.elements)} elements, L = {self.total_length:.4f} m)"


@dataclass
class FODOParameters:
    """Physical parameters of one FODO cell (brief, Stage 1 defaults).

    k_f, k_d are *magnitudes* in m^-2; signs are applied internally.
    ``drift_1`` is the QF->QD spacing and ``drift_2`` the QD->QF spacing.
    """

    n_cells: int = 10
    L_qf: float = 0.20
    L_qd: float = 0.20
    drift_1: float = 0.50
    drift_2: float = 0.50
    k_f: float = 1.2
    k_d: float = 1.2

    @property
    def cell_length(self) -> float:
        return self.L_qf + self.L_qd + self.drift_1 + self.drift_2


class FODOLattice(Lattice):
    """Periodic FODO lattice  [QF, O1, QD, O2] x n_cells.

    Parameters
    ----------
    params : FODOParameters
    symmetric : if True the period starts and ends at the *centre* of QF
        (QF/2, O1, QD, O2, QF/2). The optics are identical, but the period
        boundary is then a symmetry point where alpha = 0, which is the usual
        textbook convention. The default (False) follows the brief exactly:
        the period starts at the entrance of QF.
    """

    def __init__(self, params: FODOParameters | None = None, *, symmetric: bool = False, **kwargs):
        if params is None:
            params = FODOParameters(**kwargs)
        elif kwargs:
            raise TypeError("pass either a FODOParameters object or keyword arguments, not both")
        self.params = params
        self.symmetric = symmetric
        p = params
        cell: list[Element]
        if symmetric:
            cell = [
                Quadrupole("QF_half_a", p.L_qf / 2, +p.k_f),
                Drift("O1", p.drift_1),
                Quadrupole("QD", p.L_qd, -p.k_d),
                Drift("O2", p.drift_2),
                Quadrupole("QF_half_b", p.L_qf / 2, +p.k_f),
            ]
        else:
            cell = [
                Quadrupole("QF", p.L_qf, +p.k_f),
                Drift("O1", p.drift_1),
                Quadrupole("QD", p.L_qd, -p.k_d),
                Drift("O2", p.drift_2),
            ]
        elements: list[Element] = []
        for c in range(p.n_cells):
            for e in cell:
                elements.append(replace(e, name=f"C{c + 1:02d}.{e.name}"))
        super().__init__(elements, period=len(cell))

    # ------------------------------------------------------------------
    @classmethod
    def from_gradient(
        cls,
        particle: ReferenceParticle,
        G_f: float,
        G_d: float | None = None,
        *,
        symmetric: bool = False,
        **geometry,
    ) -> "FODOLattice":
        """Build the lattice from physical field gradients (T/m) and a reference particle.

        k = q G / p0 = G / (B rho). For fixed G, k falls as momentum rises (Study B).
        """
        G_d = G_f if G_d is None else G_d
        k_f = particle.k_from_gradient(G_f)
        k_d = particle.k_from_gradient(G_d)
        return cls(FODOParameters(k_f=k_f, k_d=k_d, **geometry), symmetric=symmetric)

    @property
    def cell_length(self) -> float:
        return self.params.cell_length

    def with_params(self, **changes) -> "FODOLattice":
        return FODOLattice(replace(self.params, **changes), symmetric=self.symmetric)

    def magnet_layout(self) -> list[tuple[float, float, str, float]]:
        """(s_start, length, kind, k) for every quadrupole; contiguous halves are merged."""
        out: list[list] = []
        for e, s0 in zip(self.elements, self.s_start):
            if isinstance(e, Quadrupole):
                if out and out[-1][2] == e.kind and abs(out[-1][0] + out[-1][1] - s0) < 1e-12:
                    out[-1][1] += e.length
                else:
                    out.append([float(s0), e.length, e.kind, e.k])
        return [tuple(o) for o in out]
