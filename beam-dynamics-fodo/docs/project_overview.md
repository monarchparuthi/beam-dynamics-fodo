# Project overview

**Project 05 — Beam dynamics and optics simulation in a FODO accelerator lattice.**

## Research question
How do lattice parameters, magnetic focusing strengths and beam properties
influence the stability, transverse confinement and phase-space evolution of a
charged-particle beam in a periodic FODO lattice?

## Scope
* Linear, uncoupled, paraxial transverse dynamics of a 100 MeV proton beam (brief's
  stated preference) in a hard-edge FODO channel; 10 cells of QF(0.2 m) – O(0.5 m) –
  QD(0.2 m) – O(0.5 m), $|k| = 1.2\ \mathrm{m^{-2}}$.
* Physics implemented from first principles; OCELOT used only as an optional benchmark.
* Both transfer-matrix tracking **and** numerical integration (Hill's equation and the
  exact relativistic Lorentz force), as requested in the brief.
* Out of scope (as in the brief): space charge; also dispersion, fringe fields,
  coupling, acceleration, magnet errors.

## Stage → deliverable map

| brief stage | implementation | output (`results/figures/figNN_*`) |
|---|---|---|
| 1 lattice | `src/lattice.py` | Fig. 1, `results/data/baseline_lattice_table.csv` |
| 2 matrix solver | `src/transfer_matrices.py` | stability report, `validation/test_matrices.py`, `test_symplecticity.py` |
| 3 single particles | `track_matrix`, `track_periodic_map` | Figs. 2–3 |
| 4 Twiss | `src/twiss_parameters.py` | Fig. 4, `baseline_twiss.csv` |
| 5 ensemble | `src/beam_distribution.py`, `src/emittance.py` | Figs. 5–7, 9 |
| 6A focusing | `simulations/focusing_sweep.py` | Figs. 10–11 |
| 6B energy | `simulations/energy_sweep.py` | Fig. 12 |
| 6C geometry | `simulations/lattice_sweep.py` | Fig. 13 |
| 6D emittance | `simulations/emittance_sweep.py` | Fig. 14 |
| validation | `validation/`, Lorentz/Hill cross-checks | Fig. 8, 55 tests |
| report | `reports/technical_report.tex` | `reports/technical_report.pdf` |

## Completion checklist (brief §11)

- [x] FODO lattice generator implemented
- [x] Drift and quadrupole transfer matrices implemented
- [x] Horizontal and vertical stability verified
- [x] Single-particle tracking working
- [x] Twiss parameters calculated
- [x] Multi-particle Gaussian beam initialised
- [x] Phase-space plots generated
- [x] Beam envelope calculated
- [x] RMS emittance conservation checked
- [x] Focusing-strength parameter sweep completed
- [x] Beam-energy parameter sweep completed
- [ ] Independent OCELOT validation — **script and test written; not executed** because
      OCELOT could not be installed in the build environment. Run
      `pip install ocelot && python validation/ocelot_comparison.py`. Two independent
      in-house solvers and analytic thin-lens limits provide cross-validation meanwhile.
- [x] Technical report and GitHub documentation completed

## Additions beyond the brief
* Exact relativistic Lorentz-force tracker; measured paraxial error scaling (∝ amplitude³).
* Root-finding of stability limit and 90° working point; thick- vs thin-lens comparison.
* Two-parameter stability (necktie) diagram.
* Natural chromaticity, exact vs perturbative.
* Mismatch + chromatic filamentation over 3000 cells, quantitatively matching $B_\text{mag}$.
