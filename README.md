[Uploading README.md…]()
# beam-dynamics-fodo

**Linear transverse beam dynamics in a periodic FODO lattice, written from first principles in Python.**
This is Project 05 (computational accelerator physics). The baseline case is a 100 MeV proton beam in a 10-cell FODO channel.

The project asks how lattice parameters, focusing strengths and beam properties affect stability,
transverse confinement and phase-space evolution. It answers that question with your own transfer-matrix and particle-tracking code.
OCELOT serves only as an optional benchmark.

## Headline results (baseline: Lq = 0.2 m, Ld = 0.5 m, |k| = 1.2 m⁻², 100 MeV p)

| quantity | value |
|---|---|
| magnetic rigidity Bρ, gradient G | 1.483 T m, 1.780 T/m |
| Tr M_cell (x, y) | 1.977, 1.977, stable in both planes |
| phase advance / cell, tune (10 cells) | 8.67°, Q = 0.2408 |
| β range | 8.62 – 9.95 m (weak focusing, β ≈ 2f) |
| rms beam size (εₙ = 1 mm mrad) | 4.26 – 4.58 mm |
| stability limit (root finding) | \|k\| = 15.91 m⁻² (thin lens: 14.29) |
| 90° working point | \|k\| = 11.24 m⁻² (G = 16.7 T/m), σ̂ = 2.2 mm |
| unstable below (fixed G) | T = 0.599 MeV |
| rms-emittance conservation | 9×10⁻¹⁵ (matrix), 1×10⁻¹² (Hill ODE) |
| paraxial error (exact Lorentz vs linear) | ∝ amplitude³; 7.5×10⁻⁶ relative at 10 mm |
| mismatch + 0.5 % δ filamentation | ε → 1.2501 ε₀, against B_mag = 1.250 |

The full write-up is in [`reports/technical_report.pdf`](reports/technical_report.pdf) (18 pages).

## Three independent solvers
1. **Transfer matrices**: `X_{n+1} = M_n X_n`, using exact thick-lens maps.
2. **Hill's equation**: adaptive DOP853 integration of `x'' + K(s) x = 0`, done element by element.
3. **Exact relativistic Lorentz force**: `dp/ds = q (p × B)/p_z` in the field `B = G(y, x, 0)`.
   This solver makes no paraxial or linear approximation, so it measures the error of linear optics directly.

## Quick start
```bash
pip install -r requirements.txt
pytest                          # 55 passed, 4 skipped (OCELOT not installed)
python simulations/run_all.py   # regenerates every figure, CSV and the report's numbers (~35 s)
cd reports && pdflatex technical_report && pdflatex technical_report
```

```python
from src import FODOLattice, ReferenceParticle
from src.twiss_parameters import lattice_twiss, tunes
lat = FODOLattice()                      # the brief's baseline
print(lat.stability(), tunes(lat))
tw = lattice_twiss(lat)                  # DataFrame: s, beta_x, alpha_x, mu_x, beta_y, ...
lat90 = FODOLattice.from_gradient(ReferenceParticle(100.0), G_f=16.66)   # from a physical gradient
```

## Repository layout
```
src/            physics package (lattice, elements, transfer_matrices, particle_tracking,
                beam_distribution, twiss_parameters, emittance, analysis, beam, plotting)
simulations/    baseline.py, focusing_sweep.py, energy_sweep.py, lattice_sweep.py,
                emittance_sweep.py, run_all.py
validation/     test_matrices.py, test_symplecticity.py, test_twiss_and_tracking.py,
                test_ocelot.py, ocelot_comparison.py
notebooks/      01_lattice_construction … 04_beam_dynamics (checked by tools/check_notebooks.py)
results/        figures/ (PNG + PDF, fig01–fig14), data/ (CSV + key_numbers.json)
docs/           project_overview, theoretical_framework, numerical_methodology, references
reports/        technical_report.tex/.pdf, key_numbers.tex (auto-generated)
```

## Validation status
Every analytic limit is checked against a known coefficient, as listed in `docs/numerical_methodology.md`.
The checks include symplecticity, drift composition, thin-lens limits, Courant–Snyder invariance, Σ-propagation against the ensemble covariance,
three-way solver agreement, amplitude³ scaling of the paraxial error, and exact against perturbative chromaticity.

**OCELOT benchmark: not yet run.** The script and test exist, but OCELOT could not be installed
in the build environment, so the test reports *skipped* rather than passed. To run it:
`pip install ocelot && python validation/ocelot_comparison.py`.

## Scope and limitations
The model is linear, uncoupled, paraxial and hard-edge, with no dispersion, acceleration or space charge.
The paraxial error is quantified, not just assumed. Space charge is the brief's stretch goal and is listed as future work.

MIT licence.
