# Numerical methodology

## Code map

| module | role (brief stage) |
|---|---|
| `src/beam.py` | reference particle: $\gamma$, $\beta$, $pc$, $B\rho$, $k \leftrightarrow G$, $\epsilon_n\leftrightarrow\epsilon$ |
| `src/elements.py` | `Drift`, `Quadrupole` (signed $k$; $K_x=k$, $K_y=-k$), slicing |
| `src/lattice.py` | `Lattice`, `FODOParameters`, `FODOLattice` (+ `from_gradient`, symmetric option) (1) |
| `src/transfer_matrices.py` | `drift_matrix`, `focusing_quad_matrix`, `defocusing_quad_matrix`, `cell_matrix`, stability, $\mu$ (2) |
| `src/particle_tracking.py` | three independent trackers (3, 5) |
| `src/twiss_parameters.py` | periodic Twiss, $\Sigma\to M\Sigma M^T$ propagation, phase, tune, $B_\text{mag}$ (4) |
| `src/beam_distribution.py` | matched Gaussian sampling (Cholesky), optional exact-moment whitening, $\delta$ spread (5) |
| `src/emittance.py` | rms / 4-D emittance, CS amplitudes, ellipse fractions (5) |
| `src/analysis.py` | scans, Brent root finding of $k_c$ and $k(\mu)$, necktie map, energy scan, chromaticity (6) |

## Three independent solvers

1. **Transfer matrices** (`track_matrix`). Exact solution of the linear paraxial
   equations. Elements may be sliced for output resolution; slicing does not change
   accuracy because each slice map is itself exact. Off-momentum particles use
   per-particle vectorised matrices with $K/(1+\delta)$.
2. **Hill ODE** (`track_hill_ode`). `scipy.integrate.solve_ivp` with DOP853 (explicit
   8(5,3) Runge–Kutta), `rtol=1e-11`, `atol=1e-15`. $K(s)$ is discontinuous at hard
   edges, so each element is integrated as a separate IVP and the state is handed over
   at the boundary; integrating across a discontinuity would degrade the order of the
   method. Shares no code with (1).
3. **Exact Lorentz force** (`track_lorentz`). Integrates Eq. (1) of the theory note with
   $s$ as independent variable and momenta scaled by $p_0$; the field is computed from
   the physical gradient $G = kB\rho/\mathrm{sign}(q)$ and the SI charge and momentum.
   No paraxial or linear approximation. $|\mathbf p|$ conservation is monitored
   (achieved: $4\times10^{-16}$).

ODE integrators are not symplectic; at the tolerances used their energy/emittance
drift ($\sim10^{-12}$) is far below every physical effect studied. For long-term
(10⁶-turn) tracking a symplectic integrator or the matrix map would be required.

## Validation strategy

Each stage is validated before the next is built (`pytest`, 55 tests, ~2 s):

| check | file | achieved |
|---|---|---|
| drift ∘ drift = drift, quad halves compose | `test_matrices.py` | $<10^{-13}$ |
| $k\to0$ gives drift; thin-lens limit with known first-order coefficient $(kL)^2L/6$ | `test_matrices.py` | 5 % of predicted coefficient |
| matrix columns satisfy $u''=-Ku$ (finite differences) | `test_matrices.py` | $10^{-5}$ |
| order of multiplication matters; trace is cyclic-invariant | `test_matrices.py` | exact |
| thick → thin-lens FODO ($\mu$, $\hat\beta$, $\check\beta$) | `test_matrices.py` | $<10^{-4}$ |
| $\det M=1$, $M^TJM=J$ (elements, 50 random lattices, 4×4 lattice) | `test_symplecticity.py` | $<10^{-11}$ |
| rms emittance conserved (matched and mismatched) | `test_symplecticity.py` | $<10^{-11}$ |
| $\beta\gamma-\alpha^2=1$, periodicity, tune = accumulated phase | `test_twiss_and_tracking.py` | $10^{-12}$ |
| $\Sigma$ propagation = covariance of tracked ensemble | `test_twiss_and_tracking.py` | $10^{-10}$ |
| Gaussian: 1σ-ellipse fraction $1-e^{-1/2}$ | `test_twiss_and_tracking.py` | 0.5 % |
| CS invariant over 500 cells | `test_twiss_and_tracking.py` | $10^{-11}$ |
| matrix vs Hill ODE | `test_twiss_and_tracking.py` | $10^{-9}$ rel. |
| matrix vs Lorentz (small amplitude); deviation ∝ amplitude³ | `test_twiss_and_tracking.py` | slope 2.7–3.3 |
| chromaticity: exact finite difference vs $-\frac1{4\pi}\oint\beta K$ | `test_twiss_and_tracking.py` | $10^{-5}$ |
| OCELOT: one-cell $R$ matrix, $\beta$, $\alpha$, $\mu$ | `test_ocelot.py` / `ocelot_comparison.py` | **skipped unless OCELOT is installed** |

## Reproducibility

* All random sampling is seeded (`numpy.random.default_rng(seed)`).
* `python simulations/run_all.py` regenerates every figure (`results/figures`, PNG + PDF),
  every CSV (`results/data`) and `reports/key_numbers.tex`, from which the report quotes
  all computed numbers via `\kn{...}` — no number in the report is typed by hand.
* Runtime of the full pipeline: ≈ 35 s on one CPU core.
