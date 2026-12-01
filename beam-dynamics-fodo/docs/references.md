# References

## Primary theory
1. H. Wiedemann, *Particle Accelerator Physics*, 4th ed., Springer (2015). Open access: https://link.springer.com/book/10.1007/978-3-319-18317-6 — Lorentz force, Hill's equation, transfer matrices, FODO, emittance.
2. W. Hillert, "Transverse Linear Beam Dynamics", CAS–CERN Accelerator School: Introduction to Accelerator Physics, arXiv:2107.02614 (2021). https://arxiv.org/abs/2107.02614 — quadrupole matrices, Twiss parameters, FODO stability, tune, chromaticity, filamentation.
3. E. D. Courant and H. S. Snyder, "Theory of the alternating-gradient synchrotron", *Ann. Phys.* **3**, 1–48 (1958). — the Courant–Snyder invariant and periodic solution.
4. S. Y. Lee, *Accelerator Physics*, 3rd ed., World Scientific (2012).
5. A. Wolski, *Beam Dynamics in High Energy Particle Accelerators*, Imperial College Press (2014). — symplecticity, beam matrices, normalised phase space.
6. M. Sands, "A beta mismatch parameter", SLAC-AP-85 (1991). — the $B_\text{mag}$ filamentation factor.
7. US Particle Accelerator School course materials (linear optics, Hill's equation), https://uspas.fnal.gov/

## Computational references
8. OCELOT collaboration, OCELOT accelerator simulation framework, https://github.com/ocelot-collab/ocelot — used only as an optional benchmark (`validation/ocelot_comparison.py`).
9. Accelerator Toolbox (AT), https://atcollab.github.io/at/ — alternative reference code.
10. P. Virtanen et al., "SciPy 1.0", *Nature Methods* **17**, 261 (2020) — `solve_ivp` (DOP853), `brentq`.
11. E. Hairer, S. P. Nørsett, G. Wanner, *Solving Ordinary Differential Equations I*, Springer (1993) — the DOP853 integrator.
12. C. R. Harris et al., "Array programming with NumPy", *Nature* **585**, 357 (2020).

## Reading sequence used
Lorentz force → Wiedemann ch. 6–7 · Quadrupole focusing and matrices → Hillert §3 · Emittance and Twiss → Hillert §3.5 · FODO stability, tune → Hillert §4 · Python implementation → OCELOT tutorials · Validation → OCELOT, AT.
