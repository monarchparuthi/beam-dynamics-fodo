"""beam-dynamics-fodo: linear transverse beam dynamics in a periodic FODO lattice.

All physics (transfer matrices, Twiss propagation, particle tracking, numerical
integration of Hill's equation and of the exact Lorentz-force equation) is
implemented here from first principles using NumPy/SciPy only. External
accelerator codes (OCELOT) are used solely as an optional cross-check in
``validation/ocelot_comparison.py``.

Conventions
-----------
* Longitudinal coordinate ``s`` in metres, transverse coordinates in metres and
  radians (x, x' = dx/ds, y, y' = dy/ds).
* Quadrupole strength ``k = qG/p0`` in m^-2. A *signed* ``k`` is stored on each
  quadrupole: ``k > 0`` focuses horizontally (and defocuses vertically),
  ``k < 0`` defocuses horizontally. Hence K_x = +k and K_y = -k in Hill's equation.
* Emittances are geometric rms values (m rad) unless stated as normalised.
"""

__version__ = "1.0.0"

from .beam import ReferenceParticle  # noqa: F401
from .elements import Drift, Quadrupole  # noqa: F401
from .lattice import FODOLattice, FODOParameters, Lattice  # noqa: F401
