"""OCELOT benchmark as a test: skipped (reported, not passed) when OCELOT is absent."""

import pytest

from validation.ocelot_comparison import compare, ocelot_available
from src.lattice import FODOParameters

pytestmark = pytest.mark.skipif(not ocelot_available(), reason="OCELOT not installed (pip install ocelot)")


@pytest.mark.parametrize("k", [0.3, 1.2, 6.0, 15.0])
def test_against_ocelot(k):
    r = compare(FODOParameters(k_f=k, k_d=k))
    assert r["max_abs_dM_x"] < 1e-10 and r["max_abs_dM_y"] < 1e-10
    assert r["max_rel_dbeta_x"] < 1e-4 and r["max_rel_dbeta_y"] < 1e-4
