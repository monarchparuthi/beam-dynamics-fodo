"""Reproduce every result, figure and data file in the repository.

    python simulations/run_all.py

Runs the four studies in order and then writes reports/key_numbers.tex, the
macro file through which the technical report quotes computed numbers (no
number in the report is typed by hand).
"""

import runpy
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

for script in ("baseline.py", "focusing_sweep.py", "energy_sweep.py", "lattice_sweep.py", "emittance_sweep.py"):
    t = time.time()
    print(f"\n=== {script} ===")
    runpy.run_path(str(HERE / script), run_name="__main__")
    print(f"--- {script}: {time.time() - t:.1f} s")

subprocess.run([sys.executable, str(HERE.parent / "reports" / "make_key_numbers.py")], check=True)
