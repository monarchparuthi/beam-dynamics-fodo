"""Execute every notebook's code cells headlessly (no Jupyter needed); fail on any error."""

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"
plt.show = lambda *a, **k: plt.close("all")
ok = True
for nb in sorted(NB_DIR.glob("*.ipynb")):
    cells = json.loads(nb.read_text())["cells"]
    src = "\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    os.chdir(NB_DIR)
    try:
        exec(compile(src, str(nb), "exec"), {"__name__": "__main__"})
        print(f"OK   {nb.name}")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"FAIL {nb.name}: {type(e).__name__}: {e}")
sys.exit(0 if ok else 1)
