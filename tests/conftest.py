"""Make the code of labs 1–3 importable when it lies next to this folder (as in ~/fad)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT.parent / "rlc_project" / "RLC.lab", ROOT.parent / "euler-quadrants-lab" / "src"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))
