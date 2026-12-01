#!/usr/bin/env python3
"""PC algorithm on the observational-only test set (same cases as scripts/score_v3.py) → results/v3/obs_pc.csv."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from rlcfreq.structure import OBS  # noqa: E402
from scmformer import graphs  # noqa: E402
from scmformer.experiments import obs_only_cases, pc_baseline  # noqa: E402

rows = []
for fam, cases in obs_only_cases().items():
    for k, c in enumerate(cases):
        est, und = pc_baseline(c.regimes[OBS][c.variables])
        rows.append(dict(sample=k, family=fam, loop=1, n_vars=len(c.variables), undirected=len(und),
                         **graphs.metrics(est, c.edges)))
    print(fam, flush=True)
out = ROOT / "results" / "v3" / "obs_pc.csv"
out.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out, index=False)
print(pd.DataFrame(rows).groupby("family")[["f1", "skeleton_f1", "shd"]].mean())
