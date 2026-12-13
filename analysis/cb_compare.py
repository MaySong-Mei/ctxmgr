"""Reminder condition vs its comparisons on ContextBench (uses analysis/paired.py)."""

import contextlib
import io
import runpy
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
paired = sys.argv[1] if len(sys.argv) > 1 else str(here / "paired.py")
tsv = sys.argv[2] if len(sys.argv) > 2 else str(here / "tables" / "cb_all.tsv")
sys.argv = [paired, tsv]
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(paired)
R, row = g["R"], g["row"]

conds = ["none", "clm_self", "clm_self_noskill", "clm_fixed", "clm_self_reminder", "drop_all"]
print("Means (Needle / KV), seeds 42-49")
for actor in ("2B", "4B", "9B", "27B"):
    cells = []
    for c in conds:
        out = []
        for fam in ("needle", "kv"):
            v = [x for (a, t, lvl, s), x in R.items() if a == actor and t == c and lvl.startswith(fam)]
            out.append(f"{sum(v) / len(v):.2f}(n={len(v)})" if v else "-")
        cells.append(" / ".join(out))
    print(actor, *[f"{c}: {x}" for c, x in zip(conds, cells)], sep="\n  ")
print()
print("| actor | comparison | tasks | pairs | mean diff [95% CI] | better/worse | sign p |")
for actor in ("2B", "4B", "9B", "27B"):
    for b in ("none", "clm_self_noskill"):
        for fam in ("Needle", "KV"):
            r = row(actor, "drop_all", b, fam)
            if r:
                print(r)
