"""Final BrowseComp-Plus tables: drop_all, budget sweep, Gemma pilot."""

import math
import sys
from collections import defaultdict
from pathlib import Path

d = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "tables"


def load(name):
    acc, wall = defaultdict(dict), defaultdict(dict)
    for line in (d / name).read_text().splitlines():
        actor, cond, q, correct, _judged, w = line.split("\t")
        a = actor.replace("Qwen3.5-", "").replace("-BF16", "")
        acc[(a, cond)][q] = correct == "true"
        wall[(a, cond)][q] = w == "1"
    return acc, wall


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / den, (c + h) / den


def mcnemar(x, y):
    qs = sorted(set(x) & set(y))
    b = sum(x[q] and not y[q] for q in qs)
    c = sum(y[q] and not x[q] for q in qs)
    n, k = b + c, min(b, c)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return b, c, p


def show(acc, wall, title):
    print(f"## {title}")
    for key in sorted(acc):
        x = acc[key]
        k, n = sum(x.values()), len(x)
        lo, hi = wilson(k, n)
        print(f"{key[0]:16} {key[1]:26} {k / n:.0%} [{lo:.0%}-{hi:.0%}] n={n} limit={sum(wall[key].values())}")
    print()


main_acc, main_wall = load("bcp_final.tsv")
show({k: v for k, v in main_acc.items() if k[1] == "drop_all"}, main_wall, "drop_all (28K)")
for a in ("9B", "27B"):
    for other in ("clm_self", "clm_self_nonudge", "mgr_fixed@27B"):
        b, c, p = mcnemar(main_acc[(a, "drop_all")], main_acc[(a, other)])
        print(f"{a} drop_all vs {other}: +{b}/-{c} p={p:.3f}")
print()

sweep = {"28K": (main_acc, main_wall)}
for name, f in (("16K", "bcp_b16k.tsv"), ("64K", "bcp_b64k.tsv")):
    sweep[name] = load(f)
print("## budget sweep: accuracy (limit hits)")
for a in ("9B", "27B"):
    for cond in ("clm_self", "mgr_fixed@27B"):
        cells = []
        for b in ("16K", "28K", "64K"):
            acc, wall = sweep[b]
            x = acc.get((a, cond))
            cells.append(f"{b}: {sum(x.values()) / len(x):.0%} ({sum(wall[(a, cond)].values())})" if x else f"{b}: -")
        print(f"{a:4} {cond:15}", " | ".join(cells))
print()
print("## manager vs self at each budget (McNemar, same questions)")
for b in ("16K", "28K", "64K"):
    acc, _ = sweep[b]
    for a in ("9B", "27B"):
        x, y = acc[(a, "mgr_fixed@27B")], acc[(a, "clm_self")]
        bb, cc, p = mcnemar(x, y)
        gap = sum(x.values()) / len(x) - sum(y.values()) / len(y)
        print(f"{b} {a}: manager - self = {gap:+.0%}  (+{bb}/-{cc}, p={p:.3f})")
print()
g_acc, g_wall = load("bcp_gemma.tsv")
show(g_acc, g_wall, "Gemma pilot 2 (5 questions each)")
