"""Build NeurIPS LaTeX tables and 2-panel figure for the CPSC 5880 report.

Reads only aggregate TSVs under analysis/ and produces:
  - report/tables.tex
  - report/fig_results.pdf
  - report/fig_results.png

All statistics use the exact formulas from analysis/bcp_an.py, analysis/final_bcp.py,
and analysis/paired.py. Nominal compute (PF/ep, PF/correct) matches docs/results.md.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "analysis" / "tables"
TIMING_PATH = ROOT / "analysis" / "timing" / "summary.tsv"
OUT_DIR = Path(__file__).resolve().parent

# Nominal PF (2 * params * (uncached_prompt + completion) / 1e15) from docs/results.md.
PF_LOOKUP: dict[tuple[str, str], tuple[str, str]] = {
    ("9B", "clm_self"): ("4.5", "21.6"),
    ("9B", "clm_self_nonudge"): ("3.3", "32.8"),
    ("9B", "clm_fixed"): ("4.5", "18.7"),
    ("9B", "mgr_fixed@9B"): ("14.1", "30.7"),
    ("9B", "mgr_watch@9B"): ("13.4", "31.9"),
    ("9B", "mgr_request@9B"): ("3.4", "25.8"),
    ("9B", "mgr_fixed@27B"): ("38.2", "62.7"),
    ("9B", "mgr_watch@27B"): ("48.3", "77.9"),
    ("9B", "mgr_request@27B"): ("3.5", "24.7"),
    ("27B", "clm_self"): ("14.5", "28.9"),
    ("27B", "clm_self_nonudge"): ("9.6", "29.2"),
    ("27B", "clm_fixed"): ("12.2", "34.0"),
    ("27B", "mgr_fixed@27B"): ("37.1", "56.2"),
    ("27B", "mgr_watch@27B"): ("39.1", "60.1"),
    ("27B", "mgr_request@27B"): ("9.3", "29.2"),
}


def load_bcp(path: Path) -> tuple[dict[tuple[str, str], dict[str, bool]], dict[tuple[str, str], dict[str, bool]]]:
    acc: dict[tuple[str, str], dict[str, bool]] = defaultdict(dict)
    wall: dict[tuple[str, str], dict[str, bool]] = defaultdict(dict)
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        actor, cond, q, correct, _judged, w = line.split("\t")
        a = actor.replace("Qwen3.5-", "").replace("-BF16", "")
        acc[(a, cond)][q] = correct == "true"
        wall[(a, cond)][q] = w == "1"
    return acc, wall


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1.0 + z * z / n
    center = p + z * z / (2.0 * n)
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return ((center - half) / den, (center + half) / den)


def mcnemar(x: dict[str, bool], y: dict[str, bool]) -> tuple[int, int, float]:
    qs = sorted(set(x) & set(y))
    b = sum(x[q] and not y[q] for q in qs)
    c = sum(y[q] and not x[q] for q in qs)
    n = b + c
    k = min(b, c)
    p = 1.0 if n == 0 else min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n))
    return b, c, p


def fmt_p(p: float) -> str:
    if p < 0.001:
        return "$<$0.001"
    return f"{p:.3f}"


def fmt_pct(val: float) -> str:
    return f"{round(val * 100)}\\%"


def fmt_signed(val: float) -> str:
    if abs(val) < 0.005:
        return "+0.00"
    if val < 0:
        return f"$-${abs(val):.2f}"
    return f"+{val:.2f}"


def load_cb(path: Path) -> dict[tuple[str, str, str, int], float]:
    R: dict[tuple[str, str, str, int], float] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        label, actor, tag, ep, reward, _term = line.split("\t")
        actor = actor.replace("Qwen3.5-", "").replace("-BF16", "")
        lvl, seed_s = ep.rsplit("-s", 1)
        if lvl in ("needle_retention-K4-C4", "kv_store-R130"):
            continue
        if (label == "native" and tag == "none") or tag == "none_same_harness":
            tag = "none"
        R[(actor, tag, lvl, int(seed_s))] = float(reward)
    return R


def cb_mean(R: dict[tuple[str, str, str, int], float], actor: str, cond: str, fam: str) -> float | None:
    prefix = "needle" if fam == "Needle" else "kv"
    vals = [v for (a, c, lvl, _s), v in R.items() if a == actor and c == cond and lvl.startswith(prefix)]
    if not vals:
        return None
    return sum(vals) / len(vals)


def cb_pairs(R: dict[tuple[str, str, str, int], float], actor: str, a: str, b: str, fam: str) -> list[float]:
    prefix = "needle" if fam == "Needle" else "kv"
    out = []
    for (ac, tg, lvl, seed), v in R.items():
        if ac == actor and tg == a and lvl.startswith(prefix):
            w = R.get((actor, b, lvl, seed))
            if w is not None:
                out.append(v - w)
    return out


def sign_p(d: list[float]) -> float:
    pos = sum(x > 1e-9 for x in d)
    neg = sum(x < -1e-9 for x in d)
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n))


def boot(d: list[float], B: int = 4000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    m = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(B))
    return m[int(0.025 * B)], m[int(0.975 * B)]


def build_tables() -> str:
    bcp_acc, bcp_wall = load_bcp(TABLES_DIR / "bcp_final.tsv")
    b16_acc, b16_wall = load_bcp(TABLES_DIR / "bcp_b16k.tsv")
    b64_acc, b64_wall = load_bcp(TABLES_DIR / "bcp_b64k.tsv")
    g_acc, g_wall = load_bcp(TABLES_DIR / "bcp_gemma.tsv")
    cb_R = load_cb(TABLES_DIR / "cb_all.tsv")

    lines: list[str] = [
        "% Auto-generated by report/build_report_assets.py from analysis/tables/",
        "% Requires \\usepackage{booktabs} in the preamble.",
        "",
    ]

    # ------------------------------------------------------------------
    # Table 1: Compact Main-Text BrowseComp-Plus Table
    # ------------------------------------------------------------------
    cond_labels = {
        "clm_self": r"\texttt{clm\_self} (paper setup)",
        "clm_self_nonudge": r"Self, no nudges",
        "clm_fixed": r"Harness-timed self (\texttt{clm\_fixed})",
        "drop_all": r"Drop-everything baseline (\texttt{drop\_all})",
        "mgr_request@9B": r"9B manager, on request",
        "mgr_request_reminder@9B": r"9B manager, request + reminders",
        "mgr_request@27B": r"27B manager, on request",
        "mgr_request_reminder@27B": r"27B manager, request + reminders",
        "mgr_fixed@9B": r"9B manager, harness-triggered",
        "mgr_watch@9B": r"9B manager, watching",
        "mgr_fixed@27B": r"27B manager, harness-triggered",
        "mgr_watch@27B": r"27B manager, watching",
    }

    lines.extend([
        "% ======================================================================",
        "% TABLE 1 (Main Text): Compact BrowseComp-Plus results (100 questions)",
        "% ======================================================================",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{BrowseComp-Plus results (100 questions, 28,672-token budget with 2,048 reserved). Limit hits count episodes reaching the final-turn budget notice; $p$ is two-sided exact McNemar against \texttt{clm\_self}. Nominal compute (PF) is $2 \times \text{params} \times (\text{uncached prompt} + \text{completion})$ summed over roles (PF omitted where not logged in the follow-up tables).}",
        r"\label{tab:bcp_main}",
        r"\small",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"Condition & Acc. (\%) & Limit Hits & vs.\ \texttt{clm\_self} ($p$) & PF/ep \\",
        r"\midrule",
    ])

    main_specs = [
        ("9B", [
            "clm_self", "clm_self_nonudge", "clm_fixed", "drop_all",
            "mgr_request@27B", "mgr_request_reminder@27B",
            "mgr_fixed@9B", "mgr_fixed@27B", "mgr_watch@27B",
        ]),
        ("27B", [
            "clm_self", "clm_self_nonudge", "clm_fixed", "drop_all",
            "mgr_request@27B", "mgr_request_reminder@27B",
            "mgr_fixed@27B", "mgr_watch@27B",
        ]),
    ]

    for idx, (actor, conds) in enumerate(main_specs):
        best_acc = max(sum(bcp_acc[(actor, c)].values()) / len(bcp_acc[(actor, c)]) for c in conds)
        lines.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\textbf{{{actor} Actor}}}} \\")
        for c in conds:
            d = bcp_acc[(actor, c)]
            k, n = sum(d.values()), len(d)
            acc_val = k / n
            wl = sum(bcp_wall[(actor, c)].values())
            acc_str = f"\\textbf{{{fmt_pct(acc_val)}}}" if abs(acc_val - best_acc) < 1e-9 else fmt_pct(acc_val)
            if c == "clm_self":
                p_str = "---"
            else:
                b, cc, p = mcnemar(d, bcp_acc[(actor, "clm_self")])
                p_str = fmt_p(p)
            pf_ep = PF_LOOKUP.get((actor, c), ("---", "---"))[0]
            lines.append(f"{cond_labels[c]} & {acc_str} & {wl}/{n} & {p_str} & {pf_ep} \\\\")
        if idx == 0:
            lines.append(r"\midrule")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])

    # ------------------------------------------------------------------
    # Table 2: Appendix Full BrowseComp-Plus Table (all 20 conditions)
    # ------------------------------------------------------------------
    full_cond_labels = {
        "clm_self": r"\texttt{clm\_self} (paper setup)",
        "clm_self_nonudge": r"Self, no nudges",
        "clm_fixed": r"Harness-timed self (\texttt{clm\_fixed})",
        "drop_all": r"Drop-everything (\texttt{drop\_all})",
        "mgr_request@9B": r"9B manager, on request",
        "mgr_request_reminder@9B": r"9B manager, req.\ + reminders",
        "mgr_request@27B": r"27B manager, on request",
        "mgr_request_reminder@27B": r"27B manager, req.\ + reminders",
        "mgr_fixed@9B": r"9B manager, harness-triggered",
        "mgr_watch@9B": r"9B manager, watching",
        "mgr_fixed@27B": r"27B manager, harness-triggered",
        "mgr_watch@27B": r"27B manager, watching",
    }

    lines.extend([
        "% ======================================================================",
        "% TABLE 2 (Appendix): Full BrowseComp-Plus results (all 20 conditions)",
        "% ======================================================================",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Full BrowseComp-Plus comparison across all 20 actor--condition pairs ($n=100$ questions per row). 95\% confidence intervals use the Wilson score interval; McNemar tests compare each row against \texttt{clm\_self} for the same actor.}",
        r"\label{tab:bcp_full}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"Condition & Acc. [95\% CI] & Limit Hits & vs.\ \texttt{clm\_self} ($+/-$, $p$) & PF/ep & PF/correct \\",
        r"\midrule",
    ])

    full_specs = [
        ("9B", [
            "clm_self", "clm_self_nonudge", "clm_fixed", "drop_all",
            "mgr_fixed@9B", "mgr_watch@9B", "mgr_request@9B", "mgr_request_reminder@9B",
            "mgr_fixed@27B", "mgr_watch@27B", "mgr_request@27B", "mgr_request_reminder@27B",
        ]),
        ("27B", [
            "clm_self", "clm_self_nonudge", "clm_fixed", "drop_all",
            "mgr_fixed@27B", "mgr_watch@27B", "mgr_request@27B", "mgr_request_reminder@27B",
        ]),
    ]

    for idx, (actor, conds) in enumerate(full_specs):
        best_acc = max(sum(bcp_acc[(actor, c)].values()) / len(bcp_acc[(actor, c)]) for c in conds)
        lines.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\textbf{{{actor} Actor}}}} \\")
        for c in conds:
            d = bcp_acc[(actor, c)]
            k, n = sum(d.values()), len(d)
            lo, hi = wilson(k, n)
            acc_val = k / n
            wl = sum(bcp_wall[(actor, c)].values())
            acc_s = f"\\textbf{{{fmt_pct(acc_val)}}}" if abs(acc_val - best_acc) < 1e-9 else fmt_pct(acc_val)
            ci_s = f"[{round(lo * 100)}--{round(hi * 100)}\\%]"
            if c == "clm_self":
                cmp_s = "---"
            else:
                b, cc, p = mcnemar(d, bcp_acc[(actor, "clm_self")])
                cmp_s = f"+{b}/$-${cc}, {fmt_p(p)}"
            pf_ep, pf_ok = PF_LOOKUP.get((actor, c), ("---", "---"))
            lines.append(f"{full_cond_labels[c]} & {acc_s} {ci_s} & {wl}/{n} & {cmp_s} & {pf_ep} & {pf_ok} \\\\")
        if idx == 0:
            lines.append(r"\midrule")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])

    # ------------------------------------------------------------------
    # Table 3: Appendix ContextBench Full Results + Paired Tests
    # ------------------------------------------------------------------
    lines.extend([
        "% ======================================================================",
        "% TABLE 3 (Appendix): ContextBench full means and paired sign tests",
        "% ======================================================================",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{ContextBench mean official reward (Needle K4-C24 + K8-C48 / KV Store R1000 + R2000; seeds 42--49, $n=16$ episodes per cell except 2B \texttt{drop\_all} where $n=14$ due to one cancelled job). Note that \texttt{none} pools the baseline (seeds 42--45) with matched \texttt{none\_same\_harness} (seeds 46--49). Same mgr and 27B mgr are watching managers (\texttt{mgr\_watch}); for 27B, ``Same mgr'' is a separate 27B session.}",
        r"\label{tab:cb_full}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\begin{tabular}{@{}lcccccccc@{}}",
        r"\toprule",
        r"Actor & \texttt{none} & \texttt{clm\_self} & No rec. & \texttt{clm\_fixed} & Remind. & \texttt{drop\_all} & Same mgr & 27B mgr \\",
        r"\midrule",
    ])

    for actor in ("2B", "4B", "9B", "27B"):
        cols = [
            "none", "clm_self", "clm_self_noskill", "clm_fixed",
            "clm_self_reminder", "drop_all", f"mgr_watch@{actor}",
        ]
        if actor != "27B":
            cols.append("mgr_watch@27B")
        cells = []
        for c in cols:
            mn_n = cb_mean(cb_R, actor, c, "Needle")
            mn_k = cb_mean(cb_R, actor, c, "KV")
            cells.append(f"{mn_n:.2f} / {mn_k:.2f}")
        if actor == "27B":
            cells.append("---")
        lines.append(f"{actor} & " + " & ".join(cells) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{ContextBench paired differences against unaided self-management (\texttt{clm\_self\_noskill}) across seeds 42--49 ($n=16$ pairs per row, except 2B \texttt{drop\_all} with $n=14$). CIs are 4,000-sample bootstrap 95\% intervals; $p$-values are two-sided exact sign tests.}",
        r"\label{tab:cb_paired}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}llcc@{}}",
        r"\toprule",
        r"Actor & Condition (vs.\ no-recipe) & Needle ($\Delta$ [95\% CI], $+$/$-$, $p$) & KV ($\Delta$ [95\% CI], $+$/$-$, $p$) \\",
        r"\midrule",
    ])

    paired_specs = [
        ("2B", "mgr_watch@27B", r"\texttt{mgr\_watch@27B}"),
        ("2B", "mgr_watch@2B", r"\texttt{mgr\_watch@2B}"),
        ("2B", "clm_self_reminder", r"\texttt{clm\_self\_reminder}"),
        ("2B", "drop_all", r"\texttt{drop\_all}"),
        ("4B", "clm_fixed", r"\texttt{clm\_fixed}"),
        ("4B", "clm_self_reminder", r"\texttt{clm\_self\_reminder}"),
        ("4B", "mgr_watch@27B", r"\texttt{mgr\_watch@27B}"),
        ("4B", "drop_all", r"\texttt{drop\_all}"),
        ("9B", "clm_self_reminder", r"\texttt{clm\_self\_reminder}"),
        ("9B", "mgr_watch@27B", r"\texttt{mgr\_watch@27B}"),
        ("9B", "drop_all", r"\texttt{drop\_all}"),
        ("27B", "mgr_fixed@27B", r"\texttt{mgr\_fixed@27B}"),
        ("27B", "mgr_watch@27B", r"\texttt{mgr\_watch@27B}"),
        ("27B", "mgr_request@27B", r"\texttt{mgr\_request@27B}"),
        ("27B", "drop_all", r"\texttt{drop\_all}"),
    ]

    for actor, cond, cname in paired_specs:
        fam_strs = []
        for fam in ("Needle", "KV"):
            d = cb_pairs(cb_R, actor, cond, "clm_self_noskill", fam)
            lo, hi = boot(d)
            pos = sum(x > 1e-9 for x in d)
            neg = sum(x < -1e-9 for x in d)
            p = sign_p(d)
            mean_d = sum(d) / len(d)
            fam_strs.append(
                f"{fmt_signed(mean_d)} [{fmt_signed(lo)}, {fmt_signed(hi)}], {pos}/{neg}, {fmt_p(p)}"
            )
        lines.append(f"{actor} & {cname} & {fam_strs[0]} & {fam_strs[1]} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])

    # ------------------------------------------------------------------
    # Table 4: Appendix Budget Sweep (16K / 28K / 64K)
    # ------------------------------------------------------------------
    lines.extend([
        "% ======================================================================",
        "% TABLE 4 (Appendix / Main Option): Context-window sweep (16K / 28K / 64K)",
        "% ======================================================================",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{BrowseComp-Plus context-window sweep ($n=100$ questions per cell). Each budget subtracts a 2,048-token reserve (enforced limits: 14,336, 26,624, and 63,488 tokens; 28K is the official CLM default). At 16K, search snippets and document reads are halved (256 / 4,096 tokens) so tool outputs fit. Cells show Accuracy (Limit Hits).}",
        r"\label{tab:budget_sweep}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{@{}llccc@{}}",
        r"\toprule",
        r"Actor & Condition & 16K (16,384) & 28K (default) & 64K (65,536) \\",
        r"\midrule",
    ])

    sweep = {"16K": (b16_acc, b16_wall), "28K": (bcp_acc, bcp_wall), "64K": (b64_acc, b64_wall)}
    for idx, actor in enumerate(("9B", "27B")):
        for cond, cname in (("clm_self", r"\texttt{clm\_self}"), ("mgr_fixed@27B", r"\texttt{mgr\_fixed@27B}")):
            cells = []
            for b in ("16K", "28K", "64K"):
                acc_d, wall_d = sweep[b]
                k = sum(acc_d[(actor, cond)].values())
                n = len(acc_d[(actor, cond)])
                wl = sum(wall_d[(actor, cond)].values())
                cells.append(f"{fmt_pct(k / n)} ({wl})")
            lines.append(f"{actor} & {cname} & " + " & ".join(cells) + r" \\")
        gaps = []
        for b in ("16K", "28K", "64K"):
            acc_d, _ = sweep[b]
            x, y = acc_d[(actor, "mgr_fixed@27B")], acc_d[(actor, "clm_self")]
            bb, cc, p = mcnemar(x, y)
            diff = sum(x.values()) / len(x) - sum(y.values()) / len(y)
            gaps.append(f"{round(diff * 100):+d} pts ($+${bb}/$-${cc}, {fmt_p(p)})")
        lines.append(f"{actor} & Manager $-$ Self & " + " & ".join(gaps) + r" \\")
        if idx == 0:
            lines.append(r"\midrule")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])

    # ------------------------------------------------------------------
    # Table 5: Appendix Compaction Timing & Edit Overhead
    # ------------------------------------------------------------------
    timing_rows = {}
    for line in TIMING_PATH.read_text().splitlines()[1:]:
        if not line.strip():
            continue
        cols = line.split("\t")
        timing_rows[(cols[0], cols[1], cols[2])] = cols

    lines.extend([
        "% ======================================================================",
        "% TABLE 5 (Appendix): Compaction timing and self-edit token overhead",
        "% ======================================================================",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Compaction timing and edit overhead across selected BrowseComp-Plus (\texttt{bcp}) and ContextBench (\texttt{cb}) runs from \texttt{analysis/timing/summary.tsv}. Fill is context tokens divided by the enforced budget at compaction; overhead share is edit-turn tokens divided by gross tokens freed.}",
        r"\label{tab:timing}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{@{}lllcccc@{}}",
        r"\toprule",
        r"Bench & Actor & Condition & Edited & Med.\ Fill & Add / Freed (Share) & Wall (0 edit) \\",
        r"\midrule",
    ])

    timing_keys = [
        ("bcp", "9B", "clm_self"),
        ("bcp", "9B", "clm_self_nonudge"),
        ("bcp", "9B", "clm_fixed"),
        ("bcp", "9B", "mgr_fixed@9B"),
        ("bcp", "9B", "mgr_fixed@27B"),
        ("bcp", "9B", "mgr_watch@27B"),
        ("bcp", "27B", "clm_self"),
        ("bcp", "27B", "clm_self_nonudge"),
        ("bcp", "27B", "clm_fixed"),
        ("bcp", "27B", "mgr_fixed@27B"),
        ("bcp", "27B", "mgr_watch@27B"),
        ("cb", "2B", "clm_self_noskill"),
        ("cb", "4B", "clm_self_noskill"),
        ("cb", "4B", "clm_fixed"),
        ("cb", "4B", "mgr_watch@27B"),
        ("cb", "9B", "clm_self_noskill"),
        ("cb", "9B", "mgr_watch@27B"),
        ("cb", "27B", "clm_self_noskill"),
        ("cb", "27B", "mgr_watch@27B"),
    ]

    last_bench = None
    for key in timing_keys:
        cols = timing_rows[key]
        bench, actor, cond = cols[0], cols[1], cols[2]
        if last_bench is not None and bench != last_bench:
            lines.append(r"\midrule")
        last_bench = bench
        eps = int(cols[3])
        eps_edit = int(cols[4])
        med_fill = f"{float(cols[8]) * 100:.1f}\\%" if cols[8] else "---"
        ov = cols[16]
        freed = cols[17]
        share = cols[19]
        if ov and freed and share:
            ov_str = f"{int(float(ov)):,} / {int(float(freed)):,} ({float(share) * 100:.1f}\\%)"
        else:
            ov_str = "---"
        wall_no_edit = int(cols[28])
        cond_tex = r"\texttt{" + cond.replace("_", r"\_") + "}"
        lines.append(f"{bench} & {actor} & {cond_tex} & {eps_edit}/{eps} & {med_fill} & {ov_str} & {wall_no_edit}/{eps} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])

    # ------------------------------------------------------------------
    # Table 6: Appendix Gemma 4 Pilot
    # ------------------------------------------------------------------
    lines.extend([
        "% ======================================================================",
        "% TABLE 6 (Appendix): Gemma 4 BrowseComp-Plus pilot (n = 5 questions)",
        "% ======================================================================",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Gemma 4 pilot on BrowseComp-Plus ($n=5$ questions per condition, using a Gemma-only fallback that parses a single markdown \texttt{bash} block when no native tool call is emitted). \texttt{gemma-4-12B-it} failed to emit any command in 60--85\% of turns in 4 of 5 episodes.}",
        r"\label{tab:gemma}",
        r"\small",
        r"\begin{tabular}{@{}llccc@{}}",
        r"\toprule",
        r"Actor & Condition & Correct / $n$ & Acc. [95\% Wilson CI] & Limit Hits \\",
        r"\midrule",
    ])

    for actor_raw, cond, label_a, label_c in [
        ("gemma-4-12B-it", "clm_self", r"\texttt{gemma-4-12B-it}", r"\texttt{clm\_self}"),
        ("gemma-4-12B-it", "mgr_fixed@G31B", r"\texttt{gemma-4-12B-it}", r"\texttt{mgr\_fixed@G31B}"),
        ("gemma-4-31B-it", "clm_self", r"\texttt{gemma-4-31B-it}", r"\texttt{clm\_self}"),
    ]:
        # load_bcp strips Qwen3.5- only, so gemma keys are intact
        d = g_acc[(actor_raw, cond)]
        k, n = sum(d.values()), len(d)
        lo, hi = wilson(k, n)
        wl = sum(g_wall[(actor_raw, cond)].values())
        lines.append(f"{label_a} & {label_c} & {k}/{n} & {fmt_pct(k / n)} [{round(lo * 100)}--{round(hi * 100)}\\%] & {wl}/{n} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])

    return "\n".join(lines)


def build_figure() -> None:
    bcp_acc, bcp_wall = load_bcp(TABLES_DIR / "bcp_final.tsv")
    b16_acc, b16_wall = load_bcp(TABLES_DIR / "bcp_b16k.tsv")
    b64_acc, b64_wall = load_bcp(TABLES_DIR / "bcp_b64k.tsv")
    cb_R = load_cb(TABLES_DIR / "cb_all.tsv")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.38), gridspec_kw={"width_ratios": [1.02, 1.08]})

    # Panel (a): Context-window sweep on BrowseComp-Plus
    budgets = ["16K", "28K\n(default)", "64K"]
    x = np.arange(len(budgets))
    sweep_data = [
        ("16K", b16_acc, b16_wall),
        ("28K", bcp_acc, bcp_wall),
        ("64K", b64_acc, b64_wall),
    ]

    def series(actor: str, cond: str) -> tuple[list[float], list[int]]:
        accs, hits = [], []
        for _lbl, a_d, w_d in sweep_data:
            d = a_d[(actor, cond)]
            accs.append(100.0 * sum(d.values()) / len(d))
            hits.append(sum(w_d[(actor, cond)].values()))
        return accs, hits

    s9_acc, s9_hit = series("9B", "clm_self")
    m9_acc, _m9_hit = series("9B", "mgr_fixed@27B")
    s27_acc, s27_hit = series("27B", "clm_self")
    m27_acc, _m27_hit = series("27B", "mgr_fixed@27B")

    # Okabe-Ito colors
    c_9b = "#0072B2"   # blue
    c_27b = "#D55E00"  # vermilion

    ax1.plot(x, m9_acc, "-o", color=c_9b, lw=1.8, ms=5, label=r"9B + 27B mgr")
    ax1.plot(x, s9_acc, "--o", color=c_9b, lw=1.5, ms=4.5, alpha=0.85, label=r"9B self")
    ax1.plot(x, m27_acc, "-s", color=c_27b, lw=1.8, ms=5, label=r"27B + 27B mgr")
    ax1.plot(x, s27_acc, "--s", color=c_27b, lw=1.5, ms=4.5, alpha=0.85, label=r"27B self")

    # Clean non-overlapping annotations: (xytext, ha) per budget index (16K, 28K, 64K)
    ann_m27 = [((0, 6), "center"), ((0, 6), "center"), ((0, 6), "center")]
    ann_m9 = [((0, -13), "center"), ((-7, -9), "right"), ((7, -2), "left")]
    ann_s27 = [((0, 6), "center"), ((0, -13), "center"), ((7, -2), "left")]
    ann_s9 = [((0, -12), "center"), ((0, -12), "center"), ((0, -13), "center")]

    for i in range(3):
        ax1.annotate(f"{m27_acc[i]:.0f}%", (x[i], m27_acc[i]), xytext=ann_m27[i][0], textcoords="offset points",
                     ha=ann_m27[i][1], fontsize=7.2, color=c_27b, fontweight="bold")
        ax1.annotate(f"{m9_acc[i]:.0f}%", (x[i], m9_acc[i]), xytext=ann_m9[i][0], textcoords="offset points",
                     ha=ann_m9[i][1], fontsize=7.2, color=c_9b, fontweight="bold")
        ax1.annotate(f"{s27_acc[i]:.0f}% ({s27_hit[i]})", (x[i], s27_acc[i]), xytext=ann_s27[i][0],
                     textcoords="offset points", ha=ann_s27[i][1], fontsize=6.8, color=c_27b)
        ax1.annotate(f"{s9_acc[i]:.0f}% ({s9_hit[i]})", (x[i], s9_acc[i]), xytext=ann_s9[i][0],
                     textcoords="offset points", ha=ann_s9[i][1], fontsize=6.8, color=c_9b)

    ax1.set_xticks(x)
    ax1.set_xticklabels(budgets)
    ax1.set_xlim(-0.38, 2.68)
    ax1.set_ylim(0, 96)
    ax1.set_ylabel("BrowseComp-Plus Accuracy (%)")
    ax1.set_title("(a) Context-Window Sweep (limit hits)", pad=6)
    ax1.yaxis.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", frameon=False, ncol=2, handlelength=1.8, columnspacing=0.9)

    # Panel (b): ContextBench Needle — When vs. How (2B–27B)
    actors = ["2B", "4B", "9B", "27B"]
    xb = np.arange(len(actors))
    w = 0.23
    gap = 0.255

    v_noskill = [cb_mean(cb_R, a, "clm_self_noskill", "Needle") for a in actors]
    v_fixed = [cb_mean(cb_R, a, "clm_fixed", "Needle") for a in actors]
    v_mgr27 = [cb_mean(cb_R, a, "mgr_watch@27B", "Needle") for a in actors]

    b1 = ax2.bar(xb - gap, v_noskill, width=w, color="#999999", label="Self (no recipe)")
    b2 = ax2.bar(xb, v_fixed, width=w, color="#E69F00", label="Harness-timed self")
    b3 = ax2.bar(xb + gap, v_mgr27, width=w, color="#009E73", label="27B mgr (watching)")

    for idx_b, bars in enumerate((b1, b2, b3)):
        for bar in bars:
            h = bar.get_height()
            dx = -1.8 if idx_b == 0 else (1.8 if idx_b == 2 else 0.0)
            ax2.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                         xytext=(dx, 2.5), textcoords="offset points", ha="center", va="bottom", fontsize=5.8)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(actors)
    ax2.set_ylim(0, 1.16)
    ax2.set_ylabel("ContextBench Needle Reward")
    ax2.set_title("(b) Disentangling When vs. How", pad=6)
    ax2.yaxis.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="upper left", frameon=False, handlelength=1.2, fontsize=7.0, labelspacing=0.22)

    plt.tight_layout(pad=0.6, w_pad=1.3)
    fig.savefig(OUT_DIR / "fig_results.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_results.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    tex = build_tables()
    (OUT_DIR / "tables.tex").write_text(tex)
    build_figure()
    print(f"Wrote {OUT_DIR / 'tables.tex'}")
    print(f"Wrote {OUT_DIR / 'fig_results.pdf'} and {OUT_DIR / 'fig_results.png'}")


if __name__ == "__main__":
    main()
