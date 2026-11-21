"""When do agents compact? Aggregate timing of context management events.

Walks run roots and, for every episode, records each context-management event with the
context fill (tokens / enforced budget) at which it happened:

* self_edit      an actor edit that changed its context (``ctx_synced`` in timing.json)
* self_failed    an actor command that touched the context file but changed nothing
* trigger        a harness compaction trigger (clm_fixed, mgr_fixed)
* request        an actor's REQUEST_COMPACTION (mgr_request)
* mgr_edit       a manager call that applied at least one edit
* mgr_declined   a watching manager that answered NOT_NOW, or a call with no applied edit
* nudge          a budget nudge from the CLM harness
* wall           the first context-limit event (rollback, final turn or stop)

For self edits it also estimates the edit turn's own cost: the tokens the editing turn
(its reasoning, command and tool result) adds back to the actor's context, from the
next per-call snapshot. Token counts are the harness's o200k counts; the char-to-token
ratio of each snapshot converts the edit turn's characters, so overhead is approximate.

Writes only numbers (no prompts, commands, questions or answers):
``events.tsv`` (one row per event) and ``summary.tsv`` (per benchmark, actor, condition).

Usage: python3 compaction_timing.py OUT_DIR ROOT [ROOT ...]   (stdlib only)
"""

from __future__ import annotations

import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

LIMIT = {"bcp": 26624, "cb": 30720}  # enforced budget (strict target) per benchmark
WALL_KEYS = ("budget_rollback_retry", "budget_final_turn", "budget_stop")
NUDGE_RESPONSE_CALLS = 3  # a self edit within this many actor calls counts as a response


def episode_dirs(root: Path):
    for timing in root.rglob("timing.json"):
        agent = timing.parent
        parts = agent.resolve().parts
        if "_moved_for_rerun" in parts or not (agent / "context_snapshots").is_dir():
            continue
        idx = [i for i, p in enumerate(parts) if p.startswith(("Qwen3.5-", "gemma-4-"))]
        if not idx or len(parts) < idx[-1] + 3:
            continue
        i = idx[-1]
        yield (
            agent,
            parts[i].replace("Qwen3.5-", "").replace("-BF16", ""),
            parts[i + 1],
            parts[i + 2],
        )


def _chars(msg: dict) -> int:
    n = len(str(msg.get("content") or "")) + len(str(msg.get("reasoning_content") or ""))
    for tc in msg.get("tool_calls") or []:
        fn = (tc or {}).get("function") or {}
        n += len(str(fn.get("arguments") or "")) + len(str(fn.get("name") or ""))
    return n


def _snapshots(agent: Path):
    snaps = []
    for f in sorted((agent / "context_snapshots").glob("turn-*.json")):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if d.get("kind") != "agent":
            continue
        msgs = d.get("messages") or []
        total = sum(_chars(m) for m in msgs) or 1
        # Characters of the newest assistant turn and its tool result (the edit turn
        # when the previous call edited), and of anything appended after them.
        last_a = max((i for i, m in enumerate(msgs) if m.get("role") == "assistant"), default=None)
        turn_chars = tail_chars = 0
        if last_a is not None:
            turn_chars = _chars(msgs[last_a])
            j = last_a + 1
            if j < len(msgs) and msgs[j].get("role") == "tool":
                turn_chars += _chars(msgs[j])
                j += 1
            tail_chars = sum(_chars(m) for m in msgs[j:])
        snaps.append((d.get("step", 0), int(d.get("tokens") or 0), turn_chars, tail_chars, total))
    snaps.sort()
    return snaps


def analyse(args):
    agent, actor, cond, episode = args
    bench = "bcp" if episode.startswith("q") else "cb"
    family = "bcp" if bench == "bcp" else episode.split("-")[0]
    limit = LIMIT[bench]
    base = {"bench": bench, "family": family, "actor": actor, "cond": cond, "episode": episode}
    rows = []
    try:
        timing = json.loads((agent / "timing.json").read_text())
    except (OSError, ValueError):
        return rows, {**base, "ok": 0}
    snaps = _snapshots(agent)
    calls = [t for t in timing if "llm_s" in t]
    n = min(len(calls), len(snaps))
    aligned = len(calls) == len(snaps)

    def fill(tokens):
        return round(tokens / limit, 4) if tokens is not None else ""

    # Actor-side events, in call order.
    call_tokens = [snaps[k][1] for k in range(n)]
    edit_calls = []
    for k in range(n):
        t = calls[k]
        if t.get("ctx_synced") or (t.get("ctx_touched") and not t.get("ctx_synced")):
            before = call_tokens[k]
            row = {
                **base,
                "kind": "self_edit" if t.get("ctx_synced") else "self_failed",
                "call": k,
                "tokens_before": before,
                "fill_before": fill(before),
            }
            if k + 1 < len(snaps):
                _, nxt, turn_c, tail_c, total_c = snaps[k + 1]
                ratio = nxt / total_c
                overhead = round(turn_c * ratio)
                after_edit = max(nxt - overhead - round(tail_c * ratio), 0)
                row.update(
                    tokens_next=nxt,
                    fill_after=fill(nxt),
                    overhead=overhead,
                    gross_freed=before - after_edit if t.get("ctx_synced") else 0,
                    net_freed=before - nxt,
                )
            rows.append(row)
            if t.get("ctx_synced"):
                edit_calls.append(k)

    # Nudges and the wall: map timing entries to the actor call they precede.
    k = 0
    wall_seen = False
    for t in timing:
        if "llm_s" in t:
            k += 1
            continue
        tok = t.get("tokens")
        if "context_budget_nudge" in t:
            responded = any(k <= e < k + NUDGE_RESPONSE_CALLS for e in edit_calls)
            rows.append(
                {
                    **base,
                    "kind": "nudge",
                    "call": k,
                    "tokens_before": tok,
                    "fill_before": fill(tok),
                    "nudge": t.get("context_budget_nudge"),
                    "responded": int(responded),
                }
            )
        if not wall_seen and any(w in t for w in WALL_KEYS):
            wall_seen = True
            rows.append(
                {
                    **base,
                    "kind": "wall",
                    "call": k,
                    "tokens_before": tok,
                    "fill_before": fill(tok),
                    "edits_before_wall": sum(1 for e in edit_calls if e < k),
                }
            )

    # Harness and manager events (whenhow.json).
    wh = agent / "whenhow.json"
    if wh.exists():
        try:
            events = json.loads(wh.read_text()).get("events") or []
        except (OSError, ValueError):
            events = []
        for ev in events:
            kind = ev.get("kind")
            b, a = ev.get("tokens_before"), ev.get("tokens_after")
            row = {
                **base,
                "tokens_before": b,
                "fill_before": fill(b),
                "tokens_next": a if a is not None else "",
                "fill_after": fill(a),
            }
            if kind == "harness_trigger":
                rows.append({**row, "kind": "trigger"})
            if kind == "actor_request":
                rows.append({**row, "kind": "request"})
            if "calls" in ev:  # a manager session ran
                applied = int(ev.get("applied_edits") or 0)
                rows.append(
                    {
                        **row,
                        "kind": "mgr_edit" if applied else "mgr_declined",
                        "declined": int(bool(ev.get("declined"))),
                        "net_freed": (b - a) if (b is not None and a is not None) else "",
                    }
                )
    ep = {
        **base,
        "ok": 1,
        "aligned": int(aligned),
        "n_calls": len(calls),
        "peak_fill": fill(max(call_tokens) if call_tokens else 0),
        "hit_wall": int(wall_seen),
    }
    return rows, ep


def q(values, p):
    v = sorted(values)
    if not v:
        return ""
    i = min(len(v) - 1, max(0, round(p * (len(v) - 1))))
    return round(v[i], 3)


BINS = [
    (0, 0.4, "<40%"),
    (0.4, 0.6, "40-60%"),
    (0.6, 0.8, "60-80%"),
    (0.8, 1.0, "80-100%"),
    (1.0, 99, ">=100%"),
]


def summarise(rows, eps):
    groups = {}
    for e in eps:
        if e.get("ok"):
            groups.setdefault((e["bench"], e["actor"], e["cond"]), {"eps": [], "rows": []})[
                "eps"
            ].append(e)
    for r in rows:
        key = (r["bench"], r["actor"], r["cond"])
        if key in groups:
            groups[key]["rows"].append(r)
    out = []
    for (bench, actor, cond), g in sorted(groups.items()):
        R = g["rows"]
        n_ep = len(g["eps"])
        comp_kinds = ("self_edit", "mgr_edit")
        comps = [r for r in R if r["kind"] in comp_kinds and r["fill_before"] != ""]
        first = {}
        for r in comps:
            first.setdefault(r["episode"], r["fill_before"])
        fills = [r["fill_before"] for r in comps]
        selfs = [r for r in R if r["kind"] == "self_edit" and r.get("overhead") is not None]
        nudges = [r for r in R if r["kind"] == "nudge"]
        walls = [r for r in R if r["kind"] == "wall"]
        reqs = [r for r in R if r["kind"] == "request"]
        mgr = [r for r in R if r["kind"] in ("mgr_edit", "mgr_declined")]
        row = {
            "bench": bench,
            "actor": actor,
            "cond": cond,
            "episodes": n_ep,
            "eps_with_compaction": len(first),
            "compactions": len(comps),
            "first_fill_median": q(list(first.values()), 0.5),
            "fill_p25": q(fills, 0.25),
            "fill_median": q(fills, 0.5),
            "fill_p75": q(fills, 0.75),
        }
        for lo, hi, name in BINS:
            row[f"share_{name}"] = (
                round(sum(lo <= f < hi for f in fills) / len(fills), 3) if fills else ""
            )
        row.update(
            {
                "self_failed": sum(r["kind"] == "self_failed" for r in R),
                "self_overhead_median": q([r["overhead"] for r in selfs], 0.5),
                "self_gross_freed_median": q([r["gross_freed"] for r in selfs], 0.5),
                "self_net_freed_median": q([r["net_freed"] for r in selfs], 0.5),
                "self_overhead_share": round(
                    sum(r["overhead"] for r in selfs)
                    / max(sum(max(r["gross_freed"], 1) for r in selfs), 1),
                    3,
                )
                if selfs
                else "",
                "self_net_negative": sum(r["net_freed"] <= 0 for r in selfs),
                "requests": len(reqs),
                "request_fill_median": q(
                    [r["fill_before"] for r in reqs if r["fill_before"] != ""], 0.5
                ),
                "mgr_calls": len(mgr),
                "mgr_declined": sum(r["kind"] == "mgr_declined" for r in mgr),
                "nudges": len(nudges),
                "nudge_response_rate": round(sum(r["responded"] for r in nudges) / len(nudges), 3)
                if nudges
                else "",
                "eps_hit_wall": len(walls),
                "wall_with_no_prior_edit": sum(r.get("edits_before_wall", 0) == 0 for r in walls),
                "wall_fill_median": q(
                    [r["fill_before"] for r in walls if r["fill_before"] not in ("", None)], 0.5
                ),
                "misaligned_eps": sum(1 - e["aligned"] for e in g["eps"]),
            }
        )
        out.append(row)
    return out


def write(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    jobs = [j for root in sys.argv[2:] for j in episode_dirs(Path(root))]
    rows, eps = [], []
    with ProcessPoolExecutor(max_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as ex:
        for r, e in ex.map(analyse, jobs, chunksize=8):
            rows.extend(r)
            eps.append(e)
    write(out / "events.tsv", rows)
    write(out / "episodes.tsv", eps)
    write(out / "summary.tsv", summarise(rows, eps))
    print(f"{len(eps)} episodes, {len(rows)} events -> {out}")


if __name__ == "__main__":
    main()
