"""Summarize `mgr_choice` help-request and edit counts from `whenhow.json` logs."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


def _task_name(episode_dir: Path) -> str:
    name = episode_dir.name
    if name.startswith("needle_retention-"):
        return "Needle Retention"
    if name.startswith("kv_store-"):
        return "KV Store"
    return "BrowseComp-Plus"


def summarize(roots: list[Path]) -> list[dict[str, object]]:
    """Aggregate Table 9 metrics grouped by (task, actor)."""
    counts: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for root in roots:
        for wh_path in sorted(root.rglob("whenhow.json")):
            ep_dir = wh_path
            while ep_dir != root and not (ep_dir / "episode.json").is_file():
                ep_dir = ep_dir.parent
            if ep_dir == root:
                continue
            meta = json.loads((ep_dir / "episode.json").read_text())
            if meta.get("condition") != "mgr_choice":
                continue
            actor = str(meta.get("actor_model", "")).replace("Qwen3.5-", "").replace("-BF16", "")
            task = _task_name(ep_dir)
            events = json.loads(wh_path.read_text()).get("events") or []
            probes = [e for e in events if e.get("kind") == "help_probe"]
            sessions = [e for e in events if e.get("kind") == "policy_request"]
            edited_sessions = sum(1 for s in sessions if (s.get("applied_edits") or 0) > 0)
            row = counts[(task, actor)]
            row["episodes"] += 1
            row["ask_first"] += int(bool(probes and probes[0].get("label") == "ASK"))
            row["any_request"] += int(bool(sessions))
            row["any_edit"] += int(edited_sessions > 0)
            row["sessions"] += len(sessions)
            row["sessions_with_edits"] += edited_sessions
    return [{"task": task, "actor": actor, **vals} for (task, actor), vals in sorted(counts.items())]


def main(argv: list[str] | None = None) -> int:
    roots = [Path(p) for p in (argv if argv is not None else sys.argv[1:])]
    if not roots:
        print("usage: uv run python analysis/mgr_choice_summary.py RUN_ROOT...", file=sys.stderr)
        return 2
    print("task\tactor\task_first\tany_request\tany_edit\tsessions_with_edits")
    for row in summarize(roots):
        n = row["episodes"]
        print(
            f"{row['task']}\t{row['actor']}\t{row['ask_first']}/{n}\t"
            f"{row['any_request']}/{n}\t{row['any_edit']}/{n}\t"
            f"{row['sessions_with_edits']}/{row['sessions']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
