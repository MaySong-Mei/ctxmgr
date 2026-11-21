"""Build bcp.tsv (input of bcp_an.py) from judged BrowseComp-Plus roots; stdlib only.

One row per judged episode: actor, condition tag, query id, judged correct, judged,
context-limit flag (the episode received the final-turn notice). No question, answer or
judge text is written.

Usage: python3 bcp_tsv.py OUT.tsv ROOT [ROOT ...]   (on a compute node)
"""

import json
import sys
from pathlib import Path


def rows(root: Path):
    for item in json.loads((root / "judged.json").read_text()):
        path = Path(item["path"])
        parts = path.parts
        i = max(k for k, p in enumerate(parts) if p.startswith(("Qwen3.5-", "gemma-4-")))
        actor, cond = parts[i], parts[i + 1]
        episode = (
            root.joinpath(*parts[i : i + 3]) if not path.is_absolute() else Path(*parts[: i + 3])
        )
        timing = episode / "harbor" / "trial" / "agent" / "timing.json"
        wall = 0
        if timing.exists():
            wall = int("budget_final_turn" in timing.read_text())
        yield [
            actor,
            cond,
            str(item["query_id"]),
            "true" if item.get("correct") else "false",
            "true" if item.get("judged") else "false",
            str(wall),
        ]


def main():
    out = Path(sys.argv[1])
    with out.open("w") as f:
        for root in sys.argv[2:]:
            for r in rows(Path(root)):
                f.write("\t".join(r) + "\n")
    print(sum(1 for _ in out.open()), "rows ->", out)


if __name__ == "__main__":
    main()
