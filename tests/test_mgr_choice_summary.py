"""Tests for analysis/mgr_choice_summary.py."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import mgr_choice_summary


class MgrChoiceSummaryTests(unittest.TestCase):
    def test_summarize_counts_contextbench_and_bcp_episodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ep1 = root / "Qwen3.5-2B-BF16" / "mgr_choice@2B" / "needle_retention-K4-C24-s42"
            (ep1 / "harbor" / "trial" / "agent").mkdir(parents=True)
            (ep1 / "episode.json").write_text(
                json.dumps({"condition": "mgr_choice", "actor_model": "Qwen3.5-2B-BF16"})
            )
            (ep1 / "harbor" / "trial" / "agent" / "whenhow.json").write_text(
                json.dumps(
                    {
                        "events": [
                            {"kind": "help_probe", "label": "ASK"},
                            {"kind": "policy_request", "applied_edits": 1},
                            {"kind": "policy_request", "applied_edits": 0},
                        ]
                    }
                )
            )
            ep2 = root / "Qwen3.5-4B-BF16" / "mgr_choice@4B" / "q101"
            (ep2 / "harbor" / "trial" / "agent").mkdir(parents=True)
            (ep2 / "episode.json").write_text(
                json.dumps({"condition": "mgr_choice", "actor_model": "Qwen3.5-4B-BF16"})
            )
            (ep2 / "harbor" / "trial" / "agent" / "whenhow.json").write_text(
                json.dumps(
                    {
                        "events": [
                            {"kind": "help_probe", "label": "CONTINUE"},
                        ]
                    }
                )
            )
            rows = mgr_choice_summary.summarize([root])
        self.assertEqual(
            rows,
            [
                {
                    "task": "BrowseComp-Plus",
                    "actor": "4B",
                    "episodes": 1,
                    "ask_first": 0,
                    "any_request": 0,
                    "any_edit": 0,
                    "sessions": 0,
                    "sessions_with_edits": 0,
                },
                {
                    "task": "Needle Retention",
                    "actor": "2B",
                    "episodes": 1,
                    "ask_first": 1,
                    "any_request": 1,
                    "any_edit": 1,
                    "sessions": 2,
                    "sessions_with_edits": 1,
                },
            ],
        )


if __name__ == "__main__":
    unittest.main()
