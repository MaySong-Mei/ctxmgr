"""Native factory integration for the help suite, with no GPU or benchmark data download."""

import argparse
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ctxmgr.bcp import judge
from ctxmgr.harness.help_settings import configure_value_checkpoint, job_suffix, probe_kwargs
from ctxmgr.harness.help_value import assigned_fraction

HAVE_CLM = importlib.util.find_spec("clm_harness") is not None


class NativeWiringTests(unittest.TestCase):
    def test_manifest_seed_and_order(self):
        with patch.dict(os.environ, {"HELP_SEED": "7", "HELP_JOB_TAG": "j7-2"}):
            self.assertEqual(job_suffix(), "-j7-2")
            cfg = probe_kwargs("mgr_choice", "R1000-s42")
            self.assertEqual(cfg, probe_kwargs("mgr_random", "R1000-s42"))
            self.assertNotEqual(
                cfg["help_seed"], probe_kwargs("mgr_sham", "R1000-s43")["help_seed"]
            )
            self.assertEqual({}, probe_kwargs("mgr_fixed", "R1000-s42"))
        for arm in ("mgr_fork_ask", "mgr_fork_wait", "mgr_learned"):
            with patch.dict(os.environ, {}, clear=True):
                configure_value_checkpoint(arm, "47", "bcp:47")
                self.assertEqual(os.environ["CTXMGR_HELP_GROUP"], "bcp:47")
                self.assertEqual(float(os.environ["CTXMGR_HELP_FRACTION"]), assigned_fraction("47"))

    @unittest.skipUnless(HAVE_CLM, "requires pinned CLM environment")
    def test_actor_and_manager_dispatch_matches_each_benchmark(self):
        from ctxmgr.bcp import agent, suite
        from ctxmgr.harness import clm_upstream as cb
        from ctxmgr.harness import whenhow_suite

        args = argparse.Namespace(
            question_id="q42",
            model="actor",
            manager_model="manager",
            base_url="local",
            manager_base_url="other",
            search_url="search",
        )
        for name in set(agent.CONDITIONS) & set(cb.MANAGER_MODES):
            with self.subTest(name=name), patch.dict(os.environ, {"BCP_BUDGET": "16384"}):
                _, kwargs = agent.agent_kwargs(name, args)
                self.assertEqual(kwargs["manager_mode"], cb.MANAGER_MODES[name])
                self.assertEqual(suite.tag(name, "2B", "27B"), f"{name}@27B")
                self.assertEqual(kwargs["manager_api_base"], "other")
                self.assertEqual(kwargs["context_budget_tokens"], 16384)
                self.assertEqual(
                    whenhow_suite.plan("2B", "27B", 63, (name,))[0]["tag"], f"{name}@27B"
                )
        with patch.dict(os.environ, {"BCP_BUDGET": "16384"}):
            for name in agent.CONDITIONS:
                self.assertEqual(agent.agent_kwargs(name, args)[1]["context_budget_tokens"], 16384)

    @unittest.skipUnless(HAVE_CLM, "requires native dependencies")
    def test_official_grid_and_extra_families(self):
        from contextbench import run
        from contextbench.oracle import OracleAgent

        from ctxmgr.harness import whenhow_suite
        from ctxmgr.tasks.official_extension import generate_instance, score_run

        official = whenhow_suite.levels_for("official")
        self.assertEqual(len(official), 32)
        self.assertEqual(len(whenhow_suite.levels_for("group")), 4)
        for family, level in (("sudoku_sketchpad", "t4"), ("log_triage", "L160")):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as tmp:
                instance, out = Path(tmp) / "instance", Path(tmp) / "results"
                generate_instance(family, level, 42, instance)
                result = run(OracleAgent(instance), instance, out_dir=out)
                self.assertEqual(result["reward"], 1)
                scored = score_run(instance, out)
                self.assertEqual(scored["official"]["reward"], 1)
                self.assertEqual(scored["official"]["graded_from"], "snapshots")

    def test_malformed_cache_and_api_envelope_are_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "actor" / "mgr_fixed" / "q1"
            out.mkdir(parents=True)
            (out / "episode.json").write_text(
                json.dumps({"query_id": "1", "terminated_by": "finished"})
            )
            (out / "answer.txt").write_text("blue")
            (root / "questions.jsonl").write_text(
                json.dumps({"query_id": "1", "query": "color", "answer": "blue"})
            )
            cache = out / "judge.json"
            cache.write_text(json.dumps({"query_id": "1", "judged": False, "correct": False}))
            with patch.object(judge, "ask", side_effect=KeyError("missing content")):
                rows = judge.judge_root(root, root, "", "judge", "test")
                self.assertFalse(judge.resolved(rows[0]))
            with patch.object(judge, "ask", return_value="correct: yes") as server:
                rows = judge.judge_root(root, root, "", "judge", "test")
                self.assertTrue(rows[0]["correct"])
                judge.judge_root(root, root, "", "judge", "test")
                server.assert_called_once()
