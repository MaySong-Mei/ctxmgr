"""Exact span round trips and native CLM gate integration (when installed)."""

import asyncio
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

TEST_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TEST_DIR.parent / "src"))
sys.path.insert(0, str(TEST_DIR))
from ctxmgr.harness.span_store import SpanStore


class SpanStoreTests(unittest.TestCase):
    def setUp(self):
        self.store = SpanStore()
        self.text = (
            "[[CTX_TURN 1 role=user]]\nkeep  data\n α β\nkeep also\nlast"
            "\n\n[[CTX_TURN 2 role=tool]]\na\nb\n\nc\n"
        )

    def test_keep_archive_and_restore_exact(self):
        plan = self.store.plan("KEEP", ["1:1,3", "2:1-2,4"], self.text)
        self.assertEqual(self.store.archive, {})  # native gate has not accepted
        self.assertEqual(list(plan.added.values()), [" α β\n", "last", "\n"])
        self.assertIn("keep  data", plan.text)
        self.store.commit(plan)
        restored = self.store.plan("RESTORE", list(plan.added), plan.text)
        self.assertEqual(restored.text, self.text)
        self.assertIn("α β", self.store.read_only("FIND", ["β"], plan.text))

    def test_requests_are_atomic_and_ranges_validated(self):
        for selectors in (["2:1", "9:1"], ["2:9"], ["1:2-1"], ["2:0"], ["1:2", "1:3"]):
            with self.assertRaises(ValueError):
                self.store.plan("ARCHIVE", selectors, self.text)
            self.assertEqual(self.store.archive, {})

    def test_archive_all_and_relist_without_nested_placeholders(self):
        orig = self.store.plan("ARCHIVE", ["2:*"], self.text)
        self.store.commit(orig)
        self.assertEqual(self.store.plan("ARCHIVE", ["2:*"], orig.text).added, {})
        self.assertEqual(self.store.read_only("READ", ["A1"], orig.text), "a\nb\n\nc\n")
        self.assertIn("2 tool: 1 lines", self.store.read_only("LIST", [], orig.text))
        self.assertEqual(self.store.plan("RESTORE", ["A1"], orig.text).text, self.text)

    def test_missing_or_ambiguous_restore_rejected(self):
        plan = self.store.plan("ARCHIVE", ["1:1"], self.text)
        self.store.commit(plan)
        for body in (self.text, plan.text + "\n" + self.store.marker("A1")):
            with self.assertRaises(ValueError):
                self.store.plan("RESTORE", ["A1"], body)
        with self.assertRaises(ValueError):
            SpanStore().plan("RESTORE", ["A1"], plan.text)


@unittest.skipUnless(importlib.util.find_spec("clm_contextbench"), "needs native envs/clm")
class SpanNativeTests(unittest.TestCase):
    def setUp(self):
        from ctxmgr.harness import span_editor
        # Use the same fake Harbor sandbox and native response shape as existing CLM tests.
        from test_whenhow import FakeEnvironment, conversation, response

        self.impl = span_editor
        self.environment = FakeEnvironment()
        self.conversation = conversation
        self.response = response
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def make(self, cls, **kwargs):
        agent = cls(logs_dir=Path(self.tmp.name), model_name="openai/actor",
                    api_base="http://127.0.0.1:1/v1", skill="none", **kwargs)
        agent._live = self.conversation()
        return agent

    def test_actor_gate_and_retrieval(self):
        agent = self.make(self.impl.SpanFixedStream)
        ctx, env, live = agent._ctx, self.environment, agent._live
        self.assertIsInstance(ctx, self.impl.SpanContextEnv)
        def step(cmd):
            return asyncio.run(ctx.step(cmd, live, environment=env))
        self.assertFalse(step("ctxspan ARCHIVE 3:*").ctx_changed)
        asyncio.run(agent.before_iteration(env))
        self.assertFalse(step("DELETE_FILLER").ctx_changed)
        self.assertTrue(step("ctxspan ARCHIVE 3:*").ctx_changed)
        self.assertEqual(len(ctx.store.archive), 1)
        self.assertIn("A1", step("ctxspan FIND 'lorem'").stdout_block)
        self.assertIn("task instruction", live[1]["content"])
        self.assertEqual(agent.summary()["n_span_edits_applied"], 1)

    def test_manager_restrictions_and_cost_events(self):
        agent = self.make(self.impl.SpanManagedStream, manager_mode="fixed")
        replies = [self.response("", "ls /tmp"), self.response("", "ctxspan ARCHIVE 3:*"),
                   self.response("DONE")]
        with patch.object(agent, "_manager_completion", AsyncMock(side_effect=replies)):
            asyncio.run(agent.before_iteration(self.environment))
        self.assertEqual(agent.summary()["n_manager_calls"], 3)
        self.assertEqual(agent.summary()["n_span_edits_applied"], 1)
        self.assertFalse(agent._ctx.peer_window)
        self.assertEqual(agent.summary()["span_operations"][0]["action"], "nonspan")
        self.assertFalse(self.environment.commands)


if __name__ == "__main__":
    unittest.main()
