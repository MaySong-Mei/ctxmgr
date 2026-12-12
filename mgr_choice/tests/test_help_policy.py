"""Check the actor-choice schedule, controls, and optional native CLM integration."""

import asyncio
import copy
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctxmgr.harness.help_policy import HelpPolicy, parsed_label, probe_messages


class HelpPolicyTests(unittest.TestCase):
    def test_identical_growth_schedule_positive_growth_and_caps(self):
        for mode in ("choice", "sham", "random"):
            policy = HelpPolicy(mode, growth=10, max_probes=2)
            self.assertEqual(
                [policy.checkpoint(n) for n in [50, 54, 52, 57, 64, 64, 74, 174]],
                [False, False, False, False, True, False, True, False],
            )

    def test_session_cap_keeps_probe_opportunities(self):
        choice = HelpPolicy("choice", growth=10, max_calls=1)
        self.assertFalse(choice.checkpoint(0))
        self.assertTrue(choice.checkpoint(10))
        self.assertEqual(choice.select("ASK"), (True, None))
        choice.after_edit(3)
        self.assertFalse(choice.checkpoint(12))
        self.assertTrue(choice.checkpoint(13))
        self.assertEqual(choice.select("ASK"), (False, None))
        self.assertEqual(choice.sessions, 1)
        self.assertEqual(choice.probes, 2)

    def test_control_and_random_ignore_actor_choice(self):
        self.assertEqual(HelpPolicy("sham").select("ASK"), (False, None))
        a = HelpPolicy("random", random_rate=0.6, seed=741)
        b = HelpPolicy("random", random_rate=0.6, seed=741)
        self.assertEqual([a.select("ASK") for _ in range(10)],
                         [b.select("CONTINUE") for _ in range(10)])
        self.assertTrue(HelpPolicy("random", random_rate=1).select("CONTINUE")[0])
        self.assertFalse(HelpPolicy("random", random_rate=0).select("ASK")[0])

    def test_no_live_message_changes_and_label_order(self):
        live = [{"role": "system", "content": "Act"}, {"role": "user", "content": "t"}]
        old = copy.deepcopy(live)
        first = probe_messages(live, 8, 32, "ask_first")
        second = probe_messages(live, 8, 32, "continue_first")
        first[1]["content"] = "SDK rewrote history"
        self.assertEqual(live, old)
        self.assertIn("8 of 32", first[-1]["content"])
        self.assertLess(first[-1]["content"].index("ASK"), first[-1]["content"].index("CONTINUE"))
        self.assertLess(second[-1]["content"].index("CONTINUE"), second[-1]["content"].index("ASK"))
        self.assertEqual(parsed_label(" ASK\n"), "ASK")
        self.assertIsNone(parsed_label("I would ASK"))
        self.assertIsNone(parsed_label(None))

    def test_actual_readout_accounts_for_sham_and_logs_failure(self):
        reply = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ASK"))], usage=True
        )
        live = [{"role": "system", "content": "original"}]
        for mode, expected in (("choice", True), ("sham", False), ("random", False)):
            policy = HelpPolicy(mode, growth=1, random_rate=0)
            events = []
            policy.checkpoint(1)
            self.assertTrue(policy.checkpoint(2))
            ok = asyncio.run(policy.readout(
                live=live, tokens=2, limit=10, complete=AsyncMock(return_value=reply),
                usage_of=lambda _: {"prompt_tokens": 13, "completion_tokens": 1}, events=events,
            ))
            self.assertEqual(ok, expected)
            self.assertTrue(events[0]["valid"])
            self.assertEqual(events[0]["prompt_tokens"], 13)
            self.assertEqual(events[0]["selected_editor"], expected)
            self.assertEqual(events[0]["checkpoint"], 1)
            self.assertEqual(len(live), 1)
            with self.assertRaises(ConnectionError):
                asyncio.run(policy.readout(
                    live=live, tokens=3, limit=10, complete=AsyncMock(side_effect=ConnectionError),
                    usage_of=lambda _: {}, events=events,
                ))
            self.assertEqual(events[-1]["error"], "ConnectionError")
            self.assertFalse(events[-1]["selected_editor"])

    def test_invalid_config(self):
        for kwargs in ({"growth": 0}, {"max_calls": -1}, {"max_probes": 0},
                       {"random_rate": float("nan")}, {"prompt_order": "random"}):
            with self.assertRaises(ValueError):
                HelpPolicy("choice", **kwargs)


@unittest.skipUnless(importlib.util.find_spec("clm_contextbench"), "needs pinned CLM runtime")
class NativeHelpTests(unittest.TestCase):
    def test_decision_dispatch_and_accounting(self):
        from ctxmgr.harness.clm_whenhow import ManagedStream

        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ASK"))],
            usage=SimpleNamespace(prompt_tokens=20, completion_tokens=1,
                                  prompt_tokens_details=SimpleNamespace(cached_tokens=8)),
        )
        for mode, calls in (("choice", 1), ("sham", 0), ("random", 0)):
            with tempfile.TemporaryDirectory() as tmp:
                agent = ManagedStream(
                    logs_dir=Path(tmp), model_name="openai/testactor", skill="none",
                    manager_mode=mode, help_growth_tokens=10, help_random_rate=0,
                )
                agent._live = [{"role": "system", "content": "system"},
                               {"role": "user", "content": "input"}]
                with patch.object(agent, "_tokens", side_effect=[5, 20]), \
                     patch.object(agent, "_help_completion", AsyncMock(return_value=response)), \
                     patch.object(agent, "manage", AsyncMock(return_value=8)) as edit:
                    asyncio.run(agent.before_iteration(None))
                    asyncio.run(agent.before_iteration(None))
                self.assertEqual(edit.await_count, calls)
                self.assertEqual(agent.summary()["n_help_probes"], 1)
                self.assertEqual(agent.summary()["help_probe_prompt_tokens"], 20)
                self.assertEqual(agent.summary()["help_probe_cached_tokens"], 8)
                self.assertEqual(agent.summary()["n_help_sessions"], calls)
                self.assertEqual(agent.events[0]["label"], "ASK")
                self.assertEqual(len(agent._live), 2)
