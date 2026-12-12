import contextlib
import importlib.util
import io
import os
import shutil
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ctxmgr.harness.help_value import FEATURES, ValuePolicy, assigned_fraction


SCRIPT = Path(__file__).resolve().parents[1] / "analysis" / "train_help_value.py"
spec = importlib.util.spec_from_file_location("train_help_value", SCRIPT)
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)


class HelpValueTest(unittest.TestCase):
    def test_once_identical_before_action(self):
        messages = [{"role": "assistant", "content": "look up key"}]
        decisions = []
        for mode in ("fork_ask", "fork_wait"):
            policy = ValuePolicy(mode, .60)
            self.assertIsNone(policy.observe(tokens=10, budget=100, messages=messages))
            event = policy.observe(tokens=65, budget=100, messages=messages)
            decisions.append(event)
            self.assertIsNone(policy.observe(tokens=99, budget=100, messages=messages))
        self.assertEqual([x["action"] for x in decisions], ["ASK", "WAIT"])
        self.assertEqual(decisions[0]["features"], decisions[1]["features"])
        self.assertEqual(decisions[0]["features"]["latest_growth"], .55)
        self.assertEqual(decisions[0]["context_sha256"], decisions[1]["context_sha256"])
        self.assertIn(assigned_fraction("one-id"), (.45, .60, .75))

    def test_model_rejects_bad_or_stale_features(self):
        with self.assertRaises(ValueError):
            ValuePolicy("learned", .6, {"features": ["future_answer"]})
        base = {"version": 1, "features": list(FEATURES)}
        with self.assertRaises(ValueError):
            ValuePolicy("learned", .6, dict(base, utility_difference_weights=[math.nan] * 5))
        for w, action in [(1, "ASK"), (0, "WAIT"), (-2, "WAIT")]:
            model = dict(base, utility_difference_weights=[w, 0, 0, 0, 0])
            policy = ValuePolicy("learned", .6, model)
            self.assertEqual(policy.observe(tokens=100, budget=100, messages=[])["action"], action)

    def test_full_episode_real_file_join_and_no_imputation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = []
            for seed in range(40, 50):
                for arm in ("ask", "wait"):
                    name = f"mgr_fork_{arm}"
                    rel = f"cb/{name}/seed{seed}"
                    directory = root / rel
                    logs = directory / "harbor" / "trial" / "agent"
                    logs.mkdir(parents=True)
                    manifest.append({"benchmark": "cb", "condition": name, "actor": "4B",
                                     "manager": "27B", "budget": 32768, "instance_id": f"i{seed}",
                                     "tag": name + "@27B", "family": "needle_retention", "level": "K4-C24",
                                     "seed": seed, "output": rel})
                    (directory / "episode.json").write_text(json.dumps({
                        "terminated_by": "done", "actor_model": "Qwen3.5-4B-BF16",
                        "manager_model": "Qwen3.5-27B-BF16", "budget": 32768, "condition": name,
                        "family": "needle_retention", "level": "K4-C24", "seed": seed
                    }))
                    (directory / "score.json").write_text(json.dumps({
                        "official": {"reward": int((arm == "ask") == bool(seed % 2))}
                    }))
                    (logs / "usage.json").write_text(json.dumps({
                        "prompt_tokens": 900, "completion_tokens": 100, "cached_tokens": 100
                    }))
                    policy = ValuePolicy(f"fork_{arm}", .6)
                    event = policy.observe(tokens=60, budget=100, messages=[])
                    event["features"]["repeat_tool_fraction"] = float(seed % 2)
                    activated = arm == "ask"
                    summary = {"manager_prompt_tokens": int(activated)*2000,
                               "manager_completion_tokens": int(activated)*100,
                               "manager_cached_tokens": 0, "n_manager_calls": int(activated)}
                    events = [event]
                    if activated:
                        events.append({"kind": "help_value_edit", "applied_edits": 1, "calls": [
                            {"prompt_tokens": 2000, "completion_tokens": 100, "cached_tokens": 0}
                        ]})
                    (logs / "whenhow.json").write_text(json.dumps({"summary": summary, "events": events}))
            (root / "episodes.jsonl").write_text("\n".join(map(json.dumps, manifest)))
            rows = train.collect(root, "cb", "4B", "27B", 32768)
            learned, report = train.analyze(rows[:12], rows[12:], .01, .01)
            self.assertEqual(len(learned), len(FEATURES) + 1)
            self.assertEqual(report["development"]["learned"]["reward"], 1)
            self.assertEqual(report["development"]["always_wait"]["reward"], .5)
            self.assertAlmostEqual(report["development"]["always_ask"]["total_pf"],
                                   .0072 + .1134)
            with self.assertRaises(ValueError):
                train.analyze(rows, rows[12:], .01, .01)
            with contextlib.redirect_stdout(io.StringIO()):
                train.main([
                    "--run", str(root), "--benchmark", "cb", "--actor", "4B",
                    "--manager", "27B", "--budget", "32768", "--penalty-per-pf", "0.01",
                    "--policy", str(root / "learned.json"), "--fill-policy", str(root / "fill.json"),
                ])
            with patch.dict(os.environ, {"CTXMGR_HELP_POLICY_PATH": str(root / "learned.json"),
                                         "CTXMGR_HELP_GROUP": "cb-seed:40"}):
                with self.assertRaisesRegex(ValueError, "was used"):
                    ValuePolicy.from_env("learned")
            online_roots = []
            for name in ("learned", "fill"):
                new = root / f"online-{name}"
                new.mkdir()
                online_roots.append(new)
                shutil.copyfile(root / f"{name}.json", new / "policy.json")
                online = []
                model = json.loads((new / "policy.json").read_text())
                for item in manifest:
                    if item["seed"] > 42:
                        continue
                    seed = item["seed"] + 50
                    tool = {"role": "assistant", "tool_calls": [{"function": {"name": "read"}}]}
                    event = ValuePolicy("learned", .6, model).observe(
                        tokens=60, budget=100, messages=[tool] * (1 + seed % 2))
                    if not item["condition"].endswith("_" + event["action"].lower()):
                        continue
                    rel = f"online/seed{seed}"
                    shutil.copytree(root / item["output"], new / rel)
                    log = new / rel / "harbor" / "trial" / "agent" / "whenhow.json"
                    whenhow = json.loads(log.read_text())
                    whenhow["events"][0] = event
                    whenhow["summary"]["manager_mode"] = "learned"
                    log.write_text(json.dumps(whenhow))
                    item = dict(item, output=rel, seed=seed, condition="mgr_learned",
                                tag="mgr_learned@27B", instance_id=f"i{seed}")
                    metadata = new / rel / "episode.json"
                    meta = json.loads(metadata.read_text())
                    meta.update(seed=seed, condition=item["condition"])
                    metadata.write_text(json.dumps(meta))
                    online.append(item)
                (new / "episodes.jsonl").write_text("\n".join(map(json.dumps, online)))
            summary = train.compare_online(*online_roots)
            self.assertEqual(summary["n_pairs"], 3)
            self.assertTrue(math.isfinite(summary["learned_minus_matched_fill"]["manager_pf"]))
            whenhow["events"][0]["threshold_fraction"] = .45
            log.write_text(json.dumps(whenhow))
            with self.assertRaisesRegex(ValueError, "threshold"):
                train.compare_online(*online_roots)
            (root / manifest[-1]["output"] / "score.json").unlink()
            with self.assertRaises(ValueError):
                train.collect(root, "cb", "4B", "27B", 32768)

    def test_unreached_and_partial_are_not_zero_reward(self):
        rows = [{"features": None, "arm": a, "reward": .75, "cost": 2, "manager_cost": 0}
                for a in ("ASK", "WAIT")]
        for choice in (True, False):
            result = train.evaluate(rows, lambda x: choice, .1)
            self.assertEqual(result["reward"], .75)
            self.assertEqual(result["asked_fraction"], 0)
            self.assertAlmostEqual(result["utility"], .55)


if __name__ == "__main__":
    unittest.main()
