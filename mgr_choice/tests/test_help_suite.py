"""Scheduling and completion checks independent of CUDA and cluster services."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ctxmgr import help_suite as h
from ctxmgr.bcp.judge import PARSER_VERSION


class HelpSuite(unittest.TestCase):

    def cfg(self, *flags):
        p = argparse.ArgumentParser()
        h.opts(p)
        return h.config(p.parse_args(flags))

    def test_named_studies_have_exact_independent_cells_and_instance_ids(self):
        reference_ids = Path(h.__file__).parent.joinpath("bcp", "reference-query-ids.txt").read_text().splitlines()
        self.assertEqual(len(set(reference_ids)), 100)
        self.assertEqual(self.cfg(), self.cfg("--study", "method-only"))
        self.assertEqual(self.cfg()["parallel"], 6)
        expected = {
            "method-only": (128, 400, 48, [], ["mgr_choice"]),
            "asking": (512, 1600, 192, [],
                       ["mgr_request", "mgr_choice", "mgr_sham", "mgr_random"]),
            "edit": (384, 1200, 144, ["clm_fixed", "clm_span_fixed"],
                     ["mgr_fixed", "mgr_span_fixed"]),
            "window-check": (0, 800, 32, ["clm_self"], ["mgr_fixed"]),
        }
        for name, (cb_count, bcp_count, n_shards, self_arms, managed_arms) in expected.items():
            with self.subTest(study=name):
                c = self.cfg("--study", name)
                jobs = h.plan(c)
                self.assertEqual(len(jobs), n_shards)
                rows = [r for j in jobs for r in h.episodes(j, c, reference_ids)]
                self.assertEqual(sum(r["benchmark"] == "cb" for r in rows), cb_count)
                self.assertEqual(sum(r["benchmark"] == "bcp" for r in rows), bcp_count)
                self.assertEqual(len({r["output"] for r in rows}), cb_count + bcp_count)
                identities = {(r["benchmark"], r["budget"],r["actor"],r["manager"],
                               r["condition"],r["instance_id"]) for r in rows}
                targets = set()
                budgets = (16384, 65536) if name == "window-check" else (28672,)
                cb_ids = [f"{f}-{l}-s{s}" for f,l in
                          (("needle_retention","K4-C24"),("needle_retention","K8-C48"),
                           ("kv_store","R1000"),("kv_store","R2000")) for s in range(42,50)]
                for actor in ("2B", "4B"):
                    managers = ("27B",) if name == "window-check" else (actor, "27B")
                    pairs = [(cond, None) for cond in self_arms]
                    pairs += [(cond, mgr) for cond in managed_arms for mgr in managers]
                    for cond, manager in pairs:
                        targets.update(("bcp",budget,actor,manager,cond,q)
                                       for budget in budgets for q in reference_ids)
                        if cb_count:
                            targets.update(("cb",32768,actor,manager,cond,i) for i in cb_ids)
                self.assertEqual(identities, targets)

    def test_scientific_overrides_require_explicit_custom(self):
        for name in ("method-only", "asking", "edit", "window-check"):
            for flags in (("--questions","830"), ("--question-offset","1"),
                          ("--cb-grid","official"), ("--budgets","16384,28672,65536"),
                          ("--conditions","mgr_learned"), ("--actors","4B"),
                          ("--parallel","2"), ("--shard-size","10")):
                with self.subTest(name=name,flags=flags), self.assertRaisesRegex(ValueError, "custom"):
                    self.cfg("--study", name, *flags)
        dev = self.cfg("--study", "custom", "--bench", "cb", "--seeds", "78",
                       "--actors","4B","--conditions","mgr_fork_ask,mgr_fork_wait")
        self.assertEqual({j["condition"] for j in h.plan(dev)}, {"mgr_fork_ask","mgr_fork_wait"})
        self.assertEqual({j["seed"] for j in h.plan(dev)}, {78})

    def test_named_freezes_download_revisions_and_handles_legacy_manifests(self):
        pins = h.named_runtime("asking")
        self.assertEqual(pins, h.named_runtime("method-only"))
        self.assertEqual(pins, h.named_runtime("edit"))
        self.assertEqual(pins, h.named_runtime("window-check"))
        self.assertFalse(h.named_runtime("custom"))
        h.check_data_revisions({}, "asking", pins)
        h.check_data_revisions({"query_revision": pins["BCP_QUERY_REVISION"]},"asking", {})
        with self.assertRaisesRegex(ValueError, "BCP_QUERY_REVISION"):
            h.check_data_revisions({"query_revision": "b"*40}, "asking", {})
        with self.assertRaisesRegex(ValueError, "BCP_QUERY_REVISION"):
            h.check_data_revisions({}, "custom", {"BCP_QUERY_REVISION":"b"*40})
        h.check_data_revisions({"query_revision":"b"*40}, "custom", {"BCP_QUERY_REVISION":"b"*40})

    def test_filtered_study_and_budget_controls(self):
        c = self.cfg("--study", "custom", "--bench", "bcp", "--actors", "2B", "--managers", "27B", "--conditions",
                     "mgr_choice,clm_self", "--budgets", "16384,65536", "--questions", "11",
                     "--shard-size", "5")
        jobs = h.plan(c)
        rows = [r for j in jobs for r in h.episodes(j, c, list(map(str, range(11))))]
        self.assertEqual(len(rows), 44)
        for r in rows:
            self.assertEqual(r["manager"], "27B" if r["condition"] == "mgr_choice" else None)
            self.assertEqual(r["retrieval"]["snippet_tokens"], 256 if r["budget"] == 16384 else 512)
            self.assertIn(str(r["budget"]), r["output"])
        with self.assertRaises(ValueError):
            self.cfg("--study", "custom", "--questions", "830", "--question-offset", "1")

    def test_runner_preserves_completed_and_rearchives_only_incomplete(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            c = self.cfg("--study", "custom", "--bench", "cb", "--actors", "4B", "--managers", "same", "--seeds", "42",
                         "--conditions", "mgr_choice", "--max-attempts", "1")
            jobs = h.plan(c)
            rows = list(h.episodes(jobs[0], c, []))
            h.dump(root / "jobs.json", jobs)
            h.dump(root / "prepared.json", {})
            (root / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

            def finish(row):
                out = root / row["output"]
                h.dump(out / "episode.json", {"terminated_by": "budget_wall"})
                h.dump(out / "score.json", {"official": {"reward": 0}})

            finish(rows[0])
            h.dump(root / rows[1]["output"] / "episode.json", {"terminated_by": "initializing"})

            def job(*_):
                self.assertTrue((root / rows[0]["output"] / "score.json").is_file())
                self.assertFalse((root / rows[1]["output"]).exists())
                for r in rows[1:]:
                    finish(r)
                return 0

            with patch.object(h, "invoke", side_effect=job) as launch:
                h.work(root, c, root, 1)
                h.work(root, c, root, 2)
                self.assertEqual(launch.call_count, 1)
            self.assertEqual(h.status(root, c), 0)
            self.assertEqual(len(list((root / "incomplete").rglob("episode.json"))), 1)

    def test_infra_errors_are_not_scored(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            h.dump(d / "episode.json", {
                "terminated_by": "error",
                "error": {
                    "exception_type": "HTTPError"
                }
            })
            h.dump(d / "score.json", {"official": {"reward": 0}})
            self.assertFalse(h.completed(d, "cb"))
            h.dump(d / "episode.json", {"terminated_by": "server_rejected",
                                        "error": {"exception_type": "ServerContextOverflow"}})
            self.assertFalse(h.completed(d, "cb"))
            h.dump(d / "episode.json", {"terminated_by": "finished", "answer_found": False})
            self.assertTrue(h.completed(d, "bcp"))

    def test_judging_counts_genuine_unparsed_and_holds_unproven_or_api_errors(self):
        with tempfile.TemporaryDirectory() as t:
            r = Path(t)
            rows = [dict(benchmark="bcp", output=f"q{i}", instance_id=str(i)) for i in range(7)]
            for i in range(7):
                h.dump(r / f"q{i}" / "episode.json", {"answer_found": i != 2})
            (r / "episodes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
            h.dump(r / "q0" / "judge.json", {"query_id": "0", "correct": True, "judged": True, "verdict_parser": PARSER_VERSION})
            h.dump(r / "q1" / "judge.json", {"query_id": "1", "correct": False, "judged": False})
            h.dump(r / "q2" / "judge.json", {
                "query_id": "2",
                "correct": False,
                "judged": False,
                "reason": "no answer file"
            })
            h.dump(r / "q2" / "episode.json", {"answer_found": False})
            base = {"correct": False, "judged": False}
            h.dump(r / "q3" / "judge.json", dict(base, query_id="3", judge_reply=""))
            h.dump(r / "q4" / "judge.json", dict(base, query_id="4", reason="unparseable judge reply",
                                                  verdict_parser=PARSER_VERSION))
            h.dump(r / "q5" / "judge.json", dict(base, query_id="5", reason="invalid judge response"))
            self.assertEqual(h.judging_progress(r), (4, 7))

    def test_named_default_submit_preflights_on_login_before_queueing(self):
        launcher = Path(__file__).resolve().parents[1]/"scripts/help_suite.sh"
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            log=directory/"transport"
            fake=directory/"bin"
            fake.mkdir()
            fixtures={
                "hostname": "echo login-test",
                "srun": 'echo preflight >> "$MOCK_LOG"; while [[ "$1" != env ]]; do shift; done; exec "$@"',
                "sbatch": 'echo "submitted $*" >> "$MOCK_LOG"; echo 101',
                "squeue": ":",
            }
            for name,body in fixtures.items():
                exe=fake/name
                exe.write_text("#!/bin/bash\n"+body+"\n")
                exe.chmod(0o700)
            env=dict(os.environ, PATH=f"{fake}:{os.environ['PATH']}",MOCK_LOG=str(log),USER="unit_test",
                     HELP_SEED="123",HELP_PROMPT_ORDER="continue_first",HELP_RANDOM_RATE="0.99",
                     HELP_GPU_TYPE="a40",BCP_QUERY_REVISION="deadbeef",BCP_CORPUS_REVISION="deadbeef")
            run=directory/"named"
            def launch(*flags):
                return subprocess.run(["bash",str(launcher),"submit",str(run),*flags],
                                      text=True,capture_output=True,env=env)
            bad=launch("--study","window-check","--budgets","28672")
            self.assertEqual(bad.returncode,2,bad.stderr)
            self.assertFalse(run.exists())
            self.assertEqual(log.read_text().splitlines(),["preflight"])
            good=launch()
            self.assertEqual(good.returncode,0,good.stderr)
            dry_plan, _ = json.JSONDecoder().raw_decode(good.stdout)
            self.assertEqual(dry_plan["total"], 528)
            self.assertEqual(dry_plan["study"], "method-only")
            self.assertEqual(dry_plan["conditions"], ["mgr_choice"])
            self.assertEqual(dry_plan["shards"], 48)
            frozen = (run/"resources.env").read_text().splitlines()
            for key, value in h.named_runtime("method-only").items():
                self.assertIn(f"export {key}={value}", frozen)
            self.assertNotIn("deadbeef", (run/"resources.env").read_text())
            transport=log.read_text().splitlines()
            self.assertEqual(transport[:2],["preflight"]*2)
            self.assertEqual(len(transport),4)
            self.assertIn("--job-name=help-prepare",transport[2])
            self.assertIn("--dependency=afterok:101",transport[3])

    def test_slurm_fresh_bootstrap_dependencies_and_bounded_resume(self):
        source = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            binaries = directory / "bin"
            binaries.mkdir()
            counter = directory / "counter"
            counter.write_text("1000")
            ledger = directory / "submitted"
            sbatch = binaries / "sbatch"
            sbatch.write_text(
                '#!/bin/bash\nn=$(cat "$MOCK_COUNTER"); n=$((n+1)); echo "$n" > "$MOCK_COUNTER"\nprintf "%s\\n" "$*" >> "$MOCK_SUBMISSIONS"\necho "$n"\n'
            )
            sbatch.chmod(0o700)
            squeue = binaries / "squeue"
            squeue.write_text('#!/bin/bash\n[[ -z ${MOCK_ACTIVE:-} ]] || echo "$MOCK_ACTIVE"\n')
            squeue.chmod(0o700)
            env = dict(os.environ,
                       PATH=str(binaries) + ":" + os.environ["PATH"],
                       MOCK_COUNTER=str(counter),
                       MOCK_SUBMISSIONS=str(ledger),
                       HELP_RANDOM_RATE="0.39",
                       BCP_QUERY_REVISION="frozen-test-revision",
                       SLURM_JOB_ID="999999",
                       USER="unit_test")
            run = directory / "new-run"

            def call(command, *args, expect=0, environment=None):
                process = subprocess.run(
                    ["bash",
                     str(source / "scripts/help_suite.sh"), command,
                     str(run), *args],
                    capture_output=True,
                    text=True,
                    env=environment or env)
                self.assertEqual(process.returncode, expect, process.stderr)
                return process

            # A stale wide request fails before creating a directory or touching Slurm.
            for flags in (("--questions", "830"), ("--cb-grid", "official"),
                          ("--budgets", "16384,28672,65536")):
                self.assertIn("custom", call("submit", *flags, expect=2).stderr)
                self.assertFalse(run.exists())
                self.assertFalse(ledger.exists())
            flags = [
                "--study", "custom", "--bench", "bcp", "--actors", "2B", "--managers", "same", "--conditions",
                "mgr_choice", "--budgets", "28672", "--questions", "1", "--workers", "2",
                "--max-rounds", "1"
            ]
            call("submit", *flags)
            self.assertEqual((run / "BASE").read_text().strip(), str(run / "base"))
            submitted = ledger.read_text()
            self.assertIn("--dependency=afterok:1001", submitted)
            self.assertIn("HELP_RANDOM_RATE=0.39", (run / "resources.env").read_text())
            self.assertIn("BCP_QUERY_REVISION=frozen-test-revision",
                          (run / "resources.env").read_text())
            call("resume", environment=dict(env, MOCK_ACTIVE="1001"), expect=2)
            c = self.cfg(*flags)
            jobs = h.plan(c)
            rows = list(h.episodes(jobs[0], c, ["17"]))
            h.dump(run / "settings.json", c)
            h.dump(run / "prepared.json", {})
            h.dump(run / "jobs.json", jobs)
            (run / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            interpreter = run / "base/source/envs/clm/.venv/bin/python"
            interpreter.parent.mkdir(parents=True)
            interpreter.symlink_to(sys.executable)
            call("dispatch")
            self.assertIn("--array=0-1%2", ledger.read_text())
            self.assertIn("--dependency=afterany:1003", ledger.read_text())
            call("dispatch", expect=2)
            state = run / "state" / jobs[0]["id"]
            state.mkdir(parents=True)
            (state / "failed-1").touch()
            call("resume", "--retry-exhausted")
            self.assertEqual((run / "wave-offset").read_text().strip(), "1")
            self.assertEqual(len(list(state.glob("archived-*"))), 1)
            call("dispatch")
            (state / "done").touch()
            call("dispatch")
            self.assertIn("--job-name=help-judge", ledger.read_text())
            h.dump(run / rows[0]["output"] / "episode.json", {"answer_found": True})
            h.dump(run / rows[0]["output"] / "judge.json", {
                "query_id": "17",
                "correct": True,
                "judged": True,
                "verdict_parser": PARSER_VERSION
            })
            call("dispatch")
            self.assertIn("--job-name=help-report", ledger.read_text().splitlines()[-1])

    def test_only_fresh_matched_policy_groups(self):
        row = dict(benchmark="cb",
                   actor="4B",
                   manager="27B",
                   budget=32768,
                   condition="mgr_learned",
                   instance_id="kv_store-R1000-s82",
                   seed=82)
        policy = dict(benchmark="cb",
                      actor="4B",
                      manager="27B",
                      budget=32768,
                      train_groups=["cb-seed:80"],
                      dev_groups=[])
        h.validate_policy(policy, [row])
        with self.assertRaises(ValueError):
            h.validate_policy(policy, [dict(row, seed=80)])
        with self.assertRaises(ValueError):
            h.validate_policy(policy, [dict(row, manager="4B")])


if __name__ == "__main__":
    unittest.main()
