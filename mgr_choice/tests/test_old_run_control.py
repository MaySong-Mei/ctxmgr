"""Slurm-free tests for the optional, explicit legacy-run control script."""

import fcntl
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "old_run.sh"


class OldRunControlTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.run_dir = self.tmp / "old run"
        self.runner = self.run_dir / "source/slurm/help.sbatch"
        self.runner.parent.mkdir(parents=True)
        self.runner.touch()
        (self.run_dir / "submit.lock").touch()
        self.ledger = self.run_dir / "scheduler.tsv"
        self.ledger.write_text("time\trole\tjob\nT\tprepare\t101\nT\tdispatch\t102\nT\tworkers\t103\nT\tjudge\t104\n")
        self.user = subprocess.check_output(["id", "-un"], text=True).strip()
        self.queue = self.tmp / "queue"
        self.queue.write_text(
            f"102|help-dispatch|{self.user}|PENDING\n"
            f"103|help-workers|{self.user}|RUNNING\n"
            f"103|help-workers|{self.user}|PENDING\n"
            f"104|help-judge|{self.user}|PENDING\n"
            f"999|help-workers|{self.user}|PENDING\n"
        )
        for job, role in [(102, "dispatch"), (103, "workers"), (104, "judge")]:
            fields = f"UserId={self.user}({os.getuid()}) JobName=help-{role} Command={self.runner} "
            self.meta(job).write_text(
                f"JobId={job} {fields}\n" if job == 102 else
                f"JobId={job + 1000} ArrayJobId={job} ArrayTaskId=1 {fields}\n"
                f"JobId={job} ArrayJobId={job} ArrayTaskId=2-9 {fields}\n"
            )
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        self.fake("squeue", 'cat "$TMP_FIXTURE/queue"')
        self.fake("scontrol", 'cat "$TMP_FIXTURE/meta.${@: -1}"')
        self.fake("scancel", 'printf "%s\\n" "$@" >> "$TMP_FIXTURE/cancelled"\n'
                              'shift; for id; do sed -i "/^${id}|/d" "$TMP_FIXTURE/queue"; done')
        self.env = {**os.environ, "TMP_FIXTURE": str(self.tmp),
                    "PATH": str(self.bin) + ":" + os.environ["PATH"]}

    def fake(self, cmd, body):
        path = self.bin / cmd
        path.write_text("#!/usr/bin/env bash\nset -eu\n" + body + "\n")
        path.chmod(0o700)

    def meta(self, job):
        return self.tmp / f"meta.{job}"

    def call(self, action, *opts):
        return subprocess.run(["bash", str(SCRIPT), action, str(self.run_dir), *opts],
                              env=self.env, text=True, capture_output=True, timeout=4)

    def test_preview_is_default_and_array_states_are_visible(self):
        result = self.call("cancel")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Dry run", result.stdout)
        self.assertIn("RUNNING PENDING", result.stdout)
        self.assertIn("101\tprepare\tabsent", result.stdout)
        self.assertNotIn("999", result.stdout)
        self.assertFalse((self.tmp / "cancelled").exists())

    def test_cancel_only_live_recorded_owner_scoped_parents_and_preserve_files(self):
        before = self.ledger.read_bytes()
        res = self.call("cancel", "--apply")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual((self.tmp / "cancelled").read_text().splitlines(),
                         [f"--user={self.user}", "102", "103", "104"])
        self.assertIn("999", self.queue.read_text())
        self.assertEqual(before, self.ledger.read_bytes())
        self.assertTrue(self.runner.exists())
        self.assertIn("No verified active jobs", self.call("status").stdout)

    def test_one_mismatched_subjob_blocks_entire_batch(self):
        text = self.meta(103).read_text().replace(str(self.runner), "/another/run/help.sbatch", 1)
        self.meta(103).write_text(text)
        result = self.call("cancel", "--apply")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("frozen script", result.stderr)
        self.assertFalse((self.tmp / "cancelled").exists())

    def test_wrong_uid_or_unavailable_queue_never_cancels(self):
        self.meta(102).write_text(self.meta(102).read_text().replace("UserId=", "Other="))
        self.assertNotEqual(self.call("cancel", "--apply").returncode, 0)
        self.fake("squeue", "exit 1")
        self.assertNotEqual(self.call("cancel", "--apply").returncode, 0)
        self.assertFalse((self.tmp / "cancelled").exists())

    def test_submit_lock_serializes_even_cancel_preview(self):
        with (self.run_dir / "submit.lock").open("r+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with subprocess.Popen(["bash", str(SCRIPT), "cancel", str(self.run_dir)],
                                  env=self.env, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
                time.sleep(.1)
                self.assertIsNone(proc.poll())
                # A dispatcher may register a new job while it holds this lock.
                with self.ledger.open("a") as ledger:
                    ledger.write("T\treport\t110\n")
                fcntl.flock(lock, fcntl.LOCK_UN)
                out, err = proc.communicate(timeout=4)
                self.assertEqual(proc.returncode, 0, err)
                self.assertIn("110\treport", out)


if __name__ == "__main__":
    unittest.main()
