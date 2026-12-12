"""CPU-only formal grading, caching, error handling and shard tests with synthetic records."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ctxmgr.bcp import judge


class JudgeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)
        self.data = self.temp / "data"
        self.data.mkdir()
        records = [{"query_id": str(i), "query": "private synthetic query", "answer": "private gold"}
                   for i in range(1, 33)]
        (self.data / "questions.jsonl").write_text("\n".join(json.dumps(r) for r in records))
        self.root = self.temp / "runs"
        self.root.mkdir()
        clear = patch.dict(os.environ, CTXMGR_JUDGE_SHARD="0", CTXMGR_JUDGE_SHARDS="1")
        clear.start()
        self.addCleanup(clear.stop)

    def episode(self, idx=1, answer="synthetic reply", found=None):
        out = self.root / "actor" / "condition" / f"q{idx}"
        out.mkdir(parents=True)
        meta = {"terminated_by": "finished", "query_id": str(idx),
                "answer_found": bool(answer) if found is None else found}
        (out / "episode.json").write_text(json.dumps(meta))
        if answer is not None:
            (out / "answer.txt").write_text(answer)
        return out

    def grades(self):
        return judge.judge_root(self.root, self.data, "http://invalid.test", "judge27", "api")

    def test_parser_matches_historical_pattern_priority_and_first_match(self):
        cases = [
            ("**correct:** yes", True), ("**Correct**: NO.", False),
            ("correct: **yes**\nconfidence: 99", None),
            ("incorrect: yes", True), ("correct: nobody", False),
            ("correct: yes\ncorrect: no", True),
            ("correct: yes\n**correct**: no", False),
            ("**correct**: yes\n**correct:** no", False),
            ("correct: no reason found", False), ("unparsed", None), ("", None),
        ]
        for text, expected in cases:
            with self.subTest(reply=text):
                self.assertIs(judge.parse_correct(text), expected)
        for val in (0, 1, "true", None):
            self.assertFalse(judge.resolved(dict(judged=True, correct=val)))

    def test_cached_unversioned_verdict_requires_an_original_reply(self):
        out = self.episode()
        with patch.object(judge, "ask", return_value="correct: yes"):
            original, = self.grades()
        original.pop("verdict_parser")
        (out/"judge.json").write_text(json.dumps(original))
        with patch.object(judge, "ask", return_value="correct: yes\n**correct:** no") as service:
            self.assertIs(self.grades()[0]["correct"], False)
            self.assertEqual(service.call_count,1)
        original["judge_reply"] = "**correct:** yes"
        (out/"judge.json").write_text(json.dumps(original))
        with patch.object(judge, "ask", side_effect=AssertionError("valid legacy verdict")):
            self.assertIs(self.grades()[0]["correct"], True)

    def test_http_transport_preserves_judge_recipe(self):
        self.episode()
        envelope = json.dumps({"choices": [{"message": {"content": "correct: yes"}}]}).encode()
        with patch.object(judge.urllib.request, "urlopen", return_value=io.BytesIO(envelope)) as transport:
            row, = self.grades()
        request = transport.call_args.args[0]
        body = json.loads(request.data)
        self.assertEqual(body["temperature"], 0)
        self.assertEqual(body["max_tokens"], 2048)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(body["messages"][0]["content"], judge.GRADER_TEMPLATE.format(
            question="private synthetic query", response="synthetic reply", correct_answer="private gold"))
        self.assertIs(row["correct"], True)

    def test_retry_resume_atomic_and_no_plaintext_summary(self):
        out = self.episode()
        with patch.object(judge, "ask", side_effect=[
            urllib.error.URLError("temporary"), "private judgement\ncorrect: yes"
        ]) as service, patch.object(judge.time, "sleep"):
            row, = self.grades()
            self.assertIs(row["correct"], True)
            self.assertEqual(service.call_count, 2)
            self.assertEqual(self.grades(), [row])
            self.assertEqual(service.call_count, 2)
        self.assertEqual((out / "judge.json").stat().st_mode & 0o777, 0o600)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(judge.write_summary(self.root, [dict(row, judge_reply="private judgement\ncorrect: yes")]), 0)
        for path in (out / "judge.json", self.root / "judged.json"):
            self.assertNotIn("private", path.read_text())
        before = (out / "judge.json").read_bytes()
        (out / "answer.txt").write_text("a changed synthetic answer")
        with patch.object(judge, "ask", return_value="correct: no"),              patch("ctxmgr.bcp.data.os.replace", side_effect=OSError("disk unavailable")),              self.assertRaises(OSError):
            self.grades()
        self.assertEqual((out / "judge.json").read_bytes(), before)
        self.assertFalse(list(out.glob(".private-*")))
        with patch.object(judge, "ask", return_value="correct: no"):
            self.assertIs(self.grades()[0]["correct"], False)

    def test_terminal_unparseable_and_empty_replies_are_graded_once(self):
        for i, content in enumerate(("nothing parseable", "", None), 1):
            out = self.episode(i)
            envelope = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
            with patch.object(judge.urllib.request, "urlopen", return_value=io.BytesIO(envelope)) as service:
                rows = self.grades()
                self.assertEqual(service.call_count, 1)
            row = next(row for row in rows if row["query_id"] == str(i))
            self.assertIs(row["correct"], False)
            self.assertIs(row["judged"], False)
            self.assertEqual(row["reason"], "unparseable judge reply")
            self.assertTrue(judge.resolved(row))
            with patch.object(judge, "ask", side_effect=AssertionError("no retry for a final verdict")):
                self.assertEqual(self.grades(), rows)
            self.assertNotIn("judge_reply", json.loads((out / "judge.json").read_text()))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(judge.write_summary(self.root, rows), 0)
        self.assertEqual(judge.counts(rows)["unparseable_reply"], 3)

    def test_verified_legacy_unparseable_reply_and_unverifiable_cache(self):
        out = self.episode()
        path = out / "judge.json"
        old = {"query_id": "1", "path": str(out.relative_to(self.root)), "correct": False, "judged": False}
        path.write_text(json.dumps(dict(old, judge_reply="no verdict")))
        with patch.object(judge, "ask", side_effect=AssertionError("legacy verdict is final")):
            row, = self.grades()
            self.assertEqual(row["reason"], "unparseable judge reply")
        path.write_text(json.dumps(dict(old, reason="unparseable judge reply")))
        with patch.object(judge, "ask", return_value="correct: yes") as service:
            self.assertTrue(self.grades()[0]["correct"])
            self.assertEqual(service.call_count, 1)

    def test_invalid_envelopes_are_resumable(self):
        out = self.episode()
        (out / "judge.json").write_text('{"partial"')
        for response in [b"{}", b"not JSON", b'{"choices":[]}', b'{"choices":[{"message":{}}]}',
                         b'{"choices":[{"message":{"content":[]}}]}']:
            with patch.object(judge.urllib.request, "urlopen", return_value=io.BytesIO(response)):
                row, = self.grades()
            self.assertFalse(judge.resolved(row))
            self.assertIsNone(row["correct"])
            self.assertEqual(row["reason"], "invalid judge response")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(judge.write_summary(self.root, [row]), 1)
        with patch.object(judge, "ask", return_value="correct: yes") as service:
            self.assertTrue(judge.resolved(self.grades()[0]))
            self.assertEqual(service.call_count, 1)

    def test_empty_or_missing_answers_and_inconsistent_copy(self):
        self.episode(1, answer=None)
        self.episode(2, answer="")
        self.episode(3, answer=None, found=True)
        with patch.object(judge, "ask", side_effect=AssertionError("no request expected")):
            one, two, lost = self.grades()
        self.assertEqual(judge.counts([one, two, lost]), dict(
            episodes=3, resolved=2, judged=0, no_answer=2, unparseable_reply=0, correct=0, unresolved=1))
        self.assertIs(one["correct"], False)
        self.assertIs(lost["correct"], None)

    def test_transport_exhaustion_does_not_become_an_incorrect_answer(self):
        out = self.episode()
        with patch.object(judge, "ask", side_effect=urllib.error.URLError("secret text")) as service,              patch.object(judge.time, "sleep"), self.assertRaisesRegex(RuntimeError, "resume this shard"):
            self.grades()
        self.assertEqual(service.call_count, 3)
        cached = json.loads((out / "judge.json").read_text())
        self.assertIsNone(cached["correct"])
        self.assertNotIn("secret", str(cached))
        with patch.object(judge, "ask", return_value="correct: no"):
            self.assertTrue(judge.resolved(self.grades()[0]))

    def test_shards_partition_all_paths(self):
        for idx in range(1, 33):
            self.episode(idx, answer=None)
        seen = set()
        for shard in range(4):
            with patch.dict(os.environ, CTXMGR_JUDGE_SHARD=str(shard), CTXMGR_JUDGE_SHARDS="4"):
                rows = self.grades()
                keys = {r["path"] for r in rows}
                self.assertTrue(keys)
                self.assertFalse(seen & keys)
                seen |= keys
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(judge.write_summary(self.root, rows), 0)
                self.assertTrue((self.root / f"judged.shard-{shard:03d}-of-004.json").exists())
        self.assertEqual(len(seen), 32)
