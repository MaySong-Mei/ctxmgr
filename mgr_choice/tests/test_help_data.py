"""Offline regression checks for the benchmark artifact and comparison identities."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ctxmgr.bcp import data


class DataVerification(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        hist = Path(__file__).resolve().parents[1] / "analysis/tables/bcp_final.tsv"
        self.ids = data.select(list({row.split("\t")[2] for row in hist.read_text().splitlines()}), 2)
        (self.root / "bm25").mkdir()
        (self.root / "bm25/index").touch()
        (self.root / "docids.json").write_text(json.dumps(list(range(100195))))
        self.enterContext(patch.object(data, "CORPUS_IDS_SHA256", data.ids_digest(range(100195))))
        self.write(self.ids)

    def write(self, ids):
        q = self.root / "questions.jsonl"
        data.write_private(q, "".join(json.dumps({"query_id": i}) + "\n" for i in ids))
        m = {"retriever": data.REFERENCE_RETRIEVER, "queries": data.QUERIES, "corpus": data.CORPUS, "n_documents": 100195,
             "n_questions": len(ids), "questions_sha256": hashlib.sha256(q.read_bytes()).hexdigest(),
             "docids_sha256": hashlib.sha256((self.root / "docids.json").read_bytes()).hexdigest()}
        (self.root / "manifest.json").write_text(json.dumps(m))

    def test_accepts_exact_reference_ids_and_hash(self):
        self.assertEqual(data.verify_data(self.root, 2)["n_questions"], 2)

    def test_reference_ids_agree_with_source_and_revisions_are_frozen(self):
        table = Path(__file__).resolve().parents[1] / "analysis/tables/bcp_final.tsv"
        actual = {line.split("\t")[2] for line in table.read_text().splitlines()}
        bundled = Path(data.__file__).with_name("reference-query-ids.txt")
        self.assertEqual(actual, set(bundled.read_text().splitlines()))
        for repo, revision in data.DATASET_REVISIONS.items():
            self.assertEqual(data.immutable_revision(repo, None), revision)
            self.assertEqual(data.immutable_revision(repo, ""), revision)

    def test_rejects_changed_question_and_unknown_ids(self):
        with (self.root / "questions.jsonl").open("a") as f:
            f.write(" ")
        with self.assertRaisesRegex(ValueError, "checksum"):
            data.verify_data(self.root, 2)
        self.write(["not-a-research-question","other-id"])
        with self.assertRaisesRegex(ValueError, "published"):
            data.verify_data(self.root, 2)

    def test_detects_public_artifact_and_wrong_document_order(self):
        q = self.root / "questions.jsonl"
        q.chmod(0o644)
        with self.assertRaisesRegex(ValueError, "owner-only"):
            data.verify_data(self.root, 2)
        data.write_private(q, q.read_text())
        self.assertEqual(q.stat().st_mode & 0o777, 0o600)
        (self.root / "docids.json").write_text(json.dumps(list(reversed(range(100195)))))
        with self.assertRaisesRegex(ValueError, "order"):
            data.verify_data(self.root, 2)

    def test_rejects_same_size_but_different_public_id_sets(self):
        self.write([f'q{i}' for i in range(830)])
        with self.assertRaisesRegex(ValueError, "Full question ID set"):
            data.verify_data(self.root, 830)
        self.write(self.ids)
        (self.root / "docids.json").write_text(json.dumps(list(range(1,100196))))
        with self.assertRaisesRegex(ValueError, "Corpus ID set"):
            data.verify_data(self.root, 2)

    def test_prepared_reference_checks_text_answer_and_execution_order(self):
        expected = Path(data.__file__).with_name("reference-query-ids.txt").read_text().splitlines()
        rows = [{"query_id": s, "query": "synthetic question", "answer": "synthetic answer"} for s in expected]
        entries = [[r["query_id"], r["query"], r["answer"]] for r in rows]
        digest = hashlib.sha256(json.dumps(entries, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
        with patch.object(data, "REFERENCE_CONTENT_SHA256", digest):
            data.verify_reference_questions(rows)
            with self.assertRaisesRegex(ValueError, "order"):
                data.verify_reference_questions(list(reversed(rows)))
            with self.assertRaisesRegex(ValueError, "reference answer"):
                data.verify_reference_questions([{**rows[0], "answer": "changed"}] + rows[1:])

    def test_reused_index_requires_the_original_retriever(self):
        p = self.root / "manifest.json"
        manifest = json.loads(p.read_text())
        manifest["retriever"] = "other retrieval settings"
        p.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "bm25s 0.3.16"):
            data.verify_data(self.root, 2)

    def test_accepts_sha_and_rejects_mutable_explicit_revisions(self):
        self.assertEqual(data.immutable_revision("test/repo", "a"*40), "a"*40)
        with self.assertRaises(ValueError):
            data.immutable_revision("test/repo", "main")
