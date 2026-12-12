"""CPU smoke test for the deployed BCP search and document reader.

Run from the package root with
    PYTHONPATH=src envs/bcp/.venv/bin/python scripts/bcp_retrieval_smoke.py
Only synthetic local documents are indexed. No benchmark download or model is needed.
"""

import importlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from http.server import ThreadingHTTPServer
from unittest.mock import patch
from urllib.request import urlopen

from ctxmgr.bcp import data, server


def check_http(corpus, snippet_limit, doc_limit):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.handler_for(corpus))
    worker = Thread(target=httpd.serve_forever, daemon=True)
    base = f"http://127.0.0.1:{httpd.server_port}"
    worker.start()

    def read(path):
        with urlopen(base + path, timeout=5) as response:
            return json.load(response)

    try:
        health = read("/health")
        hits = read("/search?q=quasarharbor")
        doc = read("/doc?docid=toy-03")
        short = read("/doc?docid=toy-01")
    finally:
        httpd.shutdown()
        worker.join()
        httpd.server_close()

    if health != {"ok": True, "documents": len(corpus.docids)}:
        raise AssertionError(f"unexpected health result: {health}")
    if len(hits) != 10 or len({h["docid"] for h in hits}) != 10:
        raise AssertionError("expected ten different documents")
    scores = [h["score"] for h in hits]
    if hits[0]["docid"] != "toy-03" or scores != sorted(scores, reverse=True):
        raise AssertionError("relevance order or top document incorrect")
    enc = corpus.encoder
    expected = enc.encode(corpus.text["toy-03"])
    if len(expected) <= doc_limit:
        raise AssertionError("fixture is too short to exercise document truncation")
    if hits[0]["snippet"] != enc.decode(expected[:snippet_limit]):
        raise AssertionError("wrong top result snippet or token cap")
    if doc != {"docid": "toy-03", "text": enc.decode(expected[:doc_limit])}:
        raise AssertionError("wrong full document or token cap")
    if short != {"docid": "toy-01", "text": corpus.text["toy-01"]}:
        raise AssertionError("short document changed")
    return {"snippet_tokens": len(enc.encode(hits[0]["snippet"])),
            "document_tokens": len(enc.encode(doc["text"])), "top_docid": hits[0]["docid"]}


def main():
    with TemporaryDirectory(prefix="ctxmgr-bcp-retrieval-") as tmp:
        root = Path(tmp)
        fixture = root / "toy_corpus"
        fixture.mkdir()
        env = {"HF_DATASETS_CACHE": str(root / "datasets_cache"), "HF_HUB_OFFLINE": "1",
               "HF_DATASETS_DISABLE_PROGRESS_BARS": "1"}
        with patch.dict(os.environ, env), patch.object(data, "CORPUS", str(fixture)):
            import bm25s
            import datasets

            rows = [{"docid": f"toy-{i:02}", "text": f"A short forest observation {i}."}
                    for i in range(14)]
            rows[3]["text"] = "Quasarharbor field record." + " sample" * 10000
            (fixture / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            ds = datasets.load_dataset(str(fixture), split="train")
            tokens = bm25s.tokenize(list(ds["text"]), stopwords="en", show_progress=False)
            index = bm25s.BM25()
            index.index(tokens, show_progress=False)
            index.save(str(root / "bm25"))
            ids = list(ds["docid"])
            (root / "docids.json").write_text(json.dumps(ids))
            (root / "manifest.json").write_text(json.dumps({"corpus_revision": "a" * 40}))
            profiles = []
            for snip, doc in [(256, 4096), (512, 8192)]:
                with patch.dict(os.environ, {"BCP_SNIPPET_TOKENS": str(snip),
                                             "BCP_DOC_TOKENS": str(doc)}):
                    importlib.reload(server)  # same import-time configuration as a real worker
                    corpus = server.Corpus(root)
                    profiles.append(check_http(corpus, snip, doc))
            (root / "docids.json").write_text(json.dumps(list(reversed(ids))))
            try:
                server.Corpus(root)
            except RuntimeError as exc:
                if "row order" not in str(exc):
                    raise
            else:
                raise AssertionError("corpus/index row-order mismatch should fail")
            print(json.dumps({"ok": True, "synthetic_documents": len(ids),
                              "bm25s": bm25s.__version__, "datasets": datasets.__version__,
                              "profiles": profiles, "row_order_guard": "passed"}))


if __name__ == "__main__":
    main()
