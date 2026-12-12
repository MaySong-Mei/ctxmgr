"""Judge BrowseComp-Plus answers with a local model (standard library HTTP only).

    python -m ctxmgr.bcp.judge run --root ROOT --data DIR --base-url URL --model M

The grading template and the yes/no parsing follow BrowseComp-Plus's
``scripts_evaluation/evaluate_run.py`` (texttron/BrowseComp-Plus, MIT), which in turn
follows BrowseComp. The CLM paper judged with Qwen3.5-27B at temperature 0; here the
judge runs with thinking off. An episode without an answer file counts as incorrect.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from .data import write_private

GRADER_TEMPLATE = r"""
Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

[correct_answer]: {correct_answer}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. 

[correct_answer]: Repeat the [correct_answer] given above.

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], in the context of this [question]. You should judge whether the extracted_final_answer is semantically equivalent to [correct_answer], allowing the extracted_final_answer to be string variations of [correct_answer]. You should also allow the extracted_final_answer to be more precise or verbose than [correct_answer], as long as its additional details are correct. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers are semantically equivalent.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.


confidence: The extracted confidence score between 0|\%| and 100|\%| from [response]. Put 100 if there is no confidence score available.
""".strip()


# Exact parser from the native PR #19 release. Pattern order precedes text position.
PARSER_VERSION = "ruthvik-1dc8dd7"
_CORRECT = (
    re.compile(r"\*\*correct:\*\*\s*(yes|no)", re.IGNORECASE),
    re.compile(r"\*\*correct\*\*:\s*(yes|no)", re.IGNORECASE),
    re.compile(r"correct:\s*(yes|no)", re.IGNORECASE),
)


def parse_correct(text: str) -> bool | None:
    for pattern in _CORRECT:
        match = pattern.search(text or "")
        if match:
            return match.group(1).lower() == "yes"
    return None


def ask(base_url: str, model: str, prompt: str, api_key: str) -> str:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 2048,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode()
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        content = json.load(response)["choices"][0]["message"]["content"]
    if content is None:
        return ""
    if not isinstance(content, str):
        raise ValueError("Judge message content must be text or null")
    return content



def ask_with_retry(base_url: str, model: str, prompt: str, api_key: str) -> str:
    """Retry transient serving failures. Persistent errors leave the episode unresolved."""
    for attempt in range(3):
        try:
            return ask(base_url, model, prompt, api_key)
        except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code not in (408, 429) and exc.code < 500:
                raise
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def load_questions(data: Path) -> dict[str, dict]:
    with (data / "questions.jsonl").open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    by_id = {str(row["query_id"]): row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate question ID in the prepared dataset")
    return by_id


def get_shard() -> tuple[int, int]:
    index = int(os.environ.get("CTXMGR_JUDGE_SHARD", 0))
    total = int(os.environ.get("CTXMGR_JUDGE_SHARDS", 1))
    if not 0 <= index < total:
        raise ValueError("Require 0 <= CTXMGR_JUDGE_SHARD < CTXMGR_JUDGE_SHARDS")
    return index, total


def verdict_kind(row: dict, answer_found: bool | None = None) -> str | None:
    """Classify final PR #19 outcomes and keep API/cache errors pending."""
    if not isinstance(row, dict) or type(row.get("correct")) is not bool:
        return None
    reason = row.get("reason")
    raw = "judge_reply" in row
    if raw and not isinstance(row["judge_reply"], str):
        return None
    if row.get("judged") is True and answer_found is not False and reason is None:
        if raw and parse_correct(row["judge_reply"]) is not row["correct"]:
            return None
        if not raw and row.get("verdict_parser") != PARSER_VERSION:
            return None
        return "judged"
    if row.get("judged") is not False or row["correct"] is not False:
        return None
    if reason == "no answer file" and answer_found is not True and not raw:
        return "no_answer"
    if answer_found is False or reason not in (None, "unparseable judge reply"):
        return None
    if raw:
        return "unparseable_reply" if parse_correct(row["judge_reply"]) is None else None
    if reason == "unparseable judge reply" and row.get("verdict_parser") == PARSER_VERSION:
        return "unparseable_reply"
    return None


def resolved(row: dict) -> bool:
    return verdict_kind(row) is not None


def counts(rows: list[dict]) -> dict:
    kinds = [verdict_kind(r) for r in rows]
    return {
        "episodes": len(rows),
        "resolved": len(rows) - kinds.count(None),
        "judged": kinds.count("judged"),
        "no_answer": kinds.count("no_answer"),
        "unparseable_reply": kinds.count("unparseable_reply"),
        "correct": sum(kind == "judged" and r["correct"] for kind, r in zip(kinds, rows)),
        "unresolved": kinds.count(None),
    }


def reusable(row: dict, current: dict, has_answer: bool) -> bool:
    if verdict_kind(row, has_answer) is None:
        return False
    if str(row.get("query_id")) != str(current["query_id"]) or row.get("path") != current["path"]:
        return False
    if row.get("answer_sha256", current["answer_sha256"]) != current["answer_sha256"]:
        return False
    if row.get("judge_model", current["judge_model"]) != current["judge_model"]:
        return False
    return True


def one_episode(root: Path, episode: Path, questions: dict, base_url: str, model: str, api_key: str) -> dict:
    out = episode.parent
    path = str(out.relative_to(root))
    qid = out.name[1:]
    verdict = {"query_id": qid, "path": path, "judge_model": model, "verdict_parser": PARSER_VERSION, "judged": False, "correct": None}
    try:
        meta = json.loads(episode.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError):
        return {**verdict, "reason": "invalid episode metadata"}
    if not isinstance(meta, dict) or str(meta.get("query_id")) != qid:
        return {**verdict, "reason": "episode identity mismatch"}
    if meta.get("terminated_by") not in ("finished", "error"):
        return {**verdict, "reason": "episode incomplete"}
    if qid not in questions:
        return {**verdict, "reason": "unknown question ID"}

    answer_path = out / "answer.txt"
    answer = answer_path.read_text(encoding="utf-8") if answer_path.is_file() else ""
    has_answer = bool(answer.strip())
    verdict["answer_sha256"] = hashlib.sha256(answer.encode("utf-8")).hexdigest()
    verdict_path = out / "judge.json"
    mismatch = type(meta.get("answer_found")) is bool and meta["answer_found"] != has_answer
    if mismatch:
        verdict["reason"] = "answer disagrees with episode metadata"
    else:
        try:
            previous = json.loads(verdict_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, UnicodeError, ValueError):
            previous = None
        if reusable(previous, verdict, has_answer):
            # Legacy rows can contain benchmark text in judge_reply. Never aggregate it.
            # Legacy rows without content hashes are stale if their output was updated.
            if ("answer_sha256" in previous or not answer_path.exists()
                    or answer_path.stat().st_mtime_ns <= verdict_path.stat().st_mtime_ns):
                verdict.update({k: previous[k] for k in ("correct", "judged", "reason") if k in previous})
                if verdict_kind(previous, has_answer) == "unparseable_reply":
                    verdict["reason"] = "unparseable judge reply"
                return verdict
        if not has_answer:
            verdict.update(correct=False, reason="no answer file")
        else:
            row = questions[qid]
            prompt = GRADER_TEMPLATE.format(question=row["query"], response=answer, correct_answer=row["answer"])
            try:
                reply = ask_with_retry(base_url, model, prompt, api_key)
                if not isinstance(reply, str):
                    raise ValueError("Invalid judge response content")
                correct = parse_correct(reply)
            except (KeyError, IndexError, TypeError, ValueError):
                verdict["reason"] = "invalid judge response"
            except (urllib.error.URLError, OSError, http.client.HTTPException):
                verdict["reason"] = "judge transport failure"
                write_private(verdict_path, json.dumps(verdict, indent=2) + "\n")
                # A dead service should not burn three requests on every remaining episode.
                raise RuntimeError("Judge service unavailable; resume this shard") from None
            else:
                if correct is None:
                    verdict.update(correct=False, reason="unparseable judge reply")
                else:
                    verdict.update(correct=correct, judged=True)
    write_private(verdict_path, json.dumps(verdict, indent=2) + "\n")
    return verdict


def judge_root(root: Path, data: Path, base_url: str, model: str, api_key: str) -> list[dict]:
    import fcntl  # Bouchet's POSIX shared filesystem locks the corresponding output group.

    index, total = get_shard()
    questions = load_questions(data)
    locks = root / ".judge-locks"
    locks.mkdir(mode=0o700, exist_ok=True)
    rows = []
    for episode in sorted(root.glob("*/*/q*/episode.json")):
        rel = episode.parent.relative_to(root).as_posix()
        key = int.from_bytes(hashlib.sha256(rel.encode()).digest(), "big")
        if key % total != index:
            continue
        # At most 64 tiny lock files per root, even at full 830-question scale.
        with (locks / f"{key % 64:02d}").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            rows.append(one_episode(root, episode, questions, base_url, model, api_key))
    return rows


def write_summary(root: Path, rows: list[dict]) -> int:
    index, total = get_shard()
    target = "judged.json" if total == 1 else f"judged.shard-{index:03d}-of-{total:03d}.json"
    # Export only IDs and outcome fields, including when resuming old plaintext-containing verdicts.
    fields = ("query_id", "path", "judged", "correct", "reason", "verdict_parser")
    result = [{k: r[k] for k in fields if k in r} for r in rows]
    write_private(root / target, json.dumps(result, indent=2) + "\n")
    status = counts(rows)
    print(json.dumps(status))
    return int(bool(status["unresolved"]))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--root", type=Path, required=True)
    run.add_argument("--data", type=Path, required=True)
    run.add_argument("--base-url", required=True)
    run.add_argument("--model", required=True)
    args = parser.parse_args(argv)
    rows = judge_root(
        args.root, args.data, args.base_url, args.model, os.environ.get("OPENAI_API_KEY", "")
    )
    return write_summary(args.root, rows)


if __name__ == "__main__":
    raise SystemExit(main())
