"""Plan, checkpoint and run the small-actor study. Planning uses only the standard library."""
from __future__ import annotations

import argparse
import collections
import fcntl
import functools
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CB_LEVELS = (("needle_retention", "K4-C24"), ("needle_retention", "K8-C48"), ("kv_store", "R1000"),
             ("kv_store", "R2000"))
BCP_BUDGETS = (16384, 28672, 65536)
SHARED = ("none_same_harness", "clm_self", "clm_fixed", "clm_span_fixed", "drop_all")
SELF = {
    "cb": SHARED + ("clm_self_noskill", "clm_self_reminder"),
    "bcp": SHARED + ("clm_self_nonudge", )
}
MANAGED = ("mgr_request", "mgr_request_reminder", "mgr_fixed", "mgr_watch", "mgr_choice",
           "mgr_sham", "mgr_random", "mgr_span_fixed")
OPTIONAL = ("mgr_fork_ask", "mgr_fork_wait", "mgr_learned")
ASKING = ("mgr_request", "mgr_choice", "mgr_sham", "mgr_random")
EDIT = ("clm_fixed", "clm_span_fixed", "mgr_fixed", "mgr_span_fixed")
STUDY_SETTINGS = {
    "method-only": {},
    "asking": {"conditions": list(ASKING)},
    "edit": {"conditions": list(EDIT)},
    "window-check": {"bench": "bcp", "conditions": ["clm_self", "mgr_fixed"],
                     "managers": ["27B"], "budgets": [16384, 65536]},
    "custom": {"conditions": list(ASKING)},
}
STUDY_DIMENSIONS = ("bench", "actors", "managers", "seeds", "budgets", "questions",
                    "question_offset", "cb_grid", "conditions", "policy", "parallel", "shard_size")
DEFAULTS = dict(study="method-only",
                bench="both",
                actors=["2B", "4B"],
                managers=["same", "27B"],
                seeds=list(range(42, 50)),
                budgets=[28672],
                questions=100,
                question_offset=0,
                shard_size=25,
                parallel=6,
                workers=4,
                max_rounds=96,
                max_attempts=3,
                cb_grid="group",
                conditions=["mgr_choice"],
                bcp_data=None,
                policy=None)


def named_runtime(study):
    """Effective science settings for named studies, independent of the submitter's shell."""
    if study == "custom":
        return {}
    from .bcp.data import CORPUS, DATASET_REVISIONS, QUERIES
    return {
        "HELP_SEED": "0",
        "HELP_GROWTH_TOKENS": "4096",
        "HELP_MAX_CALLS": "4",
        "HELP_MAX_PROBES": "16",
        "HELP_RANDOM_RATE": "0.25",
        "HELP_PROMPT_ORDER": "ask_first",
        "HELP_GPU_TYPE": "h200",
        "BCP_QUERY_REVISION": DATASET_REVISIONS[QUERIES],
        "BCP_CORPUS_REVISION": DATASET_REVISIONS[CORPUS],
    }


def check_data_revisions(receipt, study, environment):
    """Legacy native manifests omit download revisions; verification checks actual reference data."""
    named = named_runtime(study)
    for field, key in (("corpus_revision", "BCP_CORPUS_REVISION"), ("query_revision", "BCP_QUERY_REVISION")):
        wanted = named.get(key) or environment.get(key)
        recorded = receipt.get(field)
        if named and recorded is None:
            continue
        if wanted and recorded != wanted:
            raise ValueError(f"prepared data do not match the pinned {key}")


def atomic(path: Path, body: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(body, encoding="utf-8")
    tmp.replace(path)


def dump(path: Path, obj):
    atomic(path, json.dumps(obj, indent=2, sort_keys=True) + "\n")


def read(path):
    return json.loads(Path(path).read_text())


def csv_arg(val: str, conv=str):
    items = [conv(v.strip()) for v in val.split(",") if v.strip()]
    if not items or len(items) != len(set(items)):
        raise argparse.ArgumentTypeError(
            "expected a nonempty comma-separated list without duplicates")
    return items


def opts(p):
    p.add_argument("--study", choices=tuple(STUDY_SETTINGS), help=f"default: {DEFAULTS['study']}")
    for name in ("actors", "managers", "conditions"):
        p.add_argument("--" + name, type=csv_arg)
    for name in ("seeds", "budgets"):
        p.add_argument("--" + name, type=lambda x: csv_arg(x, int))
    for name in ("questions", "question-offset", "shard-size", "parallel", "workers", "max-rounds",
                 "max-attempts"):
        p.add_argument("--" + name, type=int)
    p.add_argument("--bench", choices=["both", "cb", "bcp"])
    p.add_argument("--cb-grid", choices=["group", "official"])
    p.add_argument("--bcp-data", type=str, help="reuse an existing validated native BCP index")
    p.add_argument("--policy", type=str, help="frozen learned gate JSON for mgr_learned")


def config(args):
    study = getattr(args, "study", None) or DEFAULTS["study"]
    protocol = {**DEFAULTS, **STUDY_SETTINGS[study], "study": study}
    c = dict(protocol)
    for key in protocol:
        explicit = getattr(args, key, None)
        if explicit is None:
            continue
        if study != "custom" and key in STUDY_DIMENSIONS and explicit != protocol[key]:
            flag = "--" + key.replace("_", "-")
            raise ValueError(f"Study {study!r} fixes {flag} at {protocol[key]!r}. "
                             "Use --study custom for a separate development run.")
        c[key] = explicit
    if set(c["actors"]) - {"2B", "4B"} or set(c["managers"]) - {"same", "27B"}:
        raise ValueError("actors: 2B,4B; managers: same,27B")
    if any(s < 0 for s in c["seeds"]) or set(c["budgets"]) - set(BCP_BUDGETS):
        raise ValueError("negative seed or unsupported BCP budget")
    if not (1 <= c["questions"] <= 830 and 0 <= c["question_offset"] <= 830 - c["questions"]):
        raise ValueError("BCP requires 1–830 questions and offset + questions <= 830")
    if any(c[k] < 1 for k in ("workers", "parallel", "shard_size", "max_attempts", "max_rounds")):
        raise ValueError("worker, concurrency, shard and retry counts must be positive")
    benches = ("cb", "bcp") if c["bench"] == "both" else (c["bench"], )
    if set(c["conditions"]) - set(MANAGED + OPTIONAL).union(*(SELF[b] for b in benches)):
        raise ValueError("unknown condition for selected benchmarks")
    if "mgr_learned" in c["conditions"] and not c["policy"]:
        raise ValueError("mgr_learned needs a frozen --policy FILE")
    for key in ("policy", "bcp_data"):
        if c[key]:
            c[key] = str(Path(c[key]).resolve(strict=True))
    return c


def levels(c):
    if c["cb_grid"] == "group":
        return CB_LEVELS
    return official_levels()


@functools.cache
def official_levels():
    from .harness.whenhow_suite import levels_for
    return tuple(levels_for("official"))


def plan(c):
    jobs = []
    for bench in ("cb", "bcp"):
        if c["bench"] not in ("both", bench):
            continue
        budgets = [32768] if bench == "cb" else c["budgets"]
        for budget in budgets:
            for actor in c["actors"]:
                for condition in c["conditions"]:
                    if condition in SELF[bench]:
                        managers = ["same"]
                    elif condition in MANAGED + OPTIONAL:
                        managers = c["managers"]
                    else:
                        continue
                    for manager in managers:
                        shard_keys = c["seeds"] if bench == "cb" else range(
                            0, c["questions"], c["shard_size"])
                        for key in shard_keys:
                            managed = condition.startswith("mgr_")
                            label = (actor if manager == "same" else manager) if managed else None
                            row = dict(benchmark=bench,
                                       budget=budget,
                                       actor=actor,
                                       manager=label,
                                       server=manager,
                                       condition=condition,
                                       tag=condition + ("@" + label if label else ""))
                            if bench == "cb":
                                row.update(
                                    seed=key,
                                    count=32 if c["cb_grid"] == "official" else len(CB_LEVELS))
                            else:
                                stop = min(key + c["shard_size"], c["questions"])
                                row.update(start=key, stop=stop, count=stop - key)
                            jobs.append(row)
    if not jobs:
        raise ValueError("empty plan")
    # Independent of the instance-hash used to allocate learned-gate thresholds.
    jobs.sort(key=lambda j: hashlib.sha256(
        ("help-shard-v1:" + json.dumps(j, sort_keys=True)).encode()).digest())
    for i, j in enumerate(jobs):
        j["id"] = f"j{i:05d}"
    return jobs


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(root: Path, c):
    from .harness import whenhow_suite as wh
    os.environ.update(named_runtime(c.get("study", "custom")))
    if c["bench"] in ("both", "cb"):
        os.environ["HELP_CB_GRID"] = c["cb_grid"]
        wh.make_instances(root / "instances", tuple(c["seeds"]))
    ids = []
    if c["bench"] in ("both", "bcp"):
        data = root / "data"
        need = c["questions"] + c["question_offset"]
        origin = Path(c["bcp_data"]).resolve() if c["bcp_data"] else root / "index-data"
        py = os.environ["BCP_PYTHON"]
        if not c["bcp_data"] and not (origin / "manifest.json").exists():
            subprocess.run([
                py, "-m", "ctxmgr.bcp.data", "prepare", "--out",
                str(origin), "--questions",
                str(need)
            ],
                           check=True)
        receipt = read(origin / "manifest.json")
        check_data_revisions(receipt, c.get("study", "custom"), os.environ)
        n_origin = receipt["n_questions"]
        if n_origin < need:
            raise ValueError(f"existing index contains {n_origin} questions, need first {need}")
        subprocess.run([
            py, "-m", "ctxmgr.bcp.data", "verify", "--out",
            str(origin), "--questions",
            str(n_origin)
        ],
                       check=True)
        data.mkdir(exist_ok=True, mode=0o700)
        source_rows = [
            json.loads(x) for x in (origin / "questions.jsonl").read_text().splitlines() if x
        ]
        ranked = sorted(source_rows,
                        key=lambda x: hashlib.sha256(str(x["query_id"]).encode()).digest())
        if len(set(str(q["query_id"]) for q in ranked)) != n_origin:
            raise ValueError("source questions have duplicate IDs or wrong count")
        wanted = {str(q["query_id"]) for q in ranked[c["question_offset"]:need]}
        # Preserve historical data-set order within the preselected hash cohort.
        selected = [q for q in source_rows if str(q["query_id"]) in wanted]
        ids = [str(q["query_id"]) for q in selected]
        if len(ids) != c["questions"]:
            raise ValueError("incorrect number of selected questions")
        atomic(data / "questions.jsonl",
               "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in selected))
        (data / "questions.jsonl").chmod(0o600)
        # Share immutable index/corpus metadata with the prepared source without copying the corpus.
        for name in ("bm25", "docids.json"):
            src = origin / name
            dest = data / name
            if not dest.exists():
                dest.symlink_to(src.resolve(strict=True), target_is_directory=src.is_dir())
            elif dest.resolve() != src.resolve():
                raise ValueError(f"unexpected data view target {dest}")
        receipt = read(origin / "manifest.json")
        if c.get("study", "custom") != "custom":
            reference = named_runtime(c["study"])
            receipt["reference_revisions"] = {
                "query": reference["BCP_QUERY_REVISION"], "corpus": reference["BCP_CORPUS_REVISION"]
            }
        receipt.update(n_questions=len(ids),
                       questions_sha256=digest(data / "questions.jsonl"),
                       source_manifest_sha256=digest(origin / "manifest.json"),
                       question_offset=c["question_offset"],
                       selection="sha256 rank, offset:N")
        dump(data / "manifest.json", receipt)
    jobs = plan(c)
    rows = []
    for j in jobs:
        rows.extend(episodes(j, c, ids))
    if len(rows) != sum(j["count"] for j in jobs):
        raise ValueError("installed pinned levels disagree with the planned grid")
    if c["policy"]:
        validate_policy(read(root / "policy.json"), rows)
    if len({r["output"] for r in rows}) != len(rows):
        raise ValueError("two manifest rows target the same episode directory")
    dump(root / "jobs.json", jobs)
    atomic(root / "episodes.jsonl",
           "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))
    dump(root / "prepared.json",
         dict(episodes=len(rows), jobs=len(jobs), manifest_sha256=digest(root / "episodes.jsonl")))


def validate_policy(policy, rows):
    seen = set(policy["train_groups"]) | set(policy["dev_groups"])
    for r in rows:
        if r["condition"] != "mgr_learned":
            continue
        if any(policy[key] != r[key] for key in ("actor", "manager", "budget", "benchmark")):
            raise ValueError(
                "learned gate must run at its fitted model sizes, benchmark and budget")
        group = f"cb-seed:{r['seed']}" if r['benchmark'] == "cb" else f"bcp:{r['instance_id']}"
        if group in seen:
            raise ValueError(f"held-out group also appears in policy training/development: {group}")


def episodes(j, c, ids):
    common = {k: j[k] for k in ("actor", "manager", "condition", "tag", "budget", "benchmark")}
    common["job_id"] = j["id"]
    prefix = f"Qwen3.5-{j['actor']}-BF16/{j['tag']}"
    if j["benchmark"] == "cb":
        for family, level in levels(c):
            name = f"{family}-{level}-s{j['seed']}"
            yield dict(common,
                       family=family,
                       level=level,
                       seed=j["seed"],
                       instance_id=name,
                       output=f"cb/{prefix}/{name}")
    else:
        retrieval = dict(snippet_tokens=256 if j["budget"] == 16384 else 512,
                         document_tokens=4096 if j["budget"] == 16384 else 8192)
        for qid in ids[j["start"]:j["stop"]]:
            yield dict(common,
                       family="browsecomp_plus",
                       level=None,
                       seed=None,
                       instance_id=qid,
                       retrieval=retrieval,
                       output=f"bcp-{j['budget']}/{prefix}/q{qid}")


def completed(out, bench):
    try:
        ep = read(out / "episode.json")
        end = ep.get("terminated_by")
        if not end or end in {"initializing", "prepared_only", "interrupted"}:
            return False
        error = ep.get("error")
        if error:
            # Native study includes agent time-limit failures; runtime/HTTP/host errors are retryable.
            kind = str(error.get("exception_type", "") if isinstance(error, dict) else "")
            if kind not in {"AgentTimeoutError", "AgentTimeoutException"}:
                return False
        if bench == "cb":
            reward = read(out / "score.json").get("official", {}).get("reward")
            return type(reward) in (float, int) and 0 <= reward <= 1
        return end == "finished" or bool(error)
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def load_rows(root):
    groups = collections.defaultdict(list)
    with (root / "episodes.jsonl").open() as f:
        for line in f:
            ep = json.loads(line)
            groups[ep["job_id"]].append(ep)
    return groups


def invoke(root, base, c, j):
    common = [
        "--base-suite",
        str(base), "--actor", j["actor"], "--manager", j["server"], "--conditions", j["condition"]
    ]
    env = dict(os.environ,
               TIKTOKEN_ENCODING="o200k_base",
               HELP_CB_GRID=c["cb_grid"],
               HELP_JOB_TAG=j["id"] + "-" + str(time.time_ns()))
    env.update(named_runtime(c.get("study", "custom")))
    if c["policy"]:
        env["CTXMGR_HELP_POLICY_PATH"] = str(root / "policy.json")
    if j["benchmark"] == "cb":
        argv = [
            "ctxmgr.harness.whenhow_suite", "job", *common, "--root",
            str(root / "cb"), "--seed",
            str(j["seed"]), "--instances",
            str(root / "instances")
        ]
    else:
        budget = j["budget"]
        # The historical BCP harness used the native calibrated ruler by default;
        # the ContextBench entry point explicitly uses its separate raw o200k ruler.
        env.update(CLM_TOK_RATIO="1", BCP_BUDGET=str(budget),
                   BCP_SNIPPET_TOKENS="256" if budget == 16384 else "512",
                   BCP_DOC_TOKENS="4096" if budget == 16384 else "8192")
        argv = [
            "ctxmgr.bcp.suite", "job", *common, "--root",
            str(root / f"bcp-{budget}"), "--data",
            str(root / "data"), "--parallel",
            str(c["parallel"]), "--questions", f"{j['start']}:{j['stop']}"
        ]
    return subprocess.run([sys.executable, "-m", *argv], env=env).returncode


def batches(jobs):
    """Reuse one model server and one BM25 service for up to three compatible conditions."""
    by_settings = collections.defaultdict(list)
    for job in jobs:
        key = tuple(
            job.get(k) for k in ("benchmark", "budget", "actor", "server", "seed", "start", "stop"))
        by_settings[key].append(job)
    for items in by_settings.values():
        for start in range(0, len(items), 3):
            yield items[start:start + 3]


def work(root, c, base, wave):
    rows = load_rows(root)
    locks = root / "locks"
    locks.mkdir(exist_ok=True)
    for batch in batches(read(root / "jobs.json")):
        if all((root / "state" / j["id"] / "done").is_file() for j in batch):
            continue
        with (locks / batch[0]["id"]).open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            available = []
            for job in batch:
                state = root / "state" / job["id"]
                state.mkdir(parents=True, exist_ok=True)
                marker = state / f"wave-{wave}"
                if (state / "done").exists() or marker.exists():
                    continue
                missing = [
                    e for e in rows[job["id"]] if not completed(root / e["output"], e["benchmark"])
                ]
                if not missing:
                    atomic(state / "done", "ok\n")
                    continue
                if len(list(state.glob("failed-*"))) >= c["max_attempts"]:
                    continue
                marker.touch()
                for e in missing:
                    out = root / e["output"]
                    if out.exists():
                        archive = root / "incomplete" / job["id"] / f"{out.name}-{time.time_ns()}"
                        archive.parent.mkdir(parents=True, exist_ok=True)
                        out.rename(archive)
                available.append(job)
            if not available:
                continue
            launch = dict(available[0], condition=",".join(j["condition"] for j in available))
            code = invoke(root, base, c, launch)
            for job in available:
                state = root / "state" / job["id"]
                missing = [
                    e["output"] for e in rows[job["id"]]
                    if not completed(root / e["output"], e["benchmark"])
                ]
                if not missing:
                    atomic(state / "done", "ok\n")
                else:
                    dump(state / f"failed-{wave}", {"returncode": code, "missing": missing})
    return 0


def status(root, c):
    if not (root / "prepared.json").is_file():
        print("preparation incomplete")
        return 4
    jobs = read(root / "jobs.json")
    pending = [j for j in jobs if not (root / "state" / j["id"] / "done").is_file()]
    retryable = [
        j for j in pending
        if len(list((root / "state" / j["id"]).glob("failed-*"))) < c["max_attempts"]
    ]
    print(
        json.dumps(
            dict(total_shards=len(jobs),
                 finished_shards=len(jobs) - len(pending),
                 retryable=len(retryable),
                 exhausted=len(pending) - len(retryable))))
    return (0 if not pending else 2 if retryable else 3)


def judging_progress(root):
    """Count final judgments using the historical aggregation rule."""
    from .bcp.judge import verdict_kind
    total = complete = 0
    with (root / "episodes.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            if row["benchmark"] != "bcp":
                continue
            total += 1
            out = root / row["output"]
            try:
                v = read(out / "judge.json")
                if str(v.get("query_id")) != str(row["instance_id"]):
                    continue
                meta = read(out / "episode.json")
                if verdict_kind(v, meta.get("answer_found")) is not None:
                    complete += 1
            except (OSError, ValueError, AttributeError):
                continue
    return complete, total


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="op", required=True)
    for op in ("plan", "init", "prepare", "work", "status", "get", "judging-progress"):
        q = sub.add_parser(op)
        if op in ("init", "plan"): opts(q)
        if op == "plan": q.add_argument("--freeze-runtime-vars", action="store_true", help=argparse.SUPPRESS)
        if op != "plan": q.add_argument("root", type=Path)
        if op == "work":
            q.add_argument("base", type=Path)
            q.add_argument("wave", type=int)
        if op == "get": q.add_argument("key", choices=DEFAULTS.keys())
    a = p.parse_args(argv)
    if a.op in ("plan", "init"):
        try:
            c = config(a)
            jobs = plan(c)
        except (ValueError, OSError) as exc:
            p.error(str(exc))
        totals = collections.Counter()
        for j in jobs:
            totals[j["benchmark"]] += j["count"]
        print(
            json.dumps(dict(study=c["study"], actors=c["actors"], managers=c["managers"],
                            conditions=c["conditions"], bcp_budgets=c["budgets"] if "bcp" in totals else [],
                            cb_grid=c["cb_grid"] if "cb" in totals else None, questions=c["questions"] if "bcp" in totals else 0,
                            episodes=dict(totals), total=sum(totals.values()), shards=len(jobs)),
                       indent=2))
        if a.op == "plan" and a.freeze_runtime_vars:
            for key, value in named_runtime(c["study"]).items():
                print(f"PINNED_ENV {key}={value}")
        if a.op == "init":
            dump(a.root / "settings.json", c)
            if c["policy"]: atomic(a.root / "policy.json", Path(c["policy"]).read_text())
        return 0
    c = read(a.root / "settings.json")
    if a.op == "judging-progress":
        print(*judging_progress(a.root))
        return 0
    if a.op == "get":
        print(c[a.key])
        return 0
    if a.op == "prepare":
        prepare(a.root, c)
        return 0
    if a.op == "work": return work(a.root, c, a.base, a.wave)
    return status(a.root, c)


if __name__ == "__main__":
    raise SystemExit(main())
