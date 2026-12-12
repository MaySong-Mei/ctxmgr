"""Parameter regressions against the 1dc8dd7 when/how experiment and its native client."""

import hashlib
import json
import unittest


class HistoricalExperimentParameters(unittest.TestCase):
    def test_clm_and_bcp_native_settings(self):
        from ctxmgr.bcp.agent import BCP_KWARGS
        from ctxmgr.bcp.judge import GRADER_TEMPLATE
        from ctxmgr.harness.clm_settings import resolve_settings
        from ctxmgr.harness.clm_whenhow import (
            MANAGER_MAX_COMMANDS,
            REFIRE_GROWTH,
            TRIGGER_FRACTION,
            WATCH_EVERY,
            WINDOW_TURNS,
        )

        kwargs = resolve_settings()["agent_kwargs"]
        setting_keys = (
            "context_budget_tokens",
            "context_budget_reserve_tokens",
            "temperature",
            "top_p",
            "enable_thinking",
            "max_tokens",
            "max_num_retry_on_limit",
        )
        self.assertEqual(
            tuple(kwargs[k] for k in setting_keys), (32768, 2048, 0.7, 0.95, True, 8192, 0)
        )
        self.assertEqual(
            (TRIGGER_FRACTION, REFIRE_GROWTH, WATCH_EVERY, WINDOW_TURNS, MANAGER_MAX_COMMANDS),
            (0.6, 2048, 4096, 2, 6),
        )
        baseline_kwargs_hash = "6b1dc4b93d42cb99f9859b863fa076526c072bf36f307295fcbb7f94eeb55e2e"
        canonical = json.dumps(BCP_KWARGS, sort_keys=True, separators=(",", ":")).encode()
        self.assertEqual(hashlib.sha256(canonical).hexdigest(), baseline_kwargs_hash)
        baseline_template_hash = "71fb29f51a56cea9fe647331d525648474195fa4816f7d05632459d572419d90"
        self.assertEqual(
            hashlib.sha256(GRADER_TEMPLATE.encode()).hexdigest(), baseline_template_hash
        )


class AskingStudyParity(unittest.TestCase):
    """Checks against the team's archived tables and pinned upstream question-ID order."""

    def test_primary_manifest_against_historical_rows(self):
        import argparse
        import csv
        from collections import Counter, defaultdict
        from pathlib import Path

        from ctxmgr import help_suite

        root = Path(__file__).resolve().parents[1]
        questions = (root / "src/ctxmgr/bcp/reference-query-ids.txt").read_text().splitlines()
        # Read only query_id from the six pinned upstream Parquet shards. After the
        # source's SHA-256 selection, keep original Parquet row order for sharding.
        ordered_digest = hashlib.sha256(("\n".join(questions) + "\n").encode()).hexdigest()
        self.assertEqual(
            ordered_digest, "e835051cfd7d7e78caae112daa473b991d73a2dd81a4880600979bf75e85e22a"
        )
        archived = defaultdict(set)
        with (root / "analysis/tables/bcp_final.tsv").open() as f:
            for actor, condition, qid, *_ in csv.reader(f, delimiter="\t"):
                archived[actor, condition].add(qid)
        self.assertEqual(len(archived), 20)
        self.assertEqual({a for a, _ in archived}, {"Qwen3.5-9B-BF16", "Qwen3.5-27B-BF16"})
        for ids in archived.values():
            self.assertEqual(ids, set(questions))

        cfg = help_suite.config(argparse.Namespace(study="asking"))
        jobs = help_suite.plan(cfg)
        matrix = [r for job in jobs for r in help_suite.episodes(job, cfg, questions)]
        # The low-burden default runs exactly the same actor/editor/instance cells as
        # the gated arm of the named controlled experiment, including both editor sizes.
        default_cfg = help_suite.config(argparse.Namespace())
        default_jobs = help_suite.plan(default_cfg)
        default_rows = [r for j in default_jobs for r in help_suite.episodes(j, default_cfg, questions)]
        self.assertEqual(default_cfg["study"], "method-only")
        self.assertEqual(default_cfg["conditions"], ["mgr_choice"])
        self.assertEqual(Counter(j["benchmark"] for j in default_jobs), {"cb": 32, "bcp": 16})
        self.assertEqual(len(default_rows), 528)
        self.assertEqual(
            {r["output"] for r in default_rows},
            {r["output"] for r in matrix if r["condition"] == "mgr_choice"},
        )
        self.assertEqual(len({r["output"] for r in matrix}), 2112)
        self.assertEqual(Counter(r["benchmark"] for r in matrix), {"cb": 512, "bcp": 1600})
        self.assertEqual(Counter(j["benchmark"] for j in jobs), {"cb": 128, "bcp": 64})
        self.assertEqual(cfg["parallel"], 6)
        archived_cb = defaultdict(set)
        with (root / "analysis/tables/cb_all.tsv").open() as f:
            for _, actor, condition, task, *_ in csv.reader(f, delimiter="\t"):
                if condition.startswith("mgr_request@"):
                    archived_cb[actor, condition].add(task)
        levels = (
            "needle_retention-K4-C24",
            "needle_retention-K8-C48",
            "kv_store-R1000",
            "kv_store-R2000",
        )
        instances = {f"{level}-s{seed}" for level in levels for seed in range(42, 50)}
        for bench in ("cb", "bcp"):
            for actor in ("2B", "4B"):
                for editor in (actor, "27B"):
                    self.assertEqual(
                        archived_cb[f"Qwen3.5-{actor}-BF16", f"mgr_request@{editor}"], instances
                    )
                    for condition in ("mgr_request", "mgr_choice", "mgr_sham", "mgr_random"):
                        group = [
                            r
                            for r in matrix
                            if (r["benchmark"], r["actor"], r["tag"])
                            == (bench, actor, f"{condition}@{editor}")
                        ]
                        self.assertEqual(
                            {r["instance_id"] for r in group},
                            instances if bench == "cb" else set(questions),
                        )
                        self.assertEqual(
                            {r["budget"] for r in group}, {32768 if bench == "cb" else 28672}
                        )
                        if bench == "bcp":
                            shards = [
                                (j["start"], j["stop"])
                                for j in jobs
                                if (j["benchmark"], j["actor"], j["tag"])
                                == (bench, actor, f"{condition}@{editor}")
                            ]
                            self.assertEqual(
                                sorted(shards), [(0, 25), (25, 50), (50, 75), (75, 100)]
                            )
                            self.assertTrue(
                                all(
                                    r["retrieval"]
                                    == {"snippet_tokens": 512, "document_tokens": 8192}
                                    for r in group
                                )
                            )

    def test_actor_manager_endpoints_and_prompt_contract(self):
        import argparse
        from pathlib import Path
        from unittest.mock import patch

        from ctxmgr.bcp import agent as bcp
        from ctxmgr.bcp.suite import tag
        from ctxmgr.harness import clm_upstream as cb
        from ctxmgr.harness import whenhow_suite

        modes = {
            "mgr_request": "request",
            "mgr_choice": "choice",
            "mgr_sham": "sham",
            "mgr_random": "random",
        }
        for actor in ("2B", "4B"):
            for deployment, editor in (("same", actor), ("27B", "27B")):
                urls = {size: f"http://localhost/{size}" for size in (actor, editor)}
                models = {
                    size: {"model_alias": f"Qwen3.5-{size}-BF16", "revision": "r", "sha256": "h"}
                    for size in urls
                }
                for cond, mode in modes.items():
                    row = whenhow_suite.plan(actor, deployment, 42, (cond,))[0]
                    argv = whenhow_suite.episode_argv(
                        row,
                        instance=Path("/i"),
                        out=Path("/o"),
                        ready={"image": "/i.sif", "server_version": "0.30.0"},
                        models=models,
                        urls=urls,
                    )
                    self.assertEqual(argv[argv.index("--model") + 1], models[actor]["model_alias"])
                    self.assertEqual(argv[argv.index("--base-url") + 1], urls[actor])
                    self.assertEqual(
                        argv[argv.index("--manager-model") + 1], models[editor]["model_alias"]
                    )
                    self.assertEqual(argv[argv.index("--manager-base-url") + 1], urls[editor])
                    self.assertEqual(argv[argv.index("--budget-ruler") + 1], "o200k")
                    self.assertEqual(
                        cb.CONDITIONS[cond], ("ctxmgr.harness.clm_whenhow:ManagedStream", "none")
                    )
                    self.assertEqual(cb.MANAGER_MODES[cond], mode)
                    self.assertEqual(tag(cond, actor, deployment), f"{cond}@{editor}")
                    args = argparse.Namespace(
                        question_id="771",
                        model=models[actor]["model_alias"],
                        base_url=urls[actor],
                        manager_model=models[editor]["model_alias"],
                        manager_base_url=urls[editor],
                        search_url="http://localhost/corpus",
                    )
                    with patch.dict("os.environ", {"BCP_BUDGET": "28672"}):
                        path, kwargs = bcp.agent_kwargs(cond, args)
                    self.assertEqual(path, "ctxmgr.bcp.agent:BcpManaged")
                    self.assertEqual(kwargs["manager_mode"], mode)
                    self.assertEqual(kwargs["manager_api_base"], urls[editor])
                    self.assertEqual(
                        kwargs["manager_model"], "openai/" + models[editor]["model_alias"]
                    )
                    self.assertEqual(
                        (kwargs["context_budget_tokens"], kwargs["context_budget_reserve_tokens"]),
                        (28672, 2048),
                    )
                    self.assertEqual(
                        (kwargs["nudge_ratios"], kwargs["persistent_nudge_ratio"]), ("", None)
                    )
                    self.assertEqual(kwargs["max_num_retry_on_limit"], 6)

    def test_editor_core_preserves_original_ruthvik_methods(self):
        import ast
        from pathlib import Path

        path = Path(__file__).resolve().parents[1] / "src/ctxmgr/harness/clm_whenhow.py"
        src = path.read_text()
        cls = next(
            n
            for n in ast.parse(src).body
            if isinstance(n, ast.ClassDef) and n.name == "ManagedMixin"
        )
        methods = {
            n.name: n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        # Verbatim method bodies at the group's 1dc8dd7 commit, independent of
        # import ordering and of additional instrumentation outside these methods.
        hashes = {
            "manage": "0c065c30802609308aab39287c4ce82555ea5b5da4b2a00cd4fef940061c8cf3",
            "_manager_completion": "bac975aaa31526d23734e708b9cf384b4fcafeb8819c845c1edd85858f288b15",
            "system_prompt": "9f6ed2cb3d421ef20ad0628539c063803bddbea3f96127e6068aa6a25cab3631",
        }
        for name, expected in hashes.items():
            self.assertEqual(
                hashlib.sha256(ast.get_source_segment(src, methods[name]).encode()).hexdigest(),
                expected,
            )

    def test_bcp_job_routes_explicit_editor_model_on_the_correct_endpoint(self):
        import contextlib
        import signal
        import tempfile
        from argparse import Namespace
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        from ctxmgr.bcp import suite

        # Exercise the real job builder up to the child process, replacing GPU
        # servers and the subprocess boundary only. Same-size and 27B managers
        # have distinct cache behavior, even when all other episode settings agree.
        for actor in ("2B", "4B"):
            for manager in ("same", "27B"):
                editor = actor if manager == "same" else manager
                with (
                    self.subTest(actor=actor, manager=manager),
                    tempfile.TemporaryDirectory() as td,
                ):
                    root = Path(td)
                    args = Namespace(
                        base_suite=root,
                        root=root,
                        data=root,
                        actor=actor,
                        manager=manager,
                        conditions="mgr_request,mgr_choice,mgr_sham,mgr_random",
                        questions="0:1",
                        parallel=1,
                    )
                    (root / "questions.jsonl").write_text('{"query_id":"771"}\n')
                    actors = []

                    def server(model, *unused, **unused_kw):
                        actors.append(model["model_alias"])
                        instance = MagicMock()
                        instance.start.return_value = "endpoint-" + model["model_alias"]
                        instance.alive.return_value = True
                        return instance

                    child = MagicMock()
                    child.wait.return_value = 0
                    corpus = MagicMock()
                    corpus.poll.return_value = None
                    with contextlib.ExitStack() as stack:
                        stack.enter_context(
                            patch.object(
                                suite, "validate_ready", return_value={"image": "image.sif"}
                            )
                        )
                        stack.enter_context(
                            patch.object(
                                suite,
                                "model_record",
                                side_effect=lambda base, size: {"model_alias": suite.alias(size)},
                            )
                        )
                        stack.enter_context(patch.object(suite, "BatchServer", side_effect=server))
                        stack.enter_context(
                            patch.object(
                                suite, "start_search", return_value=(corpus, MagicMock(), "corpus")
                            )
                        )
                        stack.enter_context(patch.object(suite, "stop_group"))
                        stack.enter_context(patch.object(signal, "signal"))
                        popen = stack.enter_context(
                            patch.object(suite.subprocess, "Popen", return_value=child)
                        )
                        self.assertEqual(suite.job(args), 0)
                    self.assertEqual(
                        actors,
                        [suite.alias(actor)]
                        if editor == actor
                        else [suite.alias(editor), suite.alias(actor)],
                    )
                    self.assertEqual(popen.call_count, 4)
                    for call in popen.call_args_list:
                        argv = call.args[0]
                        for option, value in {
                            "--model": suite.alias(actor),
                            "--manager-model": suite.alias(editor),
                            "--base-url": "endpoint-" + suite.alias(actor),
                            "--manager-base-url": "endpoint-" + suite.alias(editor),
                            "--question-id": "771",
                        }.items():
                            self.assertEqual(argv[argv.index(option) + 1], value)
