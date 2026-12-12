# Do small actors ask for help when prompted?

This experiment tests how often Qwen3.5-2B and Qwen3.5-4B ask a separate manager of the same size to edit their context. It extends [the group's CLM harness](https://github.com/MaySong-Mei/ctxmgr/tree/1dc8dd7204a082575763ffad472749f42448abda/native-clm-vllm) for *Who Should Manage the Context? Disentangling When and How in Context-Editing LLM Agents*.

In `mgr_request`, the actor can ask for help by running `echo REQUEST_COMPACTION`. In `mgr_choice`, we show the actor its token usage and ask it to choose between `ASK` and `CONTINUE` in a separate model call. The actor's working conversation stays unchanged by that question. The manager can edit the context when the actor asks for help.

## Preview the experiment

From the repository root on Linux, run the following command to inspect the plan without starting inference. It requires Bash and Python 3.12. On a Bouchet login node, the launcher requests a short CPU allocation for planning.

```bash
bash scripts/help_suite.sh plan --study custom --bench both \
  --actors 2B,4B --managers same --conditions mgr_choice \
  --cb-grid group --seeds 42,43,44,45,46,47,48,49 \
  --questions 100 --budgets 28672 --parallel 6 --shard-size 25 --workers 1
```

Expect **264 episodes across 24 generation shards**. The general launcher defaults to 528 episodes because it also pairs the actors with a 27B manager. Use the explicit options above for the reported experiment.

See [Reproducing the experiment](docs/reproduction.md) for installation, tests, cluster requirements, submission and output files.

## Help requests and applied edits

The table reports counts from the archived `mgr_choice` run. The first three measures count episodes. The final measure counts sessions in which the manager applied at least one context edit.

| Task | Actor | ASK at first check | Any request | Any edit | Sessions with edits |
| --- | --- | ---: | ---: | ---: | ---: |
| Needle Retention | 2B | 9/16 | 12/16 | 4/16 | 8/36 |
| Needle Retention | 4B | 13/16 | 16/16 | 16/16 | 41/55 |
| KV Store | 2B | 9/16 | 15/16 | 3/16 | 5/48 |
| KV Store | 4B | 1/16 | 15/16 | 14/16 | 20/27 |
| BrowseComp-Plus | 2B | 89/100 | 94/100 | 19/100 | 23/319 |
| BrowseComp-Plus | 4B | 25/100 | 99/100 | 98/100 | 247/331 |

In the [earlier ContextBench runs](analysis/timing/summary.tsv), neither actor called its same-size manager in 32 episodes per model under `mgr_request`. Under `mgr_choice`, the 2B actor called its manager in 27 of 32 episodes and the 4B actor did so in 31 of 32. All 64 episodes reached the context limit in each setting. These comparisons are descriptive. A recorded edit by itself does not establish that the edit improved task performance.

## Code guide

| Component | Entry point |
| --- | --- |
| Growth counter, private prompt and manager selection | [help_policy.py](src/ctxmgr/harness/help_policy.py) |
| Choice parameters and random seeds | [help_settings.py](src/ctxmgr/harness/help_settings.py) |
| Actor and manager interaction | [clm_whenhow.py](src/ctxmgr/harness/clm_whenhow.py) |
| ContextBench evaluation | [clm_upstream.py](src/ctxmgr/harness/clm_upstream.py) |
| BrowseComp-Plus integration | [agent.py](src/ctxmgr/bcp/agent.py) |
| Experiment plan and scheduling | [help_suite.py](src/ctxmgr/help_suite.py) and [help_suite.sh](scripts/help_suite.sh) |
| Report generation | [help_report.py](analysis/help_report.py) |

The project uses [Context Language Models](https://github.com/facebookresearch/context-language-models/tree/483198229ab7b90c0eed4651306ab3b3505aaf50), [ContextBench](https://github.com/RulinShao/ContextBench/tree/fb533c18c78a82d3f1b2047a9c1700735cf829ae) and [BrowseComp-Plus](https://github.com/texttron/BrowseComp-Plus). See the [asset notice](src/ctxmgr/harness/clm_assets/NOTICE.md) and [ContextBench license](src/ctxmgr/harness/clm_assets/LICENSE.contextbench).

The repository includes shared team code and test fixtures. It excludes model weights, virtual environments, raw benchmark questions and answers, and private run logs.
