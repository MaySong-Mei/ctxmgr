# Who Should Manage the Context?

Code, aggregate score tables, and report-asset scripts for **Who Should Manage the Context? Disentangling When and How in Context-Editing LLM Agents** (CPSC 5880).

We extend the Context Language Models (CLM) harness (`ClmStream` / `ClmAgent`) without modifying the underlying task generators or graders, separating **when** context is compacted from **who** edits it across **ContextBench** (Needle Retention & KV Store) and **BrowseComp-Plus**.

## Experimental Conditions

| Condition | Who decides *when* | Who edits *how* | Entry point |
|---|---|---|---|
| `none` / `none_same_harness` | — | — | `clm_baseline_eval.py`, `clm_control.py` |
| `clm_self` | Actor (official skill / nudges) | Actor | `clm_upstream.py`, `bcp/agent.py` |
| `clm_self_noskill` / `clm_self_nonudge` | Actor (system prompt only) | Actor | `clm_upstream.py`, `bcp/agent.py` |
| `clm_fixed` | Harness (60% budget, 2-turn window) | Actor | `clm_whenhow.py` (`FixedTriggerMixin`) |
| `clm_self_reminder` | Actor (tiered 25/50/75/90% reminders) | Actor | `clm_whenhow.py` (`ReminderMixin`) |
| `mgr_request` / `mgr_request_reminder` | Actor (`echo REQUEST_COMPACTION`) | Manager | `clm_whenhow.py` (`ManagedMixin`) |
| `mgr_choice` | Actor (out-of-band `ASK`/`CONTINUE` every +4,096 tok) | Manager | `help_policy.py`, `clm_whenhow.py` |
| `mgr_fixed` | Harness (60% budget trigger) | Manager | `clm_whenhow.py` (`ManagedMixin`) |
| `mgr_watch` | Manager (inspects every +4,096 tok) | Manager | `clm_whenhow.py` (`ManagedMixin`) |
| `drop_all` | Harness (60% budget wipe) | Harness | `clm_whenhow.py` (`DropAllMixin`) |

Managers are separate sessions (`@same` on the actor's server, `@27B`, or `@G31B`) using the same `bash` tool on the actor's mirrored context file (`/tmp/.live_ctx/LIVE_CTX_MAIN.txt`). See [docs/results.md](docs/results.md) for full condition and result tables.

## Repository Layout

| Path | Contents |
|---|---|
| `src/ctxmgr/harness/clm_whenhow.py` | When-vs-how mixins (`FixedTriggerMixin`, `ReminderMixin`, `DropAllMixin`, `ManagedMixin`) |
| `src/ctxmgr/harness/help_policy.py` | Out-of-band `ASK`/`CONTINUE` checkpoint policy for `mgr_choice` |
| `src/ctxmgr/harness/clm_upstream.py` | Official ContextBench CLM runner, upstream pin verification, condition registry |
| `src/ctxmgr/harness/clm_control.py` | Matched append-only `none_same_harness` control |
| `src/ctxmgr/harness/whenhow_suite.py` | ContextBench grid runner (Qwen3.5 2B–27B, seeds 42–49) |
| `src/ctxmgr/harness/clm_vllm_*.py` | vLLM 0.30 server management, BF16 snapshot pinning, reasoning-field gateway |
| `src/ctxmgr/bcp/` | BrowseComp-Plus corpus server (BM25), agent wrapper, shard runner, 27B judge |
| `src/ctxmgr/tasks/` | ContextBench task generation, `o200k_base` budget validation, snapshot scorer |
| `analysis/` | Statistical summaries (McNemar, Wilson CIs, bootstrap paired diffs, timing, `mgr_choice`) |
| `analysis/tables/` & `analysis/timing/` | Text-free aggregate score TSVs and compaction timing summary (`summary.tsv`) |
| `report/build_report_assets.py` | Generates `report/tables.tex` and `report/fig_results.{pdf,png}` from `analysis/` |
| `scripts/` & `slurm/` | Slurm cluster submission scripts (`clm_vllm.sh`, `whenhow.sh`, `bcp.sh`) |
| `tests/` | Unit tests for harness conditions, `mgr_choice`, BrowseComp-Plus, tasks, and launchers |

## Quickstart (Local CPU)

No GPUs, Slurm, or private benchmark text are needed to verify the codebase and regenerate all paper tables and figures from the committed aggregate TSVs.

```bash
uv sync --locked

# 1. Regenerate paper LaTeX tables and Figure 1
uv run python report/build_report_assets.py

# 2. Run statistical analysis scripts
uv run python analysis/final_bcp.py
uv run python analysis/bcp_an.py
uv run python analysis/paired.py analysis/tables/cb_all.tsv
uv run python analysis/cb_compare.py

# 3. Run unit tests
uv run pytest -q
PYTHONPATH=src uv run --project envs/clm python -m unittest tests.test_whenhow tests.test_bcp
```

## Full Cluster Reproduction (Slurm + vLLM 0.30 + Apptainer)

All cluster Python runs execute inside Slurm allocations (`configs/clm-vllm.env`); login-node scripts only freeze source and submit jobs.

1. **Base suite** (downloads/verifies BF16 snapshots, builds `.venv` and `envs/clm/.venv`, runs `none` and `clm_self` for seeds 42–45):
   ```bash
   bash scripts/clm_vllm.sh submit --config /path/to/clm-vllm.env
   ```
2. **ContextBench when-vs-how grid** (seeds 42–45, seeds 46–49 with `none_same_harness`, reminders, `drop_all`, and 2B/4B `mgr_choice`):
   ```bash
   bash scripts/whenhow.sh submit BASE_SUITE
   bash scripts/whenhow.sh extra BASE_SUITE
   EXTRA_INSTANCES=/path/to/extra/instances bash scripts/whenhow.sh reminder BASE_SUITE
   EXTRA_INSTANCES=/path/to/extra/instances bash scripts/whenhow.sh drop BASE_SUITE
   EXTRA_INSTANCES=/path/to/extra/instances bash scripts/whenhow.sh choice BASE_SUITE
   ```
3. **BrowseComp-Plus** (100-question SHA-256 subset, BM25 index, 16K/28K/64K budget sweep, Gemma 4 pilot, `mgr_choice`, and 27B judge):
   ```bash
   bash scripts/bcp.sh init BASE_SUITE
   bash scripts/bcp.sh grid BCP_ROOT 4
   bash scripts/bcp.sh reminder BCP_ROOT
   bash scripts/bcp.sh choice BCP_ROOT
   BCP_BUDGET=16384 BCP_SNIPPET_TOKENS=256 BCP_DOC_TOKENS=4096 \
     bash scripts/bcp.sh run BCP_ROOT clm_self "9B same" "27B same"
   bash scripts/bcp.sh judge BCP_ROOT
   ```
4. **Extract text-free aggregates** from run directories:
   ```bash
   bash analysis/extract.sh RUN_ROOT LABEL > cb.tsv
   uv run python analysis/bcp_tsv.py bcp.tsv BCP_ROOT
   uv run python analysis/compaction_timing.py TIMING_OUT RUN_ROOT...
   uv run python analysis/mgr_choice_summary.py CHOICE_ROOT...
   ```

> **Data privacy:** BrowseComp-Plus questions, corpus documents, and model trajectories are kept in owner-only cluster storage (`chmod 700`) and are never committed to this repository.

## Upstream Pins

- ContextBench: `RulinShao/ContextBench` @ `fb533c18c78a82d3f1b2047a9c1700735cf829ae`
- Context Language Models: `facebookresearch/context-language-models` @ `483198229ab7b90c0eed4651306ab3b3505aaf50`
