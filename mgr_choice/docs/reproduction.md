# Reproducing the same-size manager experiment

Run commands from the repository root. On Bouchet, use an allocated compute node for Python and software tests. The shell launcher can submit and monitor jobs from a login node. The plan in the [README](../README.md) is the quickest way to check the selected cases.

## Software checks

The project uses separate locked environments for model serving, the CLM client and BrowseComp-Plus retrieval. Use Linux, Bash, Python 3.12, Git and uv. The first installation needs access to the pinned dependencies and the o200k tokenizer cache or its download.

```bash
uv sync --locked --project envs/clm --python 3.12
uv sync --locked --project envs/bcp --python 3.12
bash scripts/help_test.sh
```

The test launcher verifies pinned upstream files, runs the unit tests and checks BM25 retrieval against 14 synthetic documents. For the CLM tests alone, install only the CLM environment and run `bash scripts/help_test.sh --clm-only`. Tests use fixtures for model and scheduler calls.

## Model runs on Slurm

The [resource configuration](../configs/clm-vllm.env) uses Yale Bouchet paths and partitions. Check the account, QoS, GPU access, memory and shared storage before submitting. For other settings, keep a private copy outside the repository and pass its absolute path with `--config` after the run directory. The launcher sources this file as Bash.

- Install Singularity or Apptainer and provide a readable ContextBench image at `CLM_IMAGE`. The [container definition](../src/ctxmgr/harness/clm_assets/contextbench.def) is included.
- The setup job installs the serving environment and checks the team's full Qwen3.5 model inventory. To reuse a compatible prepared environment, pass `--base` with a directory containing `ready.json` and its original files. A prepared BM25 index can be reused with `--bcp-data`.
- The original generation jobs used A40 GPUs. The uploaded launcher defaults to the 27B GPU settings for workers and explicitly requests one H100 on `gpu_h100` for grading. This grading request is independent of the worker partition. The historical run finished grading through a separate A40 submission specific to that account. This repository preserves the submitted shell scripts and does not include the account-specific override. A site without H100 access needs a compatible grading allocation to complete the full workflow.
- Keep each run in a new directory outside the checkout. Each pair shares one model server between the actor and manager. BrowseComp-Plus uses Qwen3.5-27B as the judge. The judge does not act as a manager in this experiment.

The example below launches real jobs. Set `RUN` to an unused absolute path on shared storage first. The example assumes the site's default resource configuration works and the account can access the grading partition.

```bash
export HELP_GROWTH_TOKENS=4096 HELP_MAX_PROBES=16 HELP_MAX_CALLS=4
export HELP_PROMPT_ORDER=ask_first HELP_SEED=0
bash scripts/help_suite.sh submit "${RUN:?Set RUN to a new shared directory}" \
  --study custom --bench both --actors 2B,4B --managers same \
  --conditions mgr_choice --cb-grid group --seeds 42,43,44,45,46,47,48,49 \
  --questions 100 --budgets 28672 --parallel 6 --shard-size 25 --workers 1
```

Monitor with `bash scripts/help_suite.sh status "$RUN"`. After all prior jobs exit, an interrupted run can be resumed with `bash scripts/help_suite.sh resume "$RUN"`. Retain the original source snapshot, resources and input manifests when resuming. To run ContextBench alone, use a fresh directory and replace `--bench both` with `--bench cb`.

## Protocol

| Setting | ContextBench | BrowseComp-Plus |
| --- | --- | --- |
| Cases per actor | 16 Needle Retention and 16 KV Store | 100 search questions |
| Window / reserve | 32,768 / 2,048 tokens | 28,672 / 2,048 tokens |
| Maximum output per task call | 8,192 tokens | 4,096 tokens |
| Inputs | K4-C24 and K8-C48 for Needle, R1000 and R2000 for KV, seeds 42 through 49 | 100 queries selected by SHA-256 rank of query IDs, in source order |
| Context guidance | No task-specific skill in the request and choice conditions | Optional budget reminders disabled in the choice condition |

We used the team's existing input selection and decoding settings. The actor and manager use BF16, vLLM 0.30.0, temperature 0.7 and top-p 0.95. The decision call uses temperature zero, disables thinking and allows eight output tokens. This is an inference experiment with fixed settings. It does not train model weights.

The actor receives one check at the next turn boundary after cumulative positive context growth reaches 4,096 tokens. The counter resets at each check. Each episode allows at most 16 checks and four manager sessions. The first four ASK responses each open a session. ASK always appears first, so option order could influence the responses.

For BrowseComp-Plus, the [data adapter](../src/ctxmgr/bcp/data.py) verifies the source revisions and ordered question identifiers. BM25 retrieves the top ten documents from the 100,195-document corpus. Snippets are capped at 512 tokens and full document reads at 8,192 tokens. The experiment uses the [question set](https://huggingface.co/datasets/Tevatron/browsecomp-plus) and [corpus](https://huggingface.co/datasets/Tevatron/browsecomp-plus-corpus). Keep benchmark content and generated trajectories private.

## Reading the output

The launcher writes `settings.json`, `episodes.jsonl` and `scheduler.tsv` under the run directory. See `report/status.json` for completeness and `report/episodes.tsv` and `report/conditions.tsv` for measurements. Group by task and actor. Use the event logs in each episode's `whenhow.json` to recover the first choice.

| Measure | Numerator | Denominator |
| --- | --- | --- |
| ASK at first check | Episodes where the first `help_probe` label is `ASK` | Episodes |
| Any request | Episodes with `manager_sessions > 0` | Episodes |
| Any edit | Episodes with `sessions_with_edit > 0` | Episodes |
| Sessions with edits | Sum of `sessions_with_edit` | Sum of `manager_sessions` |

An ASK after the four-session cap cannot open another session. Count an edited session once even if multiple edits were applied. The reported table uses descriptive counts. The historical `mgr_request` baseline uses same-size ContextBench rows in [the timing summary](../analysis/timing/summary.tsv). The older TSV files under `analysis/tables/` are used by the regression tests to check that benchmark IDs match across conditions. Fresh sampled model runs may return different values.
