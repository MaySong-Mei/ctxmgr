#!/usr/bin/env bash
set -euo pipefail
[[ -n ${SLURM_JOB_ID:-} && $(hostname -s) != login* ]] || { echo "Use a Slurm allocation." >&2; exit 2; }
mode=$1 root=$2
umask 077
source_dir="$root/source"; cd "$source_dir"
(cd "$source_dir" && sha256sum --check --quiet "$root/source.sha256")
set -a; source "$root/resources.env"; set +a
export PATH="$HOME/.local/bin:$PATH" PYTHONPATH="$source_dir/src"
base=$(cat "$root/BASE"); client="$base/source/envs/clm/.venv/bin/python"
if [[ $mode == dispatch ]]; then exec bash scripts/help_suite.sh dispatch "$root"; fi
if [[ $mode == report ]]; then
  exec "$client" "$source_dir/analysis/help_report.py" --root "$root"
fi
if [[ $mode == prepare ]]; then
  args=(); while IFS= read -r -d '' arg; do [[ -z $arg ]] || args+=("$arg"); done <"$root/args.nul"
  if [[ ! -f "$root/settings.json" ]]; then python3 -m ctxmgr.help_suite init "$root" "${args[@]}"; fi
  if [[ ! -f "$base/ready.json" ]]; then
    # Fresh setup uses the pinned native suite's validation without scheduling historic GPU cells.
    [[ $base == "$root/base" ]] || { echo "Provided external base is no longer ready" >&2; exit 2; }
    if [[ ! -e "$base/source" ]]; then ln -s "$source_dir" "$base/source"; fi
    cp "$root/source.sha256" "$base/source.sha256"; cp "$root/resources.env" "$base/config.env"
    if [[ -d "$base/shared" ]]; then mv "$base/shared" "$base/incomplete-shared-$(date +%s%N)"; fi
    bash "$source_dir/scripts/clm_vllm_runtime.sh" setup "$base"
  fi
fi
export HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0
export CLM_SERVE_PYTHON="$base/source/.venv/bin/python" BCP_PYTHON="$source_dir/envs/bcp/.venv/bin/python"
export VLLM_ENGINE_READY_TIMEOUT_S="$CLM_SERVER_READY_TIMEOUT" LITELLM_LOCAL_MODEL_COST_MAP=True
unset OPENAI_BASE_URL OPENAI_API_BASE
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}" no_proxy="127.0.0.1,localhost"
if [[ $mode == prepare ]]; then
  SLURM_TMPDIR=$(mktemp -d "/tmp/ctxmgr-${SLURM_JOB_ID}-XXXXXXXX")
  export SLURM_TMPDIR
fi
source "$source_dir/slurm/clm_env.sh"
case "$mode" in
prepare)
  test_args=(--runtime "$client")
  if [[ $("$client" -m ctxmgr.help_suite get "$root" bench) == cb ]]; then
    test_args+=(--clm-only)
  else
    uv sync --locked --python 3.12 --project "$source_dir/envs/bcp"
  fi
  bash "$source_dir/scripts/help_test.sh" "${test_args[@]}"
  "$client" -m ctxmgr.help_suite prepare "$root"
  ;;
work)
  exec "$client" -m ctxmgr.help_suite work "$root" "$base" "$3"
  ;;
judge)
  export CTXMGR_JUDGE_SHARD="${SLURM_ARRAY_TASK_ID:?}" CTXMGR_JUDGE_SHARDS="${3:?}"
  for dir in "$root"/bcp-*; do
    [[ -d "$dir" ]] || continue
    "$client" -m ctxmgr.bcp.suite judge --base-suite "$base" --root "$dir" --data "$root/data"
  done
  ;;
*) echo "Unknown mode $mode" >&2; exit 2;;
esac
