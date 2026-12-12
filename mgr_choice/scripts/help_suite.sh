#!/usr/bin/env bash
# Bouchet entry point. On login nodes only shell/file operations and Slurm submissions run here.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
usage() {
cat <<'HELP'
help_suite.sh plan [grid options]
help_suite.sh submit RUN [--base READY_NATIVE_SUITE] [--config RESOURCE_ENV] [grid options]
help_suite.sh status RUN
help_suite.sh resume RUN [--retry-exhausted]
help_suite.sh report RUN

Studies (each includes both 2B and 4B actors):
  --study method-only   default, mgr_choice only, 128 ContextBench + 400 BrowseComp-Plus episodes
  --study asking        mgr_choice and three controls, 512 ContextBench + 1600 BrowseComp-Plus episodes
  --study edit          384 ContextBench + 1200 BrowseComp-Plus episodes
  --study window-check  800 BrowseComp-Plus episodes at 16K and 64K

Method-only, asking and edit use the four project ContextBench levels at seeds 42–49 and
the historical 100 BrowseComp-Plus questions at 28,672 tokens. The window check
uses those same 100 questions, comparing native self and a fixed 27B manager.
For a subset, custom seed, alternative question count or learned-policy run, use
--study custom and explicit --bench / --conditions / --budgets / other grid flags.
Named studies use one H200 per worker, --parallel 6 and --shard-size 25.
Scheduling options: --workers 4 --max-attempts 3 --max-rounds 96
                    --bcp-data EXISTING_PREPARED_DATA
RUN must be new for submit. An optional resource env uses configs/clm-vllm.env keys.
Without --base, CPU setup builds the native environments and model manifests in RUN/base.
HELP
}
die() { echo "ERROR: $*" >&2; exit 2; }
command=${1:-help}; shift || true
run_plan() {
  local cmd=(env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$here/src" python3 -m ctxmgr.help_suite plan "$@")
  if [[ $(hostname -s) == login* ]]; then
    local allocation=(-N1 -n1 -c1 -p "${CLM_CPU_PARTITION:-day}" -t 00:10:00 --mem=1G)
    if [[ -n ${CLM_ACCOUNT:-} ]]; then allocation+=(--account="$CLM_ACCOUNT"); fi
    if [[ -n ${CLM_QOS:-} ]]; then allocation+=(--qos="$CLM_QOS"); fi
    srun "${allocation[@]}" "${cmd[@]}"
  else
    "${cmd[@]}"
  fi
}
if [[ $command == plan ]]; then run_plan "$@"; exit; fi
case $command in help|-h|--help) usage; exit;; submit|resume|status|report|dispatch) ;; *) usage; exit 2;; esac
[[ $# -ge 1 ]] || die "missing run path"
umask 077
root=$(realpath -m "$1"); shift
if [[ $command == submit ]]; then
  [[ ! -e $root ]] || die "Use resume for an existing run."
  base= cfg=; grid=()
  while (($#)); do
    case $1 in
      -h|--help) usage; exit 0 ;;
      --base) base=$(realpath "${2:?missing base path}"); shift 2 ;;
      --config) cfg=$(realpath "${2:?missing config}"); shift 2 ;;
      --policy|--bcp-data) value=$(realpath "${2:?missing path}"); grid+=("$1" "$value"); shift 2 ;;
      *) grid+=("$1"); shift ;;
    esac
  done
  [[ -z $base || -f $base/ready.json ]] || die "missing ready.json in supplied base"
  [[ -z $cfg || -f $cfg ]] || die "missing resource configuration"
  preflight=$(
    if [[ -n $base ]]; then source "$base/config.env"; else source "$here/configs/clm-vllm.env"; fi
    if [[ -n $cfg ]]; then source "$cfg"; fi
    run_plan "${grid[@]}" --freeze-runtime-vars
  )
  runtime_pins=()
  while IFS= read -r line; do
    if [[ $line == "PINNED_ENV "* ]]; then runtime_pins+=("${line#PINNED_ENV }")
    else printf '%s\n' "$line"; fi
  done <<< "$preflight"
  for tool in sbatch squeue flock tar sha256sum; do command -v "$tool" >/dev/null || die "$tool unavailable"; done
  mkdir -p "$(dirname "$root")"; mkdir -m 700 "$root"; mkdir "$root"/{source,logs}
  items=(src envs configs scripts slurm analysis tests docs pyproject.toml uv.lock)
  for item in README.md AGENTS.md VALIDATION.md .gitignore LICENSE NOTICE SHA256SUMS RELEASE.json; do [[ ! -f "$here/$item" ]] || items+=("$item"); done
  tar -C "$here" --exclude=.venv --exclude='__pycache__' --exclude='*.pyc' --exclude=.pytest_cache -cf - "${items[@]}" | tar -C "$root/source" -xf -
  (cd "$root/source" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) >"$root/source.sha256"
  # Capture the resolved values once. Workers and later resumes can run under different login environments.
  if [[ -n $base ]]; then source "$base/config.env"
  else base="$root/base"; mkdir "$base"; source "$here/configs/clm-vllm.env"; fi
  if [[ -n $cfg ]]; then source "$cfg"; fi
  for assignment in "${runtime_pins[@]}"; do export "$assignment"; done
  : "${HELP_SEED:=0}" "${HELP_GROWTH_TOKENS:=4096}" "${HELP_MAX_CALLS:=4}" "${HELP_MAX_PROBES:=16}"
  : "${HELP_RANDOM_RATE:=0.25}" "${HELP_PROMPT_ORDER:=ask_first}"
  : "${HELP_GPU_PARTITION:=$CLM_GPU_27B_PARTITION}" "${HELP_GPU_TYPE:=$CLM_GPU_27B_TYPE}" "${HELP_WORK_MEM:=160G}" "${HELP_WALLTIME:=1-00:00:00}"
  keys=(CLM_ACCOUNT CLM_QOS CLM_CPU_PARTITION CLM_PARALLEL PROJECT_DIR SCRATCH_DIR CLM_RUNS_DIR
    HF_HOME UV_CACHE_DIR VLLM_CACHE_ROOT TRITON_CACHE_DIR CLM_IMAGE CONTAINER_MODULE CLM_SETUP_CPUS
    CLM_SETUP_MEM CLM_SETUP_TIME CLM_GPU_CPUS CLM_GPU_TIME CLM_REPORT_CPUS CLM_REPORT_MEM
    CLM_REPORT_TIME CLM_MAX_MODEL_LEN CLM_GPU_MEMORY_UTILIZATION CLM_SERVER_READY_TIMEOUT
    HELP_SEED HELP_GROWTH_TOKENS HELP_MAX_CALLS HELP_MAX_PROBES HELP_RANDOM_RATE HELP_PROMPT_ORDER
    HELP_GPU_PARTITION HELP_GPU_TYPE HELP_WORK_MEM HELP_WALLTIME BCP_CORPUS_REVISION BCP_QUERY_REVISION)
  for size in 08B 2B 4B 9B 27B; do for param in PARTITION TYPE MEM; do keys+=("CLM_GPU_${size}_${param}"); done; done
  {
    for key in "${keys[@]}"; do printf 'export %s=%q\n' "$key" "${!key-}"; done
    # Counterfactual fractions are deterministically assigned per episode.
    printf 'unset CTXMGR_HELP_FRACTION CTXMGR_HELP_GROUP CTXMGR_HELP_POLICY_PATH\n'
  } > "$root/resources.env"
  for ((i=0;i<${#grid[@]};i++)); do
    if [[ ${grid[$i]} == --policy ]]; then
      cp "${grid[$((i+1))]}" "$root/submitted-policy.json"
      grid[$((i+1))]="$root/submitted-policy.json"
    fi
  done
  printf '%s\n' "$base" >"$root/BASE"
  printf '%s\0' "${grid[@]}" >"$root/args.nul"
  printf 'time\trole\tjob\n' >"$root/scheduler.tsv"
  printf '0\n' >"$root/wave"
fi
[[ -f $root/BASE && -d $root/source && -f $root/resources.env ]] || die "not a help-suite run"
base=$(cat "$root/BASE")
set -a; source "$root/resources.env"; set +a
runner="$root/source/slurm/help.sbatch"
submit_job() {
  local role=$1; shift
  local response
  response=$(sbatch --parsable --export=ALL --account="$CLM_ACCOUNT" --qos="$CLM_QOS" \
    --job-name="help-$role" --output="$root/logs/%x-%A_%a.out" "$@")
  id=${response%%;*}; [[ $id =~ ^[0-9]+$ ]] || die "Unrecognized sbatch response: $response"
  printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$role" "$id" >> "$root/scheduler.tsv"
  printf 'Submitted %s %s\n' "$role" "$id"
}
cpu=(--partition="$CLM_CPU_PARTITION" --nodes=1 --ntasks=1)
gpu=(--partition="${HELP_GPU_PARTITION:-$CLM_GPU_27B_PARTITION}" --gpus-per-node="${HELP_GPU_TYPE:-$CLM_GPU_27B_TYPE}:1"
     --cpus-per-task=6 --mem="${HELP_WORK_MEM:-160G}" --time="${HELP_WALLTIME:-1-00:00:00}")
judge_gpu=(--partition=gpu_h100 --gpus-per-node=h100:1
           --cpus-per-task=6 --mem="$CLM_GPU_27B_MEM" --time="${HELP_WALLTIME:-1-00:00:00}")
if [[ $command == status ]]; then
  cat "$root/scheduler.tsv"
  if command -v squeue >/dev/null; then
    squeue -h -u "$USER" -o '%F %T %R' | awk 'NR==FNR {known[$3];next} $1 in known {print}' "$root/scheduler.tsv" - || true
  fi
  [[ ! -f "$root/report/status.json" ]] || cat "$root/report/status.json"
  if [[ -d "$root/state" ]]; then
    printf 'Verified completed shards: '; find "$root/state" -name done -type f | wc -l
  fi
  [[ ! -f "$root/last-state" ]] || cat "$root/last-state"
  exit 0
fi
exec 9>"$root/submit.lock"; flock -w 60 9
# Prevent a manual resume from launching an overlapping worker or judge pool.
if [[ $command == resume ]]; then
  ids=$(awk -F'\t' 'NR>1 {print $3}' "$root/scheduler.tsv" | paste -sd, -)
  if [[ -n $ids ]]; then
    active=$(squeue -h -u "$USER" -o '%F' | sort -u)
    if awk -F'\t' 'NR>1 {print $3}' "$root/scheduler.tsv" | grep -qxFf <(printf '%s\n' "$active"); then
      die "Previous jobs are still active; use status."
    fi
  fi
  if [[ ${1:-} == --retry-exhausted && -d "$root/state" ]]; then
    printf '%s\n' '-1 0 0' >"$root/judge-state"
    cp "$root/wave" "$root/wave-offset"
    tag=$(date -u +%Y%m%dT%H%M%S%N)
    while IFS= read -r -d '' f; do mv "$f" "${f%/*}/archived-$tag-${f##*/}"; done < <(find "$root/state" -type f -name 'failed-*' -print0)
  fi
fi
if [[ $command == report ]]; then
  submit_job report "${cpu[@]}" -c2 --mem=12G -t 02:00:00 "$runner" report "$root"; exit
fi
if [[ ! -f "$root/prepared.json" ]]; then
  submit_job prepare "${cpu[@]}" -c"$CLM_SETUP_CPUS" --mem="$CLM_SETUP_MEM" -t "$CLM_SETUP_TIME" "$runner" prepare "$root"
  submit_job dispatch "${cpu[@]}" -c1 --mem=2G -t 01:00:00 --dependency="afterok:$id" --kill-on-invalid-dep=yes "$runner" dispatch "$root"
  printf 'Run: %s\n' "$root"; exit
fi
# All dispatches here occur in a CPU allocation because Python is needed for the manifest.
if [[ $command != dispatch ]]; then
  submit_job dispatch "${cpu[@]}" -c1 --mem=2G -t 01:00:00 "$runner" dispatch "$root"; exit
fi
[[ -n ${SLURM_JOB_ID:-} && $(hostname -s) != login* ]] || die "dispatch requires an allocated compute node"
py="$base/source/envs/clm/.venv/bin/python"; export PYTHONPATH="$root/source/src"
get() { "$py" -m ctxmgr.help_suite get "$root" "$1"; }
state=0; "$py" -m ctxmgr.help_suite status "$root" >"$root/last-state" || state=$?
cat "$root/last-state"
if [[ $state == 2 ]]; then
  wave=$(( $(cat "$root/wave") + 1 )); workers=$(get workers)
  offset=0; [[ ! -f $root/wave-offset ]] || offset=$(cat "$root/wave-offset")
  if (( wave-offset > $(get max_rounds) )); then die "Automatic wave limit reached. Inspect outstanding work and use resume RUN --retry-exhausted to start a new bounded series."; fi
  printf '%s\n' "$wave" > "$root/wave"
  submit_job workers "${gpu[@]}" --array="0-$((workers-1))%$workers" "$runner" work "$root" "$wave"
  submit_job dispatch "${cpu[@]}" -c1 --mem=2G -t 01:00:00 --dependency="afterany:$id" "$runner" dispatch "$root"
elif [[ $state == 0 ]]; then
  read -r graded planned < <("$py" -m ctxmgr.help_suite judging-progress "$root")
  echo "Verified BrowseComp-Plus grades: $graded/$planned" | tee -a "$root/last-state"
  if (( graded == planned )); then
    submit_job report "${cpu[@]}" -c2 --mem=12G -t 02:00:00 "$runner" report "$root"
  else
    last=-1; stalls=0; waves=0
    if [[ -f "$root/judge-state" ]]; then read -r last stalls waves <"$root/judge-state"; fi
    if (( graded > last )); then stalls=0; else stalls=$((stalls+1)); fi
    if (( stalls >= $(get max_attempts) || waves >= $(get max_rounds) )); then
      submit_job report "${cpu[@]}" -c2 --mem=12G -t 02:00:00 "$runner" report "$root"
      die "Judging retry limit reached; inspect judge logs then resume --retry-exhausted."
    fi
    workers=$(get workers)
    printf '%s %s %s\n' "$graded" "$stalls" "$((waves+1))" >"$root/judge-state"
    submit_job judge "${judge_gpu[@]}" --array="0-$((workers-1))%$workers" "$runner" judge "$root" "$workers"
    submit_job dispatch "${cpu[@]}" -c1 --mem=2G -t 01:00:00 --dependency="afterany:$id" "$runner" dispatch "$root"
  fi
elif [[ $state == 3 ]]; then
  submit_job report "${cpu[@]}" -c2 --mem=12G -t 02:00:00 "$runner" report "$root"
  die "Retry budget exhausted for some shards. Inspect state/*/failed-* then resume --retry-exhausted."
else die "Missing preparation/invalid state: $state"; fi
