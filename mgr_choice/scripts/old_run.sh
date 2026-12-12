#!/usr/bin/env bash
# Inspect a previously submitted help-suite run or explicitly cancel its verified jobs.
set -euo pipefail
die() { printf 'ERROR: %s\n' "$*" >&2; exit 2; }
usage() {
  echo 'Usage: bash scripts/old_run.sh status OLD_RUN'
  echo '       bash scripts/old_run.sh cancel OLD_RUN [--apply]'
  echo 'cancel previews by default. --apply sends scancel to verified recorded jobs.'
}
[[ ${1:-} != -h && ${1:-} != --help ]] || { usage; exit; }
(( $# >= 2 && $# <= 3 )) || { usage >&2; exit 2; }
mode=$1
case "$mode:${3:-}" in status:|cancel:|cancel:--apply) ;; *) usage >&2; exit 2;; esac
root=$(realpath -e -- "$2") || die 'Old run directory does not exist.'
ledger="$root/scheduler.tsv"
runner="$root/source/slurm/help.sbatch"
lock="$root/submit.lock"
[[ -f "$runner" && -f "$ledger" && ! -L "$ledger" && -f "$lock" && ! -L "$lock" ]] ||
  die 'Expected the frozen help.sbatch, scheduler.tsv and submit.lock from the old run.'
[[ $root != *$'\n'* && $root != *$'\t'* ]] || die 'Unsupported tab/newline in run path.'
owner=$(id -un)
uid=$(id -u)
unset SLURM_CLUSTERS
exec 9<>"$lock"
flock -w 60 -x 9 || die 'The old submitter is updating its ledger; retry shortly.'

declare -A role=() live=() state=()
ids=()
{
  IFS= read -r header || die 'Empty scheduler.tsv.'
  [[ $header == $'time\trole\tjob' ]] || die 'Unrecognized scheduler.tsv header.'
  while IFS=$'\t' read -r stamp stage job extra || [[ -n "$stamp$stage$job$extra" ]]; do
    [[ -n $stamp && $stage =~ ^[A-Za-z0-9_-]+$ && $job =~ ^[1-9][0-9]*$ && -z $extra ]] ||
      die 'Malformed scheduler.tsv row; refusing to act.'
    if [[ -n ${role[$job]+recorded} ]]; then
      [[ ${role[$job]} == "$stage" ]] || die "Conflicting roles for $job."
    else
      role[$job]=$stage
      ids+=("$job")
    fi
  done
} < "$ledger"

# %F returns the array allocation's base ID, and the job ID for a scalar job.
# The submitting code uses numeric parent IDs for every array in scheduler.tsv.
refresh() {
  local queue base name user status
  queue=$(squeue --local --noheader --states=all --user="$owner" --format='%F|%j|%u|%T') ||
    die 'Cannot read the Slurm queue.'
  live=()
  state=()
  while IFS='|' read -r base name user status; do
    [[ $base =~ ^[1-9][0-9]*$ ]] || continue
    [[ -n ${role[$base]+recorded} ]] || continue
    case $status in COMPLETED|CANCELLED|FAILED|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|BOOT_FAIL|DEADLINE|PREEMPTED|REVOKED) continue;; esac
    [[ $user == "$owner" && $name == "help-${role[$base]}" ]] ||
      die "Live job $base has a different user or name from its ledger record."
    live[$base]=1
    # An array can simultaneously have multiple states.
    if [[ " ${state[$base]-} " != *" $status "* ]]; then
      state[$base]=${state[$base]:+"${state[$base]} "}$status
    fi
  done <<< "$queue"
}

verify() {
  local job=$1 records line count=0
  if ! records=$(scontrol -o show job "$job"); then
    refresh
    [[ -z ${live[$job]+present} ]] && return 0
    die "Cannot verify job $job; cancellation withheld."
  fi
  while IFS= read -r line; do
    [[ -n $line ]] || continue
    line=" $line "
    [[ $line == *" JobId=$job "* || $line == *" ArrayJobId=$job "* ]] ||
      die "Slurm returned a different job for ledger entry $job."
    [[ $line == *" UserId=$owner($uid) "* && $line == *" JobName=help-${role[$job]} "* ]] ||
      die "Job $job owner or name differs from the old submission."
    [[ $line == *" Command=$runner "* ]] ||
      die "Job $job does not use the frozen script in this run; cancellation withheld."
    ((count+=1))
  done <<< "$records"
  ((count > 0)) || die "No Slurm metadata for $job."
}

refresh
printf 'Old run: %s\n' "$root"
printf 'JOB\tROLE\tACTIVE STATE\n'
targets=()
for job in "${ids[@]}"; do
  if [[ -n ${live[$job]+present} ]]; then
    verify "$job"
  fi
  printf '%s\t%s\t%s\n' "$job" "${role[$job]}" "${state[$job]:-absent from this user queue}"
  if [[ -n ${live[$job]+present} ]]; then targets+=("$job"); fi
done
(( ${#targets[@]} )) || { echo 'No verified active jobs.'; exit 0; }
[[ $mode == cancel ]] || exit 0
if [[ ${3:-} != --apply ]]; then
  printf 'Dry run. Would cancel verified IDs: %s\n' "${targets[*]}"
  exit 0
fi

# Do not unlock while a dispatcher blocked on submit.lock could start a new wave.
# Cancel all verified allocations in one scoped request, then check the same ledger.
if ! scancel --user="$owner" "${targets[@]}"; then
  die 'Slurm reported a cancellation error. Check status; some jobs may already have ended.'
fi
printf 'Cancellation requested for %s.\n' "${targets[*]}"
for ((poll=0; poll<31; poll++)); do
  refresh
  (( ${#live[@]} )) || { echo 'All recorded jobs have left the queue.'; exit 0; }
  if (( poll < 30 )); then sleep 2; fi
done
die "Jobs still visible after 60 seconds: ${!live[*]}. Check the old run status before continuing."
