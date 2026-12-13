#!/usr/bin/env bash
# Login-node launcher for the when-versus-how grid. Runs no Python.
#
#   bash scripts/whenhow.sh submit BASE_SUITE [ROOT]
#
# BASE_SUITE is a finished `clm_vllm.sh submit` suite (models, environments, instances).
# Submits 28 single-GPU jobs: actors 2B/4B/9B/27B with their own server (seeds 42-45),
# plus actors 2B/4B/9B with a 27B manager (seeds 42-45). The source is frozen into ROOT.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mode=${1:?usage: whenhow.sh submit|extra|reminder|drop|choice BASE_SUITE [ROOT]}
base=${2:?BASE_SUITE}
[[ "$mode" == submit || "$mode" == extra || "$mode" == reminder || "$mode" == drop || "$mode" == choice ]] \
    || { echo "Unknown mode: $mode" >&2; exit 2; }
# reminder / drop / choice: single-condition sweeps across seeds 42-49.
# Seeds 46-49 reuse the instances of the extra-seeds root given in EXTRA_INSTANCES.
[[ "$mode" == submit || "$mode" == extra || -d "${EXTRA_INSTANCES:-}" ]] \
    || { echo "$mode mode needs EXTRA_INSTANCES=<extra root>/instances" >&2; exit 1; }
[[ -f "$base/ready.json" ]] || { echo "Base suite is not ready: $base" >&2; exit 1; }
root=${3:-$(dirname "$base")/whenhow-$(date -u +%Y%m%dT%H%M%SZ)}
[[ ! -e "$root" ]] || { echo "Refusing to reuse existing root: $root" >&2; exit 1; }
mkdir -p "$root/source" "$root/logs"
for item in src slurm scripts; do cp -a "$here/$item" "$root/source/"; done
git -C "$here" rev-parse HEAD > "$root/source/COMMIT"
(cd "$root/source" && find src slurm scripts -type f -print0 | sort -z | xargs -0 sha256sum) \
    > "$root/source.sha256"
printf 'actor\tmanager\tseed\tjob_id\n' > "$root/jobs.tsv"
submit() {
    local actor=$1 manager=$2 seed=$3 id
    id=$(sbatch --parsable --job-name="whenhow-${actor}-${manager}-s${seed}" \
        ${after:+--dependency=afterok:$after} \
        --output="$root/logs/%x-%j.out" "$root/source/slurm/whenhow.sbatch" \
        "$root" "$base" "$actor" "$manager" "$seed" ${instances:-})
    printf '%s\t%s\t%s\t%s\n' "$actor" "$manager" "$seed" "$id" >> "$root/jobs.tsv"
}
after="" instances="" seeds="42 43 44 45"
if [[ "$mode" == reminder || "$mode" == drop || "$mode" == choice ]]; then
    export WHENHOW_CONDITIONS=clm_self_reminder
    [[ "$mode" == drop ]] && export WHENHOW_CONDITIONS=drop_all
    [[ "$mode" == choice ]] && export WHENHOW_CONDITIONS=mgr_choice
    actors="2B 4B 9B 27B"
    [[ "$mode" == choice ]] && actors="2B 4B"
    for seed in 42 43 44 45 46 47 48 49; do
        instances=""
        (( seed >= 46 )) && instances="$EXTRA_INSTANCES"
        for actor in $actors; do submit "$actor" same "$seed"; done
    done
    echo "Root: $root"; column -t "$root/jobs.tsv"; exit 0
fi
if [[ "$mode" == extra ]]; then
    after=$(sbatch --parsable --job-name=whenhow-instances --output="$root/logs/%x-%j.out" \
        "$root/source/slurm/whenhow_instances.sbatch" "$root" "$base")
    instances="$root/instances" seeds="46 47 48 49"
    printf "instances\t-\t-\t%s\n" "$after" >> "$root/jobs.tsv"
fi
for seed in $seeds; do
    for actor in 2B 4B 9B 27B; do submit "$actor" same "$seed"; done
    for actor in 2B 4B 9B; do submit "$actor" 27B "$seed"; done
done
echo "Root: $root"
column -t "$root/jobs.tsv"
