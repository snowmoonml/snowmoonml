#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

cd "$(dirname "$0")/../.."
bench=benchmarks/inference
references="$bench/references"
usage() {
    printf '%s\n' 'Usage: run.sh [--only CASE] [--policy POLICY.json] [OUTPUT_DIR]' \
        '       run.sh [--only CASE] --policy POLICY.json --preflight [OUTPUT_DIR]' \
        '       run.sh [--only CASE] [--dry-run|--plan]' '       run.sh --list'
}

workload=""
resolved_plan=""
policy=""
standard_policy=0
preflight_only=0
while [[ ${1:-} == --only || ${1:-} == --resolved-plan || ${1:-} == --policy || ${1:-} == --standard-policy || ${1:-} == --preflight ]]; do
    case "$1" in
        --only)
            [[ $# -ge 2 && -n $2 && -z $workload ]] || { usage >&2; exit 2; }
            workload=$2; shift 2 ;;
        --resolved-plan)
            [[ $# -ge 2 && -n $2 && -z $resolved_plan ]] || { usage >&2; exit 2; }
            resolved_plan=$2; shift 2 ;;
        --policy)
            [[ $# -ge 2 && -n $2 && -z $policy ]] || { usage >&2; exit 2; }
            policy=$2; shift 2 ;;
        --standard-policy)
            [[ $standard_policy == 0 ]] || { usage >&2; exit 2; }
            standard_policy=1; shift ;;
        --preflight)
            [[ $preflight_only == 0 ]] || { usage >&2; exit 2; }
            preflight_only=1; shift ;;
    esac
done
[[ $# -le 1 ]] || { usage >&2; exit 2; }
[[ -z $resolved_plan || -z $workload ]] || { usage >&2; exit 2; }
[[ $standard_policy == 0 || ( -z $policy && ( -n $workload || -n $resolved_plan ) ) ]] || { usage >&2; exit 2; }
use_policy=0
if [[ -n $policy || $standard_policy == 1 ]]; then use_policy=1; fi
[[ $preflight_only == 0 || $use_policy == 1 ]] || { usage >&2; exit 2; }
case "${1:-}" in
    --help|-h) usage; exit ;;
    --list) [[ -z $workload && -z $resolved_plan && $use_policy == 0 ]] || { usage >&2; exit 2; } ;;
    --dry-run|--plan) [[ $use_policy == 0 ]] || { usage >&2; exit 2; } ;;
    -*) usage >&2; exit 2 ;;
esac
export LUA_PATH="$PWD/?.lua;$PWD/?/init.lua;;"
offline=${SMOLLM_OFFLINE:-0}
source "$bench/setup.sh"
prepare_luajit
if [[ ${1:-} == --list ]]; then exec "$runner" "$bench/contract_run.lua" list; fi
if [[ -z $resolved_plan ]]; then resolved_plan=$("$runner" "$bench/contract_run.lua" resolve "$workload"); fi
case "${1:-}" in
    --plan) printf '%s\n' "$resolved_plan"; exit ;;
    --dry-run) exec "$runner" "$bench/contract_run.lua" dry-run <<< "$resolved_plan" ;;
esac
settings=$("$runner" "$bench/contract_run.lua" environment <<< "$resolved_plan")
while IFS= read -r entry; do printf -v "${entry%%=*}" '%s' "${entry#*=}"; done <<< "$settings"
export SMOLLM_CHUNK SMOLLM_DIRECT_BF16_GEMM SMOLLM_FAST_GATE
export NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
if [[ $offline == 1 ]]; then export HF_HUB_OFFLINE=1; fi
if [[ $use_policy == 0 ]]; then check_tools; fi
[[ -z $policy || -f $policy && -r $policy ]] || { echo "Cannot read policy: $policy" >&2; exit 2; }
output="${1:-build/inference-results/$(date -u +%Y%m%dT%H%M%SZ)}"
snapshot=""
if [[ ! -f snapshot.txt && -e .git ]] && command -v git >/dev/null; then snapshot=$(write_source_snapshot); fi
mkdir -p "$(dirname "$output")"
mkdir "$output" || { echo "Use a fresh results directory" >&2; exit 1; }
output=$(cd "$output" && pwd)
printf '%s\n' "$resolved_plan" > "$output/plan.json"
if [[ -f snapshot.txt ]]; then
    cp snapshot.txt "$output/"
elif [[ -n $snapshot ]]; then
    printf '%s\n' "$snapshot" > "$output/snapshot.txt"
fi
if [[ $use_policy == 1 ]]; then
    stage=bootstrap
    trap 'status=$?; printf "{\"phase\":\"%s\",\"exit_status\":%d}\n" "$stage" "$status" > "$output/run-status.json"' EXIT
    run_contract() {
        local operation=$1 status=0
        "$runner" "$bench/contract_run.lua" "$operation" "$output" > "$output/$operation.json.tmp" || status=$?
        mv "$output/$operation.json.tmp" "$output/$operation.json"
        if [[ $status != 0 ]]; then
            printf 'Benchmark %s failed. See %s/%s.json\n' "$operation" "$output" "$operation" >&2
        fi
        return "$status"
    }
    stage=preflight
    if [[ $standard_policy == 1 ]]; then
        "$runner" "$bench/contract_run.lua" policy "$output" > "$output/policy.json"
    else
        cp -- "$policy" "$output/policy.json"
    fi
    run_contract preflight
    if [[ $preflight_only == 1 ]]; then
        printf 'Benchmark preflight passed. See %s/preflight.json\n' "$output"
        exit 0
    fi
    stage=setup
    check_tools
fi
cp "$manifest" "$references/requirements.txt" "$output/"
printf 'Run results: %s\n' "$output"
select_gpu
check_gpu
prepare_checkpoint
prepare_references
sh tests/backend/cuda/inference_smoke.sh "$runner" | tee "$output/cuda-smoke.log"

stage=measure
"$runner" "$bench/contract_run.lua" run "$output" "$checkpoint" "$runner" "$use_policy"

if [[ $use_policy == 1 ]]; then
    stage=grade
    run_contract grade
    printf 'Benchmark policy passed. See %s/grade.json\n' "$output"
fi

stage=profile
index="$checkpoint/model.safetensors.index.json"
if [[ $profile == 1 && $profile_context != 0 ]]; then
    timeout 180s "$runner" "$bench/profiles/profile_decode.lua" "$index" cuda "$SMOLLM_VARIANT" bf16-fast "$profile_context" \
        | tee "$output/$profile_context-separate-profile.json"
    timeout 180s "$runner" "$bench/profiles/profile_decode.lua" "$index" cuda "$SMOLLM_VARIANT" bf16-fast "$profile_context" packed \
        | tee "$output/$profile_context-packed-profile.json"
fi
stage=complete
