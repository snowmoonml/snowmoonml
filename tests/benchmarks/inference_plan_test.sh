#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0
set -eu

runner=${1:?pass the path to the Snowmoon LuaJIT binary}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
clean_env() {
    env -i PATH="$PATH" SNOWMOON_LUAJIT="$runner" SNOWMOON_BENCH_LUAJIT="$runner" "$@"
}
plan() {
    clean_env "$@" bash benchmarks/inference/run.sh --plan
}

plan | "$runner" -e '
    local record = require("snowmoon.core.json").decode(io.read("*a"))
    assert(record.schema_version == 1 and record.case == "custom" and record.hardware_profile == "cuda")
    assert(record.image == "pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel")
    assert(record.model == "HuggingFaceTB/SmolLM3-3B" and #record.contexts == 2)
    assert(record.contexts[1] == 8192 and record.contexts[2] == 32768)
    assert(record.generated == 512 and record.trials == 3 and record.profile == 0 and record.trace_tokens == 0)
'

clean_env SMOLLM_HARDWARE=rtx4090 SMOLLM_VARIANT=3b \
    SMOLLM_CONTEXTS=8192 SMOLLM_GENERATED=512 SMOLLM_TRIALS=2 \
    bash benchmarks/inference/run.sh --only mistral-24k --plan | "$runner" -e '
    local record = require("snowmoon.core.json").decode(io.read("*a"))
    assert(record.case == "mistral-24k" and record.hardware_profile == "rtx4090")
    assert(record.model == "mistralai/Mistral-7B-v0.3")
    assert(#record.contexts == 1 and record.contexts[1] == 24576)
    assert(record.generated == 1024 and record.trials == 2 and record.libtorch == 1)
'
clean_env ./bin/snowmoon bench list \
    | awk '$1 == "inference" { print $2 }' > "$work/cases"
clean_env bash benchmarks/inference/run.sh --list \
    | awk '$1 != "#" { print $1 }' | diff "$work/cases" -
if output=$(clean_env bash benchmarks/inference/run.sh --only missing --plan 2>&1); then
    echo 'Unexpectedly accepted unknown benchmark case' >&2
    exit 1
fi
case "$output" in
    *'Unknown benchmark case: missing'*) ;;
    *) printf '%s\n' "$output" >&2; exit 1 ;;
esac
plan SMOLLM_VARIANT=mistral7b SMOLLM_CONTEXTS='24576 4096' SMOLLM_GENERATED=1024 \
    SMOLLM_CHUNK=4096 SMOLLM_DIRECT_BF16_GEMM=1 SMOLLM_FAST_GATE=0 SMOLLM_LIBTORCH=1 SMOLLM_OFFLINE=1 \
    SMOLLM_TRACE_TOKENS=1 SMOLLM_KV_PREALLOCATE=1 SMOLLM_COLD_CACHE=1 | "$runner" -e '
    local record = require("snowmoon.core.json").decode(io.read("*a"))
    assert(record.model == "mistralai/Mistral-7B-v0.3" and #record.contexts == 2)
    assert(record.contexts[1] == 24576 and record.contexts[2] == 4096 and record.generated == 1024)
    assert(record.snowmoon_prefill_chunk == 4096 and record.direct_bf16_gemm == 1 and record.fast_gate == 0)
    assert(record.libtorch == 1 and record.offline == 1 and record.trace_tokens == 1)
    assert(record.snowmoon_kv_preallocate == 1 and record.snowmoon_cold_cache == 1)
'

rejected() {
    expected=$1
    shift
    if output=$(plan "$@" 2>&1); then
        echo "Unexpectedly accepted: $*" >&2
        exit 1
    fi
    case "$output" in
        *"$expected"*) ;;
        *) printf 'Expected "%s", got "%s"\n' "$expected" "$output" >&2; exit 1 ;;
    esac
}

rejected 'Repeated context 8192' SMOLLM_CONTEXTS='8192 8192'
rejected 'Unsupported context 512' SMOLLM_CONTEXTS=512
rejected 'exceed its 32768-token context' SMOLLM_VARIANT=mistral7b SMOLLM_CONTEXTS=32768
rejected 'Invalid SMOLLM_CHUNK' SMOLLM_CHUNK=0
rejected 'Invalid SMOLLM_GENERATED' SMOLLM_GENERATED=9999999999999999999999
rejected 'Unsupported hardware profile' SMOLLM_HARDWARE=unknown
rejected 'requires SMOLLM_VARIANT=mistral7b' SMOLLM_LIBTORCH=1
rejected 'SMOLLM_TRACE_TOKENS must be 0 or 1' SMOLLM_TRACE_TOKENS=yes
rejected 'SMOLLM_KV_PREALLOCATE must be 0 or 1' SMOLLM_KV_PREALLOCATE=yes
rejected 'SMOLLM_COLD_CACHE must be 0 or 1' SMOLLM_COLD_CACHE=yes
rejected 'SMOLLM_COLD_CACHE must be 0 or 1' SMOLLM_COLD_CACHE=00
rejected 'Invalid SMOLLM_TRIALS' SMOLLM_TRIALS=1e3
printf '%s\n' 'PASS inference benchmark defaults, named cases, offline LibTorch plan, and invalid settings'

policy=benchmarks/inference/config/mistral-24k-policy.json
contract=benchmarks/check.lua
describe() {
    SNOWMOON_TEST_RUNTIME=$1 SNOWMOON_TEST_CONTEXT=$2 "$runner" -e '
        local json = require("snowmoon.core.json")
        local adapter = require("benchmarks.inference.contract_adapter")
        print(json.encode(adapter.describe(json.decode(io.read("*a")), os.getenv("SNOWMOON_TEST_RUNTIME"),
            tonumber(os.getenv("SNOWMOON_TEST_CONTEXT")))))
    '
}
clean_env bash benchmarks/inference/run.sh --only mistral-24k --plan > "$work/runner.json"
describe libtorch-static 24576 < "$work/runner.json" > "$work/plan.json"
"$runner" "$contract" preflight "$policy" "$work/plan.json" > "$work/status.json"
"$runner" -e '
    local json = require("snowmoon.core.json")
    local status = json.decode(io.read("*a"))
    assert(status.ok and status.runtime == "libtorch-static" and #status.failures == 0)
    assert(#status.unavailable == 1 and status.unavailable[1]:match("device_memory_spike"))
' < "$work/status.json"

"$runner" -e '
    local json = require("snowmoon.core.json")
    local policy = json.decode(io.read("*a"))
    policy.metrics.device_memory_spike.optional = nil
    policy.metrics.request_latency.min_samples = 4
    print(json.encode(policy))
' < "$policy" > "$work/strict.json"
status=0
"$runner" "$contract" preflight "$work/strict.json" "$work/plan.json" > "$work/status.json" || status=$?
[ "$status" = 1 ]
"$runner" -e '
    local status = require("snowmoon.core.json").decode(io.read("*a"))
    assert(not status.ok and #status.failures == 2)
    assert(status.failures[1]:match("device_memory_spike"))
    assert(status.failures[2]:match("planned 3 samples"))
' < "$work/status.json"

clean_env bash benchmarks/inference/run.sh --only smollm3-8k --plan > "$work/runner.json"
if describe libtorch-static 8192 < "$work/runner.json" > "$work/plan.json" 2> "$work/error"; then
    echo 'Unexpectedly planned a disabled runtime' >&2
    exit 1
fi
grep -Fq 'does not enable runtime libtorch-static' "$work/error"
printf '%s\n' 'PASS benchmark preflight checks runtime, required collectors, and sample counts'

plan SMOLLM_VARIANT=mistral7b SMOLLM_CONTEXTS='2048 24576' SMOLLM_LIBTORCH=1 SMOLLM_TRACE_TOKENS=1 \
    | "$runner" -e '
    local source = require("snowmoon.core.json").decode(io.read("*a"))
    local jobs = require("benchmarks.inference.contract_adapter").jobs(source, "results", "weights", "luajit")
    assert(#jobs == 13 and jobs[1].name == "Build LibTorch reference")
    assert(jobs[4].name == "packed 2048" and jobs[4].command[5] == "SMOLLM_PROBE=results/packed.logits.json")
    assert(jobs[7].output == "results/2048-summary.json" and jobs[13].output == "results/24576-summary.json")
    assert(jobs[10].name == "packed 24576" and jobs[10].command[3] == "SMOLLM_PROBE")
    assert(jobs[10].command[4] == "SMOLLM_TOKEN_TRACE=results/24576-packed.tokens.json")
    assert(jobs[10].command[5] == "SMOLLM_VARIANT=mistral7b")
    assert(jobs[10].command[14] == "SMOLLM_SUSTAINED_MS=0" and jobs[10].command[15] == "SMOLLM_FIXED_DECODE=0")
    assert(jobs[10].command[16] == "timeout")
'

native_plan() {
    env -i PATH="$PATH" SNOWMOON_LUAJIT="$runner" ./bin/snowmoon bench inference mistral-24k \
        --hardware rtx4090 --checkpoint "$work/cache = verified" --offline "$@"
}
native_plan --plan > "$work/native-plan.json"
native_plan --preflight --output "$work/run"
cmp "$work/native-plan.json" "$work/run/plan.json"
"$runner" - "$work/run" <<'LUA'
local json = require("snowmoon.core.json")
local contract = require("benchmarks.contract")
local directory = arg[1]
local preflight = contract.read_json(directory .. "/preflight.json")
assert(preflight.ok and #preflight.cells == 5)
local plan = contract.read_json(directory .. "/plan.json")
local policy = contract.read_json(directory .. "/policy.json")
assert(plan.gpu.capability == "8.9" and plan.gpu.min_free_mib == 36864)
assert(plan.checkpoint_directory:match("/cache = verified$"))
assert(policy.case == plan.case and policy.inputs.checkpoint_revision == plan.checkpoint_revision)
assert(policy.metrics.request_latency.min_samples == 3)
for _, cell in ipairs(preflight.cells) do
    local mode = cell.runtime
    local snowmoon = mode == "packed" or mode == "separate"
    local file = assert(io.open(directory .. "/24576-" .. mode .. ".jsonl", "w"))
    assert(file:write(json.encode({ stage = "load" }), "\n"))
    for trial = 1, plan.trials do
        assert(file:write(json.encode({ trial = trial, context = 24576, generated = plan.generated,
            runtime = snowmoon and "Snowmoon" or (mode == "torch" and "PyTorch" or "LibTorch"),
            precision = snowmoon and "bf16-fast" or "bfloat16", projections = mode,
            cache = mode == "libtorch-static" and "preallocated" or "dynamic",
            kv_preallocate = plan.snowmoon_kv_preallocate, cold_cache = plan.snowmoon_cold_cache,
            prefill_chunk = plan.snowmoon_prefill_chunk, total_ms = 20 + trial,
            ttft_ms = 5, decode_ms = 15 + trial, peak_reserved_bytes = trial * 100,
            peak_allocated_bytes = trial * 50, first_token = 1, last_token = 2 }), "\n"))
    end
    assert(file:close())
end
LUA

mkdir "$work/shims" "$work/replay"
cp "$work/run/plan.json" "$work/run/policy.json" "$work/replay/"
cat > "$work/shims/timeout" <<'SH'
#!/bin/sh
set -eu
if [ "$1" = '110s' ]; then exit 0; fi
shift 2
[ "$SMOLLM_SUSTAINED_MS" = "${SNOWMOON_TEST_DURATION_MS:-0}" ]
case "$2" in
    */torch_reference.py) mode=torch; context=$4; probe=${10:-} ;;
    */long_context.lua) mode=${7:-separate}; context=$5; probe=${SMOLLM_PROBE:-} ;;
    *) mode=libtorch; context=$4; probe=${7:-}
        if [ "$LIBTORCH_STATIC_CACHE" = 1 ]; then mode=libtorch-static; fi ;;
esac
if [ "${SNOWMOON_TEST_FAIL_RUNTIME:-}" = "$mode" ]; then
    printf '%s\n' 'fixture runtime failure' >&2
    exit 23
fi
if [ -n "$probe" ]; then printf '%s\n' '[0,1]' > "$probe"; fi
cat "$SNOWMOON_TEST_TRIAL_DIR/$context-$mode.jsonl"
SH
chmod +x "$work/shims/timeout"
controller=benchmarks/inference/contract_run.lua
PATH="$work/shims:$PATH" SNOWMOON_TEST_TRIAL_DIR="$work/run" \
    "$runner" "$controller" run "$work/replay" "$work/checkpoint with spaces" "$runner" 1 > "$work/replay.log"
"$runner" "$controller" grade "$work/replay" > "$work/replay-grade.json"
test -s "$work/replay/24576-summary.json"

compare() {
    SNOWMOON_LUAJIT="$runner" ./bin/snowmoon bench compare "$work/run" "$work/replay" --metric request_latency --json "$@"
}
compare > "$work/comparison.json"
status=0
compare --max-regression-pct 5 > "$work/comparison.json" 2> "$work/comparison.stderr" || status=$?
[ "$status" = 2 ]
grep -Fq 'require matching captured CUDA environments' "$work/comparison.stderr"
cat > "$work/run/environment.json" <<'JSON'
{"schema":"snowmoon.benchmark.cuda_environment.v1","gpu_uuid":"GPU-01234567-89ab-cdef-0123-456789abcdef","gpu_name":"fixture GPU","capability":"8.9","memory_bytes":51539607552,"driver":"fixture driver","torch":"fixture torch","cuda":"fixture cuda","cpu_threads":4}
JSON
cp "$work/run/environment.json" "$work/replay/environment.json"
compare --max-regression-pct 5 > "$work/comparison.json"
"$runner" -e '
    local json = require("snowmoon.core.json")
    for line in io.lines() do
        local row = json.decode(line)
        if row.trial then row.total_ms = row.total_ms + 10; row.decode_ms = row.decode_ms + 5 end
        print(json.encode(row))
    end
' < "$work/run/24576-torch.jsonl" > "$work/replay/24576-torch.jsonl"
status=0
compare --max-regression-pct 5 > "$work/comparison.json" || status=$?
[ "$status" = 1 ]
"$runner" -e '
    local result = require("snowmoon.core.json").decode(io.read("*a"))
    assert(not result.ok and result.host_match == "matched" and #result.rows == 5)
    local torch = result.rows[1]
    assert(torch.runtime == "torch" and torch.baseline == 22 and torch.candidate == 32 and torch.baseline_samples == 3)
    for i = 2, #result.rows do assert(result.rows[i].regression_pct == 0) end
' < "$work/comparison.json"
status=0
SNOWMOON_LUAJIT="$runner" ./bin/snowmoon bench compare "$work/run" "$work/replay" \
    --metric decode_throughput --max-regression-pct 5 --json > "$work/comparison.json" || status=$?
[ "$status" = 1 ]
"$runner" -e '
    local torch = require("snowmoon.core.json").decode(io.read("*a")).rows[1]
    assert(torch.candidate < torch.baseline and torch.regression_pct > 22 and torch.regression_pct < 23)
' < "$work/comparison.json"
"$runner" -e '
    local json = require("snowmoon.core.json")
    local plan = json.decode(io.read("*a"))
    plan.fast_gate = 1 - plan.fast_gate
    print(json.encode(plan))
' < "$work/run/plan.json" > "$work/replay/plan.json"
status=0
compare > "$work/comparison.json" 2> "$work/comparison.stderr" || status=$?
[ "$status" = 2 ]
grep -Fq 'run plans differ in fast_gate' "$work/comparison.stderr"
compare --vary fast_gate > "$work/comparison.json"
printf '%s\n' 'PASS saved-run comparison, host guard, regression limit, and explicit plan variation'

mkdir "$work/failed"
cp "$work/run/plan.json" "$work/failed/"
status=0
PATH="$work/shims:$PATH" SNOWMOON_TEST_TRIAL_DIR="$work/run" SNOWMOON_TEST_FAIL_RUNTIME=packed \
    "$runner" "$controller" run "$work/failed" "$work/checkpoint with spaces" "$runner" 1 \
    > "$work/failed.log" 2> "$work/failed.stderr" || status=$?
[ "$status" = 23 ]
grep -Fq 'fixture runtime failure' "$work/failed/24576-packed.stderr.log"
test -s "$work/failed/24576-separate.jsonl"
test ! -e "$work/failed/24576-libtorch.jsonl"
printf '%s\n' 'PASS Lua execution matrix, raw evidence, and worker exit status'

env -i PATH="$PATH" SNOWMOON_LUAJIT="$runner" ./bin/snowmoon bench inference mistral-24k \
    --offline --duration-seconds 1 --gpu-sample-ms 50 --gpu GPU-01234567-89ab-cdef-0123-456789abcdef \
    --preflight --output "$work/soak"
mkdir "$work/soak-fixture"
"$runner" - "$work/run" "$work/soak-fixture" <<'LUA'
local json = require("snowmoon.core.json")
for _, runtime in ipairs({ "torch", "packed", "libtorch", "libtorch-static" }) do
    local name = "/24576-" .. runtime .. ".jsonl"
    local output = assert(io.open(arg[2] .. name, "w"))
    for line in io.lines(arg[1] .. name) do
        local row = json.decode(line)
        if row.trial then
            row.total_ms, row.decode_ms = 400, 395
            row.prefill_pool = { peak_allocated_bytes = 30, peak_reserved_bytes = 50 }
            row.decode_pool = { reserved_bytes = 100, peak_allocated_bytes = 80, peak_reserved_bytes = 100 }
            if runtime == "packed" then row.prefill_chunk, row.kv_preallocate, row.cold_cache = 4096, 1, 1 end
        end
        assert(output:write(json.encode(row), "\n"))
    end
    assert(output:close())
end
LUA
cat > "$work/shims/stdbuf" <<'SH'
#!/bin/sh
shift
exec "$@"
SH
cat > "$work/shims/nvidia-smi" <<'SH'
#!/bin/sh
printf '%s\n' 'timestamp, memory.used [MiB], utilization.gpu [%]' \
    '2026/12/30 12:00:00.000, 100 MiB, 0 %' '2026/12/30 12:00:00.050, 160 MiB, 90 %'
exec sleep 30
SH
chmod +x "$work/shims/stdbuf" "$work/shims/nvidia-smi"
PATH="$work/shims:$PATH" SNOWMOON_TEST_TRIAL_DIR="$work/soak-fixture" SNOWMOON_TEST_DURATION_MS=1000 \
    "$runner" "$controller" run "$work/soak" "$work/checkpoint" "$runner" 1 > "$work/soak.log"
"$runner" "$controller" grade "$work/soak" > "$work/soak-grade.json"
"$runner" -e '
    local report = require("snowmoon.core.json").decode(io.read("*a"))
    assert(report.ok and #report.cells == 4)
    for _, cell in ipairs(report.cells) do
        local metrics = cell.result.metrics
        assert(metrics.measured_request_time.value == 1200)
        assert(metrics.device_memory_peak.value == 160 * 1024 ^ 2 and metrics.device_memory_peak.samples == 2)
        assert(metrics.device_memory_growth.value == 60 * 1024 ^ 2)
    end
' < "$work/soak-grade.json"
test -s "$work/soak/24576-packed.summary.json"
test ! -e "$work/soak/24576-separate.jsonl"
printf '%s\n' 'PASS duration profile, GPU telemetry lifecycle, and sampled memory grading'

SNOWMOON_LUAJIT="$runner" ./bin/snowmoon bench grade "$work/run" > "$work/grade.json"
"$runner" -e '
    local report = require("snowmoon.core.json").decode(io.read("*a"))
    assert(report.ok and #report.cells == 5)
    for _, cell in ipairs(report.cells) do
        assert(cell.ok and cell.unavailable[1] == "device_memory_spike")
        assert(cell.result.metrics.request_latency.value == 22 and cell.result.metrics.reserved_memory_peak.value == 300)
    end
' < "$work/grade.json"

"$runner" -e '
    local json = require("snowmoon.core.json")
    local policy = json.decode(io.read("*a"))
    policy.metrics.request_latency.max = 20
    print(json.encode(policy))
' < "$policy" > "$work/run/policy.json"
status=0
"$runner" benchmarks/inference/contract_run.lua grade "$work/run" > "$work/grade.json" || status=$?
[ "$status" = 1 ]
"$runner" -e '
    local report = require("snowmoon.core.json").decode(io.read("*a"))
    assert(not report.ok and #report.cells == 5)
    assert(report.cells[1].failures[1] == "request_latency: 22 ms above 20")
' < "$work/grade.json"

mv "$work/run/24576-libtorch-static.jsonl" "$work/trials.jsonl"
status=0
"$runner" benchmarks/inference/contract_run.lua grade "$work/run" > "$work/grade.json" || status=$?
[ "$status" = 2 ]
"$runner" -e '
    local report = require("snowmoon.core.json").decode(io.read("*a"))
    assert(#report.cells == 5 and report.cells[1].result and report.cells[5].error:match("24576%-libtorch%-static.jsonl"))
' < "$work/grade.json"
printf '%s\n' 'PASS benchmark CLI preflight, full grading, threshold failure, and incomplete evidence'

"$runner" -e '
    local json = require("snowmoon.core.json")
    for line in io.lines() do
        local row = json.decode(line)
        if row.trial then row.decode_input = "fixed-v1" end
        print(json.encode(row))
    end
' < "$work/trials.jsonl" > "$work/run/24576-libtorch-static.jsonl"
status=0
"$runner" "$controller" grade "$work/run" > "$work/grade.json" || status=$?
[ "$status" = 2 ]
grep -Fq 'fixed-token diagnostic cannot be graded as greedy inference' "$work/grade.json"
