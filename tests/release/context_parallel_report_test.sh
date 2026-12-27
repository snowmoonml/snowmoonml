#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
runner=$1
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT

export REPORT_FIXTURE_LUA="$runner"
cat >"$scratch/worker" <<'EOF'
#!/bin/sh
set -eu
if [ "$1" != benchmarks/stage4/context_parallel.lua ]; then
    exec "$REPORT_FIXTURE_LUA" "$@"
fi
rank=$4
if [ "$rank" = 0 ]; then
    touch "$3"
    steps=2,8,3
else
    steps=8,3,2
    if [ "${FAIL_WORKER:-0}" = 1 ]; then exit 3; fi
fi
for context in 16 32; do
    printf 'STAGE4 context_parallel rank=%s/%s mode=%s partition=%s context=%s local_time=%s warmup_updates=1 measured_updates=3 hidden=16 layers=1 loss=2 step_ms=3 collective_wait_ms=1 collective_wait_calls=6 cuda_allocated_before=19 cuda_reserved_before=23 cuda_peak_allocated=31 cuda_peak_reserved=47 step_samples_ms=%s wait_samples_ms=1,1,1\n' \
        "$rank" "$5" "$SNOWMOON_CP_MODE" "$SNOWMOON_CP_PARTITION" "$context" "$((context / 2))" "$steps"
done
EOF
chmod +x "$scratch/worker"
export SNOWMOON_CP_CONTEXTS=16,32 CUDA_VISIBLE_DEVICES=0,1
sweep=benchmarks/stage4/context_parallel_sweep.sh
report=benchmarks/stage4/context_parallel_report.lua
sh "$sweep" "$scratch/worker" "$scratch/sweep"
log="$scratch/sweep/ranks.log"
"$runner" - "$scratch/sweep/report.jsonl" <<'EOF'
local json = require("snowmoon.core.json")
local count = 0
for line in io.lines(arg[1]) do
    local row = json.decode(line)
    assert(#row.rank_measurements == 2 and row.slowest_rank_step_ms == 3)
    assert(row.median_of_slowest_update_ms == 8 and row.max_rank_reserved_bytes == 47)
    count = count + 1
end
assert(count == 8)
EOF

fail() {
    if "$runner" "$report" "$scratch/altered.log" 16,32 2 >"$scratch/out" 2>"$scratch/error"; then
        printf 'Expected report rejection for %s\n' "$1" >&2
        exit 1
    fi
    test ! -s "$scratch/out"
    grep -F "$1" "$scratch/error" >/dev/null
}

sed '/ context=32 /d' "$log" >"$scratch/altered.log"
fail 'missing or has extra lengths'
sed '/rank=1\/2 mode=ring partition=zigzag context=16 /d' "$log" >"$scratch/altered.log"
fail 'missing rank in ring/zigzag'
sed 's/wait_samples_ms=1,1,1/wait_samples_ms=1,9,1/' "$log" >"$scratch/altered.log"
fail 'collective wait exceeds its update duration'
sed 's/cuda_allocated_before=19/cuda_allocated_before=32/' "$log" >"$scratch/altered.log"
fail 'inconsistent context parallel timing or memory'
sed 's/ step_samples_ms=.*$//' "$log" >"$scratch/altered.log"
fail 'missing per-update context parallel samples'
"$runner" "$report" "$scratch/altered.log" >"$scratch/legacy.jsonl"
test "$(wc -l <"$scratch/legacy.jsonl")" -eq 8

if FAIL_WORKER=1 sh "$sweep" "$scratch/worker" "$scratch/failed" >"$scratch/out" 2>&1; then
    printf '%s\n' 'Expected sweep rejection after a worker failure' >&2
    exit 1
fi
test ! -e "$scratch/failed/report.jsonl"
echo 'PASS context parallel release report with synthetic workers and timing and completeness checks'
