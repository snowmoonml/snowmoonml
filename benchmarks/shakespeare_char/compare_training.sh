#!/bin/sh
set -eu
runner=$1
mode=${2#compare-}
baseline= candidate= early= compare_libtorch=
steps=128
collection_override='local backward = require("snowmoon.autograd.backward")
local apply = backward.apply_with_collections
backward.apply_with_collections = function(result, seed, collect)
    return apply(result, seed, collect, schedule)
end'
attention_replay='require("benchmarks.shakespeare_char.attention_replay").install(mode)'
case "$mode" in
    allocator)
        patch -s -o candidate-training.lua examples/tiny_gpt/shakespeare_char_training.lua \
            < benchmarks/shakespeare_char/collect_after_zero_grad.patch
        candidate='package.loaded["examples.tiny_gpt.shakespeare_char_training"] = dofile("candidate-training.lua")'
        ;;
    pointwise)
        mkdir baseline
        tar -xzf "$3" -C baseline snowmoon/backend/cuda/kernels.lua snowmoon/backend/cuda/elementwise.lua
        baseline='package.loaded["snowmoon.backend.cuda.kernels"] = dofile("baseline/snowmoon/backend/cuda/kernels.lua")
package.loaded["snowmoon.backend.cuda.elementwise"] = dofile("baseline/snowmoon/backend/cuda/elementwise.lua")'
        compare_libtorch=1
        ;;
    size-classes)
        mkdir baseline
        tar -xzf "$3" -C baseline snowmoon/backend/cuda/allocator.lua
        baseline='package.loaded["snowmoon.backend.cuda.allocator"] = dofile("baseline/snowmoon/backend/cuda/allocator.lua")'
        ;;
    gradient-lifetime)
        mkdir baseline
        tar -xzf "$3" -C baseline snowmoon/autograd/backward.lua
        baseline='local backward = dofile("baseline/snowmoon/autograd/backward.lua")
backward.apply_with_collections = backward.apply
package.loaded["snowmoon.autograd.backward"] = backward'
        candidate='local backward = require("snowmoon.autograd.backward")
local apply = backward.apply_with_collections
backward.apply_with_collections = function(result, seed) return apply(result, seed) end'
        ;;
    gradient-collection)
        baseline='local backward = require("snowmoon.autograd.backward")
local apply = backward.apply_with_collections
backward.apply_with_collections = function(result, seed) return apply(result, seed) end'
        candidate="local schedule
$collection_override"
        ;;
    select-accumulation)
        mkdir baseline
        tar -xzf "$3" -C baseline snowmoon/autograd/backward.lua snowmoon/ops/primitives/views.lua
        baseline='package.preload["snowmoon.autograd.backward"] = function()
    return dofile("baseline/snowmoon/autograd/backward.lua")
end
package.preload["snowmoon.ops.primitives.views"] = function()
    return dofile("baseline/snowmoon/ops/primitives/views.lua")
end'
        "$runner" tests/autograd_graph.lua cuda
        ;;
    select-slice)
        baseline='require("snowmoon.ops.registry").add_gradient_slice = function(destination, source)
    destination:add_(source)
end'
        compare_libtorch=1
        "$runner" tests/autograd_graph.lua cuda
        ;;
    attention-weights)
        mkdir baseline
        tar -xzf "$3" -C baseline snowmoon/backend/cuda/kernels.lua snowmoon/backend/cuda/softmax.lua
        baseline='package.loaded["snowmoon.backend.cuda.kernels"] = dofile("baseline/snowmoon/backend/cuda/kernels.lua")
package.loaded["snowmoon.backend.cuda.softmax"] = dofile("baseline/snowmoon/backend/cuda/softmax.lua")'
        steps=32
        "$runner" -e 'require("tests.nn.attention_test")("cuda")'
        ;;
    layer-norm-stats)
        mkdir baseline
        tar -xzf "$3" -C baseline snowmoon/backend/cuda/kernels.lua snowmoon/backend/cuda/layer_norm.lua \
            snowmoon/nn/layer_norm.lua snowmoon/ops/composites/layer_norm.lua
        baseline='for _, module in ipairs({
    "snowmoon.backend.cuda.kernels", "snowmoon.backend.cuda.layer_norm",
    "snowmoon.nn.layer_norm", "snowmoon.ops.composites.layer_norm",
}) do
    local source = "baseline/" .. module:gsub("%.", "/") .. ".lua"
    package.preload[module] = function() return dofile(source) end
end'
        steps=32
        "$runner" -e 'require("tests.nn.layer_norm_test")("cuda")'
        ;;
    attention-dropout)
        baseline='local name = "snowmoon.ops.composites.causal_softmax"
local softmax, dropout = require(name), require("snowmoon.ops.composites.dropout")
package.loaded[name] = function(scores, divisor, mask, probability, seed)
    local weights = softmax(scores, divisor, mask)
    if probability ~= nil then return dropout(weights, probability, seed) end
    return weights
end'
        steps=32
        "$runner" -e 'require("tests.nn.attention_test")("cuda")'
        g++ -std=c++17 -O2 -I/usr/local/cuda/include -I/opt/libtorch/include \
            -I/opt/libtorch/include/torch/csrc/api/include benchmarks/shakespeare_char/attention_reference.cpp \
            -L/opt/libtorch/lib -L/usr/local/cuda/lib64 -Wl,-rpath,/opt/libtorch/lib \
            -Wl,--allow-shlib-undefined -Wl,--no-as-needed -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -lcudart \
            -o attention-reference
        ./attention-reference > attention-reference.log
        cat attention-reference.log
        ;;
    single-use-backward)
        candidate="local schedule
$collection_override"
        baseline="$candidate
require(\"snowmoon.autograd.tape\").single_use = function(_, fn, ...) return fn(...) end"
        steps=32
        "$runner" tests/autograd_graph.lua cuda
        ;;
    single-use-collections)
        baseline="local schedule
$collection_override"
        early="local schedule = { 1 / 3 }
$collection_override"
        candidate="local schedule = { 1 / 3, 2 / 3 }
$collection_override"
        steps=32
        "$runner" tests/autograd_graph.lua cuda
        ;;
    attention-replay|attention-replay-collect)
        early="local mode = \"probabilities\"
$attention_replay"
        candidate="local mode = \"attention\"
$attention_replay"
        if [ "$mode" = attention-replay-collect ]; then
            collect_forward='local backward = require("snowmoon.autograd.backward")
local apply, collect = backward.apply_with_collections, require("snowmoon.core.memory").collect
backward.apply_with_collections = function(...)
    collect()
    return apply(...)
end'
            early="$early
$collect_forward"
            candidate="$candidate
$collect_forward"
        fi
        steps=32
        "$runner" tests/autograd_graph.lua cuda
        "$runner" -e 'require("tests.nn.attention_test")("cuda")'
        "$runner" -e 'require("benchmarks.shakespeare_char.attention_replay").verify("cuda")'
        ;;
    *) exit 2 ;;
esac
export SNOWMOON_CHAR_MATMUL=bfloat16 SNOWMOON_CHAR_REPORT_EACH=1
unset SNOWMOON_CHAR_PROFILE SNOWMOON_CHAR_OP_PROFILE

training=examples/tiny_gpt/shakespeare_char.lua
corpus=build/tiny-shakespeare.txt

if [ -n "$compare_libtorch" ]; then
    "$runner" benchmarks/shakespeare_char/fixture.lua "$corpus" fixture.bin "$steps" 8
    /opt/shakespeare-char fixture.bin "$steps" 8 8 dropout bfloat16 > libtorch-1.log
fi
"$runner" -e "$baseline" "$training" "$corpus" "$steps" cuda 8 8 baseline.chk > baseline-1.log
if [ -n "$early" ]; then
    "$runner" -e "$early" "$training" "$corpus" "$steps" cuda 8 8 early.chk > early-1.log
    cmp baseline.chk early.chk
    rm early.chk
fi
"$runner" -e "$candidate" "$training" "$corpus" "$steps" cuda 8 8 candidate.chk > candidate-1.log
cmp baseline.chk candidate.chk
echo "PASS byte-identical checkpoint after $steps updates"
rm baseline.chk candidate.chk
"$runner" -e "$candidate" "$training" "$corpus" "$steps" cuda 8 8 > candidate-2.log
if [ -n "$early" ]; then
    "$runner" -e "$early" "$training" "$corpus" "$steps" cuda 8 8 > early-2.log
fi
"$runner" -e "$baseline" "$training" "$corpus" "$steps" cuda 8 8 > baseline-2.log
if [ -n "$compare_libtorch" ]; then
    /opt/shakespeare-char fixture.bin "$steps" 8 8 dropout bfloat16 > libtorch-2.log
fi

for trial in 1 2; do
    for variant in baseline candidate; do
        log="$variant-$trial.log"
        printf '%s\n' "$log"
        awk '/^(Training \||Validation)/' "$log"
        cut -d '|' -f 1-2 "$log" | awk '/^(Step |Validation )/' > "$log.losses"
    done
    cmp "baseline-$trial.log.losses" "candidate-$trial.log.losses"
    if [ -n "$early" ]; then
        log="early-$trial.log"
        printf '%s\n' "$log"
        awk '/^(Training \||Validation)/' "$log"
        cut -d '|' -f 1-2 "$log" | awk '/^(Step |Validation )/' > "$log.losses"
        cmp "baseline-$trial.log.losses" "$log.losses"
    fi
    if [ -n "$compare_libtorch" ]; then
        printf '%s\n' "libtorch-$trial.log"
        awk '/^(Training \||Validation)/' "libtorch-$trial.log"
        "$runner" benchmarks/shakespeare_char/compare_losses.lua "libtorch-$trial.log" "candidate-$trial.log" "$steps" libtorch
    fi
done
echo 'PASS identical logged losses across both trials'

profile() {
    step=$1
    label=$2
    shift 2
    SNOWMOON_CHAR_PROFILE=1 SNOWMOON_CHAR_PROFILE_STEP="$step" \
        nsys profile --trace=cuda --cuda-memory-usage=true --sample=none --cpuctxsw=none \
        --capture-range=cudaProfilerApi --capture-range-end=stop -o "$label" \
        "$runner" "$@" "$training" "$corpus" "$step" cuda 8 2 > "$label.log"
    nsys export --type=sqlite --output="$label.sqlite" "$label.nsys-rep" >> "$label.log"
}

profile_steps=32
if [ "$mode" = allocator ]; then profile_steps="2 32"; fi
for step in $profile_steps; do
    profile "$step" "baseline-step-$step" -e "$baseline"
    profile "$step" "candidate-step-$step" -e "$candidate"
done
case "$mode" in
    size-classes|gradient-lifetime|gradient-collection|select-accumulation|select-slice)
        "$runner" -e "$baseline" benchmarks/shakespeare_char/allocation_profile.lua "$corpus" "$mode" > baseline-allocations.log
        "$runner" -e "$candidate" benchmarks/shakespeare_char/allocation_profile.lua "$corpus" "$mode" > candidate-allocations.log
        ;;
    attention-weights|attention-dropout|single-use-backward|single-use-collections|attention-replay|attention-replay-collect)
        "$runner" -e "$baseline" benchmarks/shakespeare_char/memory_attribution.lua "$corpus" collect > baseline-memory.log
        "$runner" -e "$candidate" benchmarks/shakespeare_char/memory_attribution.lua "$corpus" collect > candidate-memory.log
        awk '/^Result /' baseline-memory.log > baseline-memory.result
        awk '/^Result /' candidate-memory.log > candidate-memory.result
        cmp baseline-memory.result candidate-memory.result
        if [ -n "$early" ]; then
            "$runner" -e "$early" benchmarks/shakespeare_char/memory_attribution.lua "$corpus" collect > early-memory.log
            awk '/^Result /' early-memory.log > early-memory.result
            cmp baseline-memory.result early-memory.result
        fi
        ;;
    layer-norm-stats)
        "$runner" -e "$baseline" benchmarks/shakespeare_char/peak_memory.lua "$corpus" > baseline-memory.log
        "$runner" -e "$candidate" benchmarks/shakespeare_char/peak_memory.lua "$corpus" > candidate-memory.log
        for variant in baseline candidate; do
            awk '/^Validation / {print $1, $2, $5} /^Step / {print}' "$variant-memory.log" > "$variant-memory.trace"
            awk '/^Peak |^Origin |^PASS /' "$variant-memory.log"
        done
        cmp baseline-memory.trace candidate-memory.trace
        ;;
esac
tar -czf "/tmp/char-$mode.tar.gz" ./*.log ./*.sqlite ./*.nsys-rep
