#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu

rocks=$1
prefix=$2
rock=$3
source=$4
device=$5
corpus=${6:-}
baseline=${7:-}
runner="$prefix/bin/luajit"

case "$device" in
    cpu|cuda) ;;
    *) printf '%s\n' 'Expected cpu or cuda' >&2; exit 1 ;;
esac
case "$baseline" in
    ''|/*) ;;
    *) baseline="$PWD/$baseline" ;;
esac

checksum() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"
    else shasum -a 256 "$1"
    fi
}

scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
mkdir "$scratch/consumer"
checksum "$rock"
tree="$scratch/installed tree"
"$rocks" --lua-dir="$prefix" --lua-version=5.1 --tree="$tree" \
    install --deps-mode=one "$rock"

installed="$tree/share/lua/5.1"
for name in LICENSE LICENSE-BSD-3-Clause; do
    cmp "$source/$name" "$tree/lib/luarocks/rocks-5.1/snowmoon"/*/doc/"$name"
done
diff -r "$source/snowmoon" "$installed/snowmoon"
cmp "$source/snowmoon.lua" "$installed/snowmoon.lua"

cp "$source/examples/quickstart.lua" "$scratch/consumer/"
unset LUA_INIT LUA_INIT_5_1
(
    cd "$scratch/consumer"
    unset LUA_PATH LUA_CPATH SNOWMOON_LUAJIT
    install -d "$tree/libexec/snowmoon"
    install -m 755 "$runner" "$tree/libexec/snowmoon/luajit"
    launcher="$tree/bin/snowmoon"
    "$launcher" run quickstart.lua "$device"
    sh "$source/tests/release/launcher.sh" "$launcher" "$device"
)
cp -R "$source/tests/release/consumer" "$scratch/training project"
(
    cd "$scratch/training project"
    unset LUA_PATH LUA_CPATH SNOWMOON_LUAJIT
    sh check.sh "$tree/bin/snowmoon" "$device"
)
if [ -z "$corpus" ]; then exit 0; fi

case "$corpus" in
    /*) ;;
    *) corpus="$PWD/$corpus" ;;
esac
expected=86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed
if [ ! -f "$corpus" ] || [ "$(checksum "$corpus" | awk '{print $1}')" != "$expected" ]; then
    printf 'Missing or mismatched Tiny Shakespeare corpus at %s\n' "$corpus" >&2
    exit 1
fi

mkdir "$scratch/suite"
cp -R "$source/tests" "$source/examples" "$scratch/suite/"
cd "$scratch/suite"
export LUA_PATH="$installed/?.lua;$scratch/suite/?.lua" LUA_CPATH="$tree/lib/lua/5.1/?.so"
"$runner" tests/interop/dlpack_test.lua "$device"
"$runner" tests/core/float64_test.lua "$device"
"$runner" tests/precision.lua "$device"
"$runner" tests/core/float16_test.lua "$device"
"$runner" tests/optim/grad_scaler_test.lua "$device"
"$runner" tests/optim/master_weights_test.lua "$device"
"$runner" tests/autograd/value_and_grad_test.lua "$device"
"$runner" tests/autograd/higher_order_test.lua "$device"
"$runner" tests/autograd/forward_test.lua "$device"
"$runner" tests/jit/vmap_test.lua "$device"
"$runner" tests/jit/module_test.lua "$device"
"$runner" tests/jit/cuda_graph_test.lua "$device"
"$runner" tests/backend/cuda/stream_test.lua "$device"
"$runner" tests/jit/random_test.lua "$device"
"$runner" tests/nn/batch_norm_remat_test.lua "$device"
"$runner" tests/nn/activation_linear_test.lua "$device"
"$runner" tests/nn/quantized_linear_test.lua "$device"
"$runner" tests/autograd/custom_operator_test.lua "$device"
"$runner" tests/jit/custom_operator_test.lua "$device"
"$tree/bin/snowmoon" run tests/data/prefetch_test.lua
"$tree/bin/snowmoon" run tests/data/jsonl_test.lua
"$tree/bin/snowmoon" run tests/data/csv_test.lua
"$tree/bin/snowmoon" run tests/data/shard_test.lua
"$runner" tests/checkpoint.lua "$device"
"$runner" tests/checkpoint/safetensors_test.lua "$device"
"$runner" tests/nn/lora_test.lua "$device"
"$runner" tests/nn/kv_cache_test.lua "$device"
"$runner" tests/ops/token_sampling_test.lua "$device"
"$runner" tests/jit/onnx_export_test.lua
TEST_DEVICE="$device" "$runner" -e 'require("tests.nn.scaled_dot_product_attention_test")(os.getenv("TEST_DEVICE"))'
TEST_DEVICE="$device" "$runner" -e 'require("tests.nn.rope_test")(os.getenv("TEST_DEVICE"))'
TEST_DEVICE="$device" "$runner" -e 'require("tests.nn.rms_norm_test")(os.getenv("TEST_DEVICE"))'
TEST_DEVICE="$device" "$runner" -e 'require("tests.nn.swiglu_test")(os.getenv("TEST_DEVICE"))'
TEST_DEVICE="$device" "$runner" -e 'require("tests.ops.primitives.silu_test")(os.getenv("TEST_DEVICE"))'
TEST_DEVICE="$device" "$runner" -e 'require("tests.asr")(os.getenv("TEST_DEVICE"))'

export GPT_VALIDATION_BATCHES=4
"$runner" examples/tiny_gpt/tiny_gpt.lua "$corpus" 4 "$device" "$scratch/full.ckpt" > "$scratch/full.log"
"$runner" examples/tiny_gpt/tiny_gpt.lua "$corpus" 2 "$device" "$scratch/half.ckpt" > "$scratch/half.log"
"$runner" examples/tiny_gpt/tiny_gpt.lua "$corpus" 4 "$device" "$scratch/resumed.ckpt" "$scratch/half.ckpt"
"$runner" tests/release/compare_checkpoints.lua "$scratch/full.ckpt" "$scratch/resumed.ckpt"
cmp "$scratch/full.ckpt" "$scratch/resumed.ckpt"
printf '%s\n' 'Restarted and uninterrupted checkpoints are byte-identical.'
"$runner" tests/release/large_embedding.lua "$device"
"$runner" tests/performance.lua "$baseline" "$device"
