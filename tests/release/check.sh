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
archived_checkpoint=${SNOWMOON_RELEASE_CHECKPOINT:-}
kws_bundle=${SNOWMOON_RELEASE_KWS_BUNDLE:-}
gpt2_tokenizer=${SNOWMOON_RELEASE_GPT2_TOKENIZER:-}
save_rock=${SNOWMOON_RELEASE_SAVE_ROCK:-}
save_replay=${SNOWMOON_RELEASE_REPLAY_DIR:-}
dlpack_bridge=${SNOWMOON_RELEASE_DLPACK_BRIDGE:-}
mnist_data=${SNOWMOON_RELEASE_MNIST_DIR:-}
runner="$prefix/bin/luajit"

case "$device" in
    cpu|cuda) ;;
    *) printf '%s\n' 'Expected cpu or cuda' >&2; exit 1 ;;
esac
case "$baseline" in
    ''|/*) ;;
    *) baseline="$PWD/$baseline" ;;
esac
case "$archived_checkpoint" in
    ''|/*) ;;
    *) archived_checkpoint="$PWD/$archived_checkpoint" ;;
esac
case "$kws_bundle" in
    ''|/*) ;;
    *) kws_bundle="$PWD/$kws_bundle" ;;
esac
case "$gpt2_tokenizer" in
    ''|/*) ;;
    *) gpt2_tokenizer="$PWD/$gpt2_tokenizer" ;;
esac
case "$corpus" in
    ''|/*) ;;
    *) corpus="$PWD/$corpus" ;;
esac
case "$save_rock" in
    ''|/*) ;;
    *) save_rock="$PWD/$save_rock" ;;
esac
case "$save_replay" in
    ''|/*) ;;
    *) save_replay="$PWD/$save_replay" ;;
esac

checksum() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum
    else shasum -a 256
    fi
}

verify_checksum() (
    path=$1
    expected_checksum=$2
    label=${3:-$path}
    record=$(checksum < "$path")
    printf '%s  %s\n' "${record%% *}" "$label"
    if [ -n "$expected_checksum" ] && [ "${record%% *}" != "$expected_checksum" ]; then
        printf 'SHA-256 mismatch for %s\n' "$label" >&2
        exit 1
    fi
)

scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
mkdir "$scratch/consumer"
mkdir "$scratch/inputs"
rock_copy="$scratch/inputs/${rock##*/}"
cp "$rock" "$rock_copy"
rock_record=$(verify_checksum "$rock_copy" "${SNOWMOON_RELEASE_ROCK_SHA256:-}" "$rock")
printf '%s\n' "$rock_record"
rock_sha256=${rock_record%% *}
if [ -n "$archived_checkpoint" ]; then
    cp "$archived_checkpoint" "$scratch/inputs/checkpoint.chk"
    verify_checksum "$scratch/inputs/checkpoint.chk" "${SNOWMOON_RELEASE_CHECKPOINT_SHA256:-}" "$archived_checkpoint"
    archived_checkpoint="$scratch/inputs/checkpoint.chk"
fi
if [ -n "$kws_bundle" ]; then
    cp "$kws_bundle" "$scratch/inputs/kws.tar.gz"
    verify_checksum "$scratch/inputs/kws.tar.gz" "${SNOWMOON_RELEASE_KWS_BUNDLE_SHA256:?Set the expected KWS bundle SHA-256}" "$kws_bundle"
    kws_bundle="$scratch/inputs/kws.tar.gz"
fi
if [ -n "$corpus" ]; then
    expected_corpus=$(cat "$source/examples/tiny_gpt/shakespeare.sha256")
    test "${#expected_corpus}" -eq 64
    cp "$corpus" "$scratch/inputs/corpus.txt"
    verify_checksum "$scratch/inputs/corpus.txt" "$expected_corpus" "$corpus"
    corpus="$scratch/inputs/corpus.txt"
fi
if [ -n "$corpus" ] && [ -n "$dlpack_bridge" ]; then
    cp "$dlpack_bridge" "$scratch/inputs/dlpack-bridge.so"
    verify_checksum "$scratch/inputs/dlpack-bridge.so" \
        "${SNOWMOON_RELEASE_DLPACK_SHA256:?Set the expected DLPack bridge SHA-256}" "$dlpack_bridge"
    dlpack_bridge="$scratch/inputs/dlpack-bridge.so"
fi
if [ -n "$corpus" ] && [ "$device" = cpu ] && [ -n "$mnist_data" ]; then
    mkdir "$scratch/inputs/mnist"
    while read -r digest file; do
        cp "$mnist_data/$file" "$scratch/inputs/mnist/$file"
        verify_checksum "$scratch/inputs/mnist/$file" "$digest" "$mnist_data/$file"
    done <<'EOF'
ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db train-images-idx3-ubyte
65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5 train-labels-idx1-ubyte
0fa7898d509279e482958e8ce81c8e77db3f2f8254e26661ceb7762c4d494ce7 t10k-images-idx3-ubyte
ff7bcfd416de33731a308c3f266cc351222c34898ecbeaf847f06e48f7ec33f2 t10k-labels-idx1-ubyte
EOF
    mnist_data="$scratch/inputs/mnist"
fi
tree="$scratch/installed tree"
"$rocks" --lua-dir="$prefix" --lua-version=5.1 --tree="$tree" \
    install --deps-mode=one "$rock_copy"

installed="$tree/share/lua/5.1"
for name in LICENSE LICENSE-BSD-3-Clause; do
    cmp "$source/$name" "$tree/lib/luarocks/rocks-5.1/snowmoon"/*/doc/"$name"
done
cp -R "$source/snowmoon" "$scratch/source-snowmoon"
rm "$scratch/source-snowmoon/build_identity.lua"
cp "$installed/snowmoon/build_identity.lua" "$scratch/source-snowmoon/build_identity.lua"
diff -r "$scratch/source-snowmoon" "$installed/snowmoon"
cmp "$source/snowmoon.lua" "$installed/snowmoon.lua"
cmp "$source/bin/snowmoon" "$tree/bin/snowmoon"
rockspec="${rock##*/}"
rockspec="${rockspec%.rock}"
rockspec="${rockspec%.*}.rockspec"
source_checksum=$(sh "$source/scripts/package_source_checksum.sh" "$source" "$rockspec")
platform="$(uname -s | tr '[:upper:]' '[:lower:]')-$(uname -m)"
SNOWMOON_EXPECTED_SOURCE_CHECKSUM="$source_checksum" SNOWMOON_EXPECTED_PLATFORM="$platform" \
    SNOWMOON_EXPECTED_LUAJIT_REVISION="$(cat "$source/third-party/luajit.commit")" \
    LUA_PATH="$installed/?.lua" "$runner" -e '
local build = require("snowmoon.build_identity")
assert(build.format == 1 and type(build.id) == "string" and #build.id == 64 and build.id:match("^[0-9a-f]+$"),
    "installed artifact must carry a generated build identity")
assert(type(build.source_revision) == "string" and build.source_revision ~= "")
assert(build.source_checksum == os.getenv("SNOWMOON_EXPECTED_SOURCE_CHECKSUM"), "installed source checksum mismatch")
assert(build.luajit_revision == os.getenv("SNOWMOON_EXPECTED_LUAJIT_REVISION"), "installed LuaJIT revision mismatch")
assert(build.package_version == "0.1.1-1" and build.platform == os.getenv("SNOWMOON_EXPECTED_PLATFORM"),
    "installed package version or platform mismatch")
assert(type(build.docs_revision) == "string" and build.docs_revision ~= "")
local engine = os.getenv("SNOWMOON_ENGINE_REVISION")
local docs = os.getenv("SNOWMOON_DOCS_REVISION")
if engine and engine ~= "" then assert(build.source_revision == engine, "installed engine revision mismatch") end
if docs and docs ~= "" then assert(build.docs_revision == docs, "installed docs revision mismatch") end
print(build.id)
print(build.source_revision)
io.write(table.concat({ build.package_version, build.source_revision, build.source_checksum,
    build.luajit_revision, build.platform, build.docs_revision }, "|"))
' > "$scratch/build-identity"
{
    IFS= read -r build_id
    IFS= read -r engine_revision
    digest=$(checksum)
} < "$scratch/build-identity"
if [ "$build_id" != "${digest%% *}" ]; then
    printf '%s\n' 'Installed build ID does not match its recorded identity fields' >&2
    exit 1
fi
printf 'PASS installed build identity %s revision %s\n' "$build_id" "$engine_revision"
printf 'PASS installed package archive SHA-256 %s\n' "$rock_sha256"

cp "$source/examples/quickstart.lua" "$scratch/consumer/"
unset LUA_INIT LUA_INIT_5_1
(
    cd "$scratch/consumer"
    unset LUA_PATH LUA_CPATH SNOWMOON_LUAJIT
    launcher="$tree/bin/snowmoon"
    PATH="$(dirname "$runner"):$PATH" "$launcher" run quickstart.lua cpu
    install -d "$tree/libexec/snowmoon"
    install -m 755 "$runner" "$tree/libexec/snowmoon/luajit"
    "$launcher" run quickstart.lua "$device"
    sh "$source/tests/release/launcher.sh" "$launcher" "$device" "$build_id"
    if [ -n "$save_replay" ]; then
        "$launcher" doctor --json > "$scratch/doctor.json"
    fi
)
cp -R "$source/tests/release/consumer" "$scratch/training project"
(
    cd "$scratch/training project"
    unset LUA_PATH LUA_CPATH SNOWMOON_LUAJIT
    sh check.sh "$tree/bin/snowmoon" "$device" "$archived_checkpoint"
)
if [ -n "$kws_bundle" ]; then
    mkdir "$scratch/kws"
    tar -xzf "$kws_bundle" -C "$scratch/kws"
    (
        cd "$scratch/kws"
        unset LUA_PATH LUA_CPATH SNOWMOON_LUAJIT
        launcher="$tree/bin/snowmoon"
        "$launcher" run examples/kws/predict.lua kws.chk clips/*.wav > actual.jsonl
        "$launcher" run "$source/tests/release/kws_demo.lua" predictions.tsv actual.jsonl
    )
fi
if [ -n "$save_rock" ]; then
    mkdir "$save_rock"
    cp "$rock_copy" "$save_rock/"
fi
if [ -n "$save_replay" ]; then
    mkdir "$save_replay"
    cp "$scratch/training project/partial.chk" "$scratch/training project/full.chk" \
        "$scratch/training project/full.log" "$scratch/doctor.json" "$save_replay/"
fi
if [ -z "$corpus" ]; then exit 0; fi

mkdir "$scratch/suite"
cp -R "$source/tests" "$source/examples" "$scratch/suite/"
mkdir -p "$scratch/suite/benchmarks/kws"
cp "$source/benchmarks/kws/restart.sh" "$scratch/suite/benchmarks/kws/"
mkdir -p "$scratch/suite/benchmarks/stage4"
cp "$source/benchmarks/stage4/gpt2_replay_contract.lua" "$scratch/suite/benchmarks/stage4/"
cd "$scratch/suite"
if [ "$device" = cpu ] && [ -n "$mnist_data" ]; then
    (
        unset LUA_PATH LUA_CPATH SNOWMOON_LUAJIT
        "$tree/bin/snowmoon" run examples/mnist/mlp_mnist.lua "$mnist_data" 10 adamw > "$scratch/mnist.log"
    )
    cat "$scratch/mnist.log"
    awk '
        /^Test loss / && match($0, /\([0-9]+\/10000\)$/) {
            count = substr($0, RSTART + 1) + 0
            passed = count >= 9700 && count <= 10000
        }
        END { exit !passed }
    ' "$scratch/mnist.log"
    printf '%s\n' 'PASS installed MNIST accuracy gate on 10000 test examples'
fi
if [ -n "$corpus" ] && [ -n "$gpt2_tokenizer" ]; then
    gpt2_output="$scratch/gpt2-replay"
    if [ -n "$save_replay" ]; then gpt2_output="$save_replay/gpt2"; fi
    (
        unset LUA_PATH LUA_CPATH SNOWMOON_LUAJIT
        SNOWMOON_GPT2_BUILD_ID=$(LUA_PATH="$installed/?.lua" "$runner" -e 'print(require("snowmoon.build_identity").id)')
        export SNOWMOON_GPT2_BUILD_ID
        SNOWMOON_GPT2_LAUNCHER="$tree/bin/snowmoon" sh "$source/benchmarks/stage4/gpt2_resume.sh" \
            "$runner" "$corpus" "$gpt2_tokenizer" "$gpt2_output" "$device"
    )
fi
export LUA_PATH="$installed/?.lua;$scratch/suite/?.lua" LUA_CPATH="$tree/lib/lua/5.1/?.so"
"$runner" tests/interop/dlpack_test.lua "$device"
if [ -n "$dlpack_bridge" ]; then "$runner" tests/interop/dlpack_external_test.lua "$dlpack_bridge"; fi
"$runner" tests/core/float64_test.lua "$device"
"$runner" tests/core/precision.lua "$device"
"$runner" tests/core/float16_test.lua "$device"
"$runner" tests/optim/grad_scaler_test.lua "$device"
"$runner" tests/optim/master_weights_test.lua "$device"
"$runner" tests/optim/schedule_extra_test.lua
"$runner" tests/optim/schedule_wsd_test.lua
"$runner" tests/optim/hooks_test.lua
"$runner" tests/optim/add_param_group_test.lua
"$runner" tests/optim/zero_grad_test.lua
"$runner" tests/autograd/value_and_grad_test.lua "$device"
"$runner" tests/autograd/higher_order_test.lua "$device"
"$runner" tests/autograd/forward_test.lua "$device"
"$runner" tests/jit/vmap_test.lua "$device"
"$runner" tests/jit/module_test.lua "$device"
TEST_DEVICE="$device" "$runner" -e 'require("tests.jit.compile_test")(os.getenv("TEST_DEVICE"))'
"$runner" tests/jit/trace_serialize_test.lua "$device"

"$runner" tests/jit/cuda_graph_test.lua "$device"
"$runner" tests/backend/cuda/stream_test.lua "$device"
"$runner" tests/jit/random_test.lua "$device"
"$runner" tests/nn/batch_norm_remat_test.lua "$device"
"$runner" tests/nn/activation_linear_test.lua "$device"
"$runner" tests/nn/attention_encoder_test.lua "$device"
"$runner" tests/nn/recurrent_test.lua "$device"
TEST_DEVICE="$device" "$runner" -e 'require("tests.nn.attention_test")(os.getenv("TEST_DEVICE"))'
TEST_DEVICE="$device" "$runner" -e 'require("tests.nn.batch_norm_test")(os.getenv("TEST_DEVICE"))'
TEST_DEVICE="$device" "$runner" -e 'require("tests.nn.conv2d_test")(os.getenv("TEST_DEVICE"))'
"$runner" tests/nn/bf16_parameter_modules_test.lua "$device"
"$runner" tests/nn/functional_extra_test.lua
"$runner" tests/nn/functional_more_test.lua
"$runner" tests/nn/loss_extra_test.lua
"$runner" tests/nn/pixel_unflatten_test.lua
"$runner" tests/nn/pool1d_test.lua
"$runner" tests/nn/pad_channel_test.lua
"$runner" tests/nn/margin_loss_test.lua
"$runner" tests/nn/similarity_loss_test.lua
"$runner" tests/nn/bilinear_transform_test.lua
"$runner" tests/nn/softmax2d_test.lua
"$runner" tests/nn/module_methods_extra_test.lua
"$runner" tests/nn/swiglu_module_test.lua
"$runner" tests/nn/normalize_test.lua
"$runner" tests/nn/functional_pooling_test.lua
"$runner" tests/nn/triplet_loss_test.lua
"$runner" tests/nn/multi_margin_test.lua
"$runner" tests/nn/parameter_containers_test.lua
"$runner" tests/nn/container_mutation_test.lua
"$runner" tests/nn/containers_remove_rename_test.lua
"$runner" tests/nn/swish_test.lua
"$runner" tests/nn/logsumexp_module_test.lua
"$runner" tests/nn/dropout_nd_test.lua
"$runner" tests/nn/binary_hinge_loss_test.lua
"$runner" tests/nn/removal_clear_test.lua
"$runner" tests/nn/module_dict_test.lua
"$runner" tests/nn/local_response_norm_test.lua
"$runner" tests/nn/padding_reflect_replication_test.lua
"$runner" tests/nn/padding_geometric_nd_test.lua
"$runner" tests/nn/rnn_test.lua
"$runner" tests/nn/module_count_test.lua
"$runner" tests/nn/norm_rank_variants_test.lua
"$runner" tests/nn/nll_loss_test.lua
"$runner" tests/nn/nll_more_loss_test.lua
"$runner" tests/nn/multilabel_padding_upsample_test.lua
"$runner" tests/nn/conv_transpose_test.lua "$device"
"$runner" tests/nn/group_norm_test.lua "$device"
TEST_DEVICE="$device" "$runner" -e 'require("tests.nn.pool2d_test")(os.getenv("TEST_DEVICE"))'
"$runner" tests/nn/quantized_linear_test.lua "$device"
"$runner" tests/autograd/custom_operator_test.lua "$device"
"$runner" tests/jit/custom_operator_test.lua "$device"
"$tree/bin/snowmoon" run tests/data/prefetch_test.lua
"$tree/bin/snowmoon" run tests/data/jsonl_test.lua
"$tree/bin/snowmoon" run tests/data/csv_test.lua
"$tree/bin/snowmoon" run tests/data/npy_test.lua
"$tree/bin/snowmoon" run tests/data/lines_gzip_test.lua
"$tree/bin/snowmoon" run tests/data/bytes_gzip_test.lua
"$tree/bin/snowmoon" run tests/data/webdataset_test.lua
"$tree/bin/snowmoon" run tests/data/shard_test.lua
"$tree/bin/snowmoon" run tests/data/shuffle_test.lua
"$tree/bin/snowmoon" run tests/data/slice_test.lua
"$tree/bin/snowmoon" run tests/data/tokenized_test.lua
"$tree/bin/snowmoon" run tests/data/skip_blank_test.lua
"$tree/bin/snowmoon" run tests/data/max_line_bytes_test.lua
"$tree/bin/snowmoon" run tests/data/extra_options_test.lua
"$tree/bin/snowmoon" run tests/data/map_test.lua
"$tree/bin/snowmoon" run tests/data/filter_test.lua
"$tree/bin/snowmoon" run tests/data/array_test.lua
"$tree/bin/snowmoon" run tests/data/range_test.lua
"$tree/bin/snowmoon" run tests/data/cycle_test.lua
"$tree/bin/snowmoon" run tests/data/filter_map_take_test.lua
"$tree/bin/snowmoon" run tests/data/tsv_test.lua
"$tree/bin/snowmoon" run tests/data/pad_sequence_test.lua
"$tree/bin/snowmoon" run tests/data/pack_sequences_test.lua
"$runner" tests/ops/lapack_openblas_test.lua
"$runner" tests/checkpoint/integration_test.lua "$device"
"$runner" tests/checkpoint/safetensors_test.lua "$device"
sh tests/release/sharded_write_race.sh "$runner"
sh tests/release/sharded_write_recovery.sh "$runner"
"$runner" tests/checkpoint/config_test.lua
"$runner" tests/checkpoint/metadata_test.lua
"$runner" tests/checkpoint/read_tensor_test.lua
"$runner" tests/data/kws_cli_test.lua
"$runner" tests/nn/lora_test.lua "$device"
"$runner" tests/nn/kv_cache_test.lua "$device"
"$runner" tests/ops/token_sampling_test.lua "$device"
mkdir -p "$scratch/onnx-external"
"$runner" tests/jit/onnx_export_test.lua cpu "$scratch/onnx-external"
if command -v python3 >/dev/null 2>&1 && python3 -c 'import numpy, onnx' >/dev/null 2>&1; then
    python3 tests/jit/onnx_validate.py "$scratch/onnx-external"
else
    printf '%s\n' 'SKIP ONNX external validation: python3 onnx/numpy unavailable'
fi
TEST_DEVICE="$device" "$runner" -e 'require("tests.nn.scaled_dot_product_attention_test")(os.getenv("TEST_DEVICE"))'
TEST_DEVICE="$device" "$runner" -e 'require("tests.nn.rope_test")(os.getenv("TEST_DEVICE"))'
TEST_DEVICE="$device" "$runner" -e 'require("tests.nn.rms_norm_test")(os.getenv("TEST_DEVICE"))'
TEST_DEVICE="$device" "$runner" -e 'require("tests.nn.llama_model_test")(os.getenv("TEST_DEVICE"))'
TEST_DEVICE="$device" "$runner" -e 'require("tests.nn.qwen2_mistral_test")(os.getenv("TEST_DEVICE"))'
TEST_DEVICE="$device" "$runner" -e 'require("tests.nn.opt_model_test")(os.getenv("TEST_DEVICE"))'
TEST_DEVICE="$device" "$runner" -e 'require("tests.nn.vit_model_test")(os.getenv("TEST_DEVICE"))'
"$runner" tests/nn/opt_generate_test.lua "$device"
"$runner" tests/nn/opt_train_test.lua "$device"
"$runner" tests/nn/tinystories_generate_test.lua "$device"
"$runner" tests/nn/llama_generate_test.lua "$device"
TEST_DEVICE="$device" "$runner" -e 'require("tests.nn.gpt_neo_test")(os.getenv("TEST_DEVICE"))'
TEST_DEVICE="$device" "$runner" -e 'require("tests.nn.swiglu_test")(os.getenv("TEST_DEVICE"))'
"$runner" tests/autograd/saved_versions_stress.lua "$device"
"$runner" tests/autograd/testing_test.lua "$device"
TEST_DEVICE="$device" "$runner" -e 'require("tests.nn.layer_norm_test")(os.getenv("TEST_DEVICE"))'
TEST_DEVICE="$device" "$runner" -e 'require("tests.nn.resize2d_test")(os.getenv("TEST_DEVICE"))'
TEST_DEVICE="$device" "$runner" -e 'require("tests.ops.composites.gelu_test")(os.getenv("TEST_DEVICE"))'
TEST_DEVICE="$device" "$runner" -e 'require("tests.ops.composites.softmax_test")(os.getenv("TEST_DEVICE"))'
"$runner" tests/ops/composites/cross_entropy_test.lua "$device"
"$runner" tests/nn/activation_modules_test.lua
"$runner" tests/nn/activation_top_level_test.lua
"$runner" tests/nn/activation_top_level_more_test.lua
"$runner" tests/nn/activation_top_level_more2_test.lua
"$runner" tests/nn/rrelu_test.lua
"$runner" tests/nn/dropout_variants_top_level_test.lua
"$runner" tests/nn/norm_top_level_test.lua
"$runner" tests/nn/functional_namespace_test.lua
"$runner" tests/nn/batch_norm_functional_test.lua
"$runner" tests/nn/functional_more_namespace_test.lua
"$runner" tests/nn/nn_cdist_onehot_test.lua
"$runner" tests/nn/top_level_nn_exports_test.lua
"$runner" tests/nn/top_level_linear_extra_test.lua "$device"
"$runner" tests/ops/add3_test.lua "$device"
"$runner" tests/ops/linalg_rank_cond_test.lua
"$runner" tests/ops/lstsq_test.lua
"$runner" tests/ops/slogdet_test.lua
"$runner" tests/ops/matrix_power_test.lua
"$runner" tests/ops/diag_cross_test.lua
"$runner" tests/ops/diagonal_norm_test.lua
"$runner" tests/ops/linalg_more_test.lua
"$runner" tests/ops/tensorinv_test.lua
"$runner" tests/ops/movedim_multi_dot_test.lua
"$runner" tests/ops/pointwise_extra_test.lua
"$runner" tests/ops/misc_extra_test.lua
"$runner" tests/ops/cummax_test.lua
"$runner" tests/ops/linear_extra_test.lua
"$runner" tests/ops/linear_shortcuts_test.lua
"$runner" tests/ops/extra_ops_test.lua
"$runner" tests/ops/rounding_test.lua
"$runner" tests/ops/rounding_more_test.lua
"$runner" tests/ops/math_extra_test.lua
"$runner" tests/ops/prod_test.lua
"$runner" tests/nn/circular_pad_test.lua
"$runner" tests/ops/randperm_ctc_test.lua
"$runner" tests/ops/div_norm_test.lua
"$runner" tests/ops/layout_extra_test.lua
"$runner" tests/ops/metadata_inplace_test.lua
"$runner" tests/ops/inplace_extra_test.lua
"$runner" tests/metrics/probabilistic_test.lua
"$runner" tests/metrics/regression_test.lua
"$runner" tests/metrics/hamming_test.lua
"$runner" tests/metrics/overlap_aliases_test.lua
"$runner" tests/metrics/prf_support_test.lua
"$runner" tests/ops/more_tensor_ops_test.lua
"$runner" tests/ops/alias_methods_test.lua
"$runner" tests/ops/alias_methods_more_test.lua
"$runner" tests/ops/typical_metadata_test.lua
"$runner" tests/ops/min_p_sampling_test.lua
"$runner" tests/ops/more_methods_test.lua
"$runner" tests/ops/inplace_more_test.lua
"$runner" tests/ops/trig_test.lua
"$runner" tests/ops/trig_more_test.lua
"$runner" tests/ops/math_more2_test.lua
"$runner" tests/ops/fmax_fmin_test.lua
"$runner" tests/ops/math_transforms_test.lua
"$runner" tests/ops/atleast_misc_test.lua
"$runner" tests/ops/stats_integration_test.lua
"$runner" tests/ops/cg_test.lua
"$runner" tests/ops/bicgstab_test.lua
"$runner" tests/ops/gmres_test.lua
"$runner" tests/ops/linalg_values_test.lua
"$runner" tests/ops/indexing_extra_test.lua
"$runner" tests/ops/inplace_shape_norm_test.lua
"$runner" tests/ops/unflatten_take_atanh_test.lua
"$runner" tests/ops/inplace_rounding_test.lua
"$runner" tests/ops/inplace_math_ops_test.lua
"$runner" tests/ops/inplace_binary_test.lua
"$runner" tests/ops/inplace_float_binary_test.lua
"$runner" tests/data/sinks_test.lua
"$runner" tests/data/while_test.lua
"$runner" tests/nn/conv_transpose3d_test.lua
"$runner" tests/nn/fold_test.lua
"$runner" tests/data/pad_multiple_test.lua
"$runner" tests/ops/logical_isclose_test.lua
"$runner" tests/ops/diff_tile_unbind_test.lua
"$runner" tests/ops/cumprod_cat_size_test.lua
"$runner" tests/ops/reductions_extra_test.lua
"$runner" tests/ops/view_ravel_parameter_test.lua
"$runner" tests/ops/logcumsumexp_nan_test.lua
"$runner" tests/ops/random_alias_test.lua
"$runner" tests/data/chain_test.lua
"$runner" tests/data/zip_test.lua
"$runner" tests/data/interleave_enumerate_test.lua
"$runner" tests/data/json_test.lua
"$runner" tests/data/repeat_each_test.lua
"$runner" tests/data/window_test.lua
"$runner" tests/data/flat_map_test.lua
"$runner" tests/ops/linalg_aliases_test.lua
"$runner" tests/core/json_encode_test.lua
"$runner" tests/metrics/text_extra_test.lua
"$runner" tests/metrics/sentence_split_test.lua
"$runner" tests/metrics/aliases_test.lua
"$runner" tests/asr_spec_augment_test.lua
"$runner" tests/nn/ctc_beam_decode_test.lua
"$runner" tests/core/inspect_helpers_test.lua
"$runner" tests/core/allclose_test.lua
"$runner" tests/core/model_directory_test.lua
sh tests/release/model_directory_race.sh "$runner"
"$runner" tests/core/logspace_test.lua
"$runner" tests/ops/triangular_solve_test.lua
