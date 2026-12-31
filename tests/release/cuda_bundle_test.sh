#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0
set -eu

runner=$1
root=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd)
bundle="$root/build/snowmoon-cuda.tar.gz"
test -f "$bundle"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
tar -xzf "$bundle" -C "$scratch"
cd "$scratch"
export LUA_PATH="$scratch/?.lua;$scratch/?/init.lua;;"
sh tests/benchmarks/inference_plan_test.sh "$runner"
"$runner" -e 'assert(require("benchmarks.smollm2.model"))'
"$runner" tests/core/model_directory_test.lua
sh tests/release/model_directory_race.sh "$runner"
"$runner" tests/checkpoint/safetensors_test.lua cpu
"$runner" tests/checkpoint/read_tensor_test.lua
sh tests/release/sharded_write_race.sh "$runner"
sh tests/release/sharded_write_recovery.sh "$runner"
"$runner" -e 'require("tests.nn.llama_model_test")("cpu")'
"$runner" tests/nn/llama_generate_test.lua cpu
"$runner" -e 'require("tests.nn.gpt_neo_test")("cpu")'
"$runner" tests/nn/gpt2_train_test.lua
"$runner" tests/nn/llama_train_test.lua
"$runner" tests/nn/gpt_neo_train_test.lua
"$runner" tests/nn/bert_mlm_train_test.lua
"$runner" tests/nn/bert_classifier_train_test.lua cpu
"$runner" tests/nn/distilbert_classifier_train_test.lua cpu
"$runner" -e 'require("tests.nn.distilbert_model_test")("cpu")'
"$runner" -e 'require("tests.nn.qwen2_mistral_test")("cpu")'
"$runner" -e 'require("tests.nn.gptj_model_test")("cpu")'
"$runner" tests/nn/gptj_generate_test.lua cpu
"$runner" tests/nn/gptj_train_test.lua cpu
"$runner" -e 'require("tests.nn.opt_model_test")("cpu")'
"$runner" tests/nn/opt_generate_test.lua cpu
"$runner" tests/nn/opt_train_test.lua cpu
"$runner" -e 'require("tests.nn.t5_model_test")("cpu")'
"$runner" tests/nn/t5_generate_test.lua cpu
"$runner" tests/nn/t5_train_test.lua cpu
"$runner" -e 'require("tests.nn.gpt_neox_model_test")("cpu")'
"$runner" tests/nn/gpt_neox_generate_test.lua cpu
"$runner" tests/nn/gpt_neox_train_test.lua cpu
"$runner" -e 'require("tests.nn.bloom_model_test")("cpu")'
"$runner" tests/nn/bloom_generate_test.lua cpu
"$runner" tests/nn/bloom_train_test.lua cpu
"$runner" -e 'require("tests.nn.falcon_model_test")("cpu")'
"$runner" tests/nn/falcon_generate_test.lua cpu
"$runner" tests/nn/falcon_train_test.lua cpu
"$runner" -e 'require("tests.nn.vit_model_test")("cpu")'
"$runner" tests/data/kws_cli_test.lua
"$runner" tests/nn/qwen2_mistral_cli_test.lua cpu
"$runner" tests/data/npy_test.lua
"$runner" tests/jit/trace_serialize_test.lua cpu
"$runner" -e 'require("tests.nn.gpt2_test")("cpu")'
"$runner" -e 'require("tests.nn.bert_model_test")("cpu")'
sh tests/release/stage4_regression_test.sh "$runner"
sh tests/release/context_parallel_report_test.sh "$runner"
printf '%s\n' 'PASS clean CUDA bundle extraction: Llama, GPT-2, GPT-Neo, BERT, and Stage 4 regression dependencies'
