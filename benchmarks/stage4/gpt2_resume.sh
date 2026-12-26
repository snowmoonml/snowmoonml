#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
if [ "$#" -ne 5 ]; then
    echo 'Usage: sh benchmarks/stage4/gpt2_resume.sh LUAJIT CORPUS TOKENIZER OUTPUT DEVICE' >&2
    exit 2
fi
runner=$1
corpus=$2
tokenizer=$3
output=$4
device=$5
mkdir "$output" "$output/initial" "$output/full" "$output/resumed"

SNOWMOON_GPT2_FIXTURE="$output/initial" "$runner" -e '
    local gpt2 = require("examples.gpt2.gpt2_model")
    local config = gpt2.config_from_hf({
        model_type = "gpt2", vocab_size = 50257, n_positions = 32, n_embd = 16, n_layer = 2, n_head = 2,
        n_inner = 32, activation_function = "gelu_new", tie_word_embeddings = true, seed = 7,
        resid_pdrop = 0, embd_pdrop = 0, attn_pdrop = 0,
    })
    gpt2.save_pretrained(gpt2.new(config, "cpu"), os.getenv("SNOWMOON_GPT2_FIXTURE"))
'

train() {
    "$runner" examples/gpt2/train.lua --model "$output/initial" --tokenizer-dir "$tokenizer" \
        --data "$corpus" --device "$device" --batch-size 2 --context 32 --seed 9137 "$@"
}
train --steps 8 --checkpoint "$output/full.chk" --output "$output/full" > "$output/full.log"
train --steps 3 --checkpoint "$output/partial.chk" > "$output/partial.log"
train --steps 8 --resume "$output/partial.chk" --checkpoint "$output/resumed.chk" \
    --output "$output/resumed" > "$output/resumed.log"
cmp "$output/full.log" "$output/resumed.log"
cmp "$output/full.chk" "$output/resumed.chk"
cmp "$output/full/config.json" "$output/resumed/config.json"
cmp "$output/full/model.safetensors" "$output/resumed/model.safetensors"

SNOWMOON_GPT2_CHECKPOINT="$output/resumed.chk" "$runner" -e '
    local files = require("snowmoon.core.checkpoint_file")
    local codec = require("snowmoon.checkpoint.codec")
    local state = files.with_file(os.getenv("SNOWMOON_GPT2_CHECKPOINT"), "rb", function(handle)
        return codec.read(handle, { training = true }).training
    end)
    assert(state.step == 8 and state.data_tokens > 1000)
    print(("GPT-2 checkpoint | %d tokens | data %s | tokenizer %s"):format(
        state.data_tokens, state.data_identity, state.tokenizer_identity))
'
cat "$output/full.log"
printf 'PASS %s GPT-2 corpus restart at update 3 with identical checkpoint and model export\n' "$device"
