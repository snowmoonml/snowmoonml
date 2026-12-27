#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
if [ "$#" -ne 5 ] && [ "$#" -ne 6 ]; then
    echo 'Usage: sh benchmarks/stage4/gpt2_resume.sh LUAJIT CORPUS TOKENIZER OUTPUT DEVICE [MODEL_FIXTURE]' >&2
    exit 2
fi
runner=$1
corpus=$2
tokenizer=$3
output=$4
device=$5
recipe=${6:-$(dirname "$0")/gpt2_resume_fixture.json}
mkdir "$output" "$output/initial" "$output/full" "$output/resumed"

run_lua() {
    if [ -n "${SNOWMOON_GPT2_LAUNCHER:-}" ]; then
        "$SNOWMOON_GPT2_LAUNCHER" run -- "$@"
    else
        "$runner" "$@"
    fi
}

cat > "$output/create_model.lua" <<'LUA'
    local expected_build = os.getenv("SNOWMOON_GPT2_BUILD_ID")
    if expected_build then
        assert(require("snowmoon.build_identity").id == expected_build, "GPT-2 ran against the wrong installed build")
    end
    local gpt2 = require("examples.gpt2.gpt2_model")
    local files = require("snowmoon.core.checkpoint_file")
    local json = require("snowmoon.core.json")
    local recipe = files.with_file(arg[1], "rb", function(file) return json.decode(assert(file:read("*a"))) end)
    local config = gpt2.config_from_hf(recipe)
    gpt2.save_pretrained(gpt2.new(config, "cpu"), os.getenv("SNOWMOON_GPT2_FIXTURE"))
LUA
SNOWMOON_GPT2_FIXTURE="$output/initial" run_lua "$output/create_model.lua" "$recipe"

train() {
    run_lua examples/gpt2/train.lua --model "$output/initial" --tokenizer-dir "$tokenizer" \
        --data "$corpus" --device "$device" --batch-size 2 --context 32 --seed 9137 --trace-updates "$@"
}
train --steps 8 --checkpoint "$output/full.chk" --output "$output/full" > "$output/full.log"
train --steps 3 --checkpoint "$output/partial.chk" > "$output/partial.log"
train --steps 8 --resume "$output/partial.chk" --checkpoint "$output/resumed.chk" \
    --output "$output/resumed" > "$output/resumed.log"
for run in full partial resumed; do
    sed -n '/^update=/p' "$output/$run.log" > "$output/$run.updates"
done
test "$(wc -l < "$output/full.updates")" -eq 8
cat "$output/partial.updates" "$output/resumed.updates" > "$output/replayed.updates"
cmp "$output/full.updates" "$output/replayed.updates"
tail -n 1 "$output/full.log" > "$output/full-final.log"
tail -n 1 "$output/resumed.log" > "$output/resumed-final.log"
cmp "$output/full-final.log" "$output/resumed-final.log"
cmp "$output/full.chk" "$output/resumed.chk"
cmp "$output/full/config.json" "$output/resumed/config.json"
cmp "$output/full/model.safetensors" "$output/resumed/model.safetensors"

cat > "$output/check_replay.lua" <<'LUA'
    local files = require("snowmoon.core.checkpoint_file")
    local json = require("snowmoon.core.json")
    local contract = require("benchmarks.stage4.gpt2_replay_contract")
    local directory, corpus, tokenizer, fixture = unpack(arg)
    local recipe = files.with_file(fixture, "rb", function(file) return json.decode(assert(file:read("*a"))) end)
    local identity = contract.validate(function(name)
        return directory .. "/" .. name
    end, corpus, tokenizer, recipe)
    print(("GPT-2 checkpoint | %d tokens | data %s | tokenizer %s"):format(
        identity.tokens, identity.data, identity.tokenizer))
LUA
run_lua "$output/check_replay.lua" "$output" "$corpus" "$tokenizer" "$recipe"
cat "$output/full.log"
printf 'PASS %s GPT-2 corpus restart at update 3 with identical checkpoint and model export\n' "$device"
