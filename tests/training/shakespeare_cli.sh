#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
runner=$1
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
entry=examples/tiny_gpt/shakespeare_char.lua

# Exercise the real CLI and checkpoint code with the small six-layer test model.
small_model='local name = "examples.tiny_gpt.shakespeare_char_training"
    local build = require(name)
    package.loaded[name] = function(data, config, ...)
        config.width, config.heads = 8, 2
        return build(data, config, ...)
    end
    local phase = os.getenv("SNOWMOON_TEST_CRASH")
    if phase == "before" then
        local rename = os.rename
        os.rename = function(from, to)
            if to:match("/crash%.chk$") then os.exit(73) end
            return rename(from, to)
        end
    elseif phase == "after" then
        local settings = require("examples.run_settings")
        local export = settings.export
        settings.export = function(path, ...)
            if path:match("/crash%.chk$") then os.exit(73) end
            return export(path, ...)
        end
    end'
train() { "$runner" -e "$small_model" "$entry" "$@"; }
reject() {
    message=$1
    shift
    if train "$@" > "$scratch/out" 2> "$scratch/error"; then
        printf '%s\n' "expected rejection: $message" >&2
        exit 1
    fi
    grep -Fq -e "$message" "$scratch/error" || { cat "$scratch/error" >&2; exit 1; }
}

"$runner" tests/training/run_settings.lua "$scratch"
corpus="$scratch/corpus with spaces.txt"
"$runner" -e 'io.write(string.rep("all the worlds a stage and all the players play\n", 40))' > "$corpus"
cat > "$scratch/config.lua" <<EOF
return {format = 1, data = "$corpus", steps = 4, context = 2,
        microbatch = 16, dropout = 0.25, ["checkpoint-every"] = 1, snowmoon = "old"}
EOF
latest="$scratch/latest.chk"
best="$scratch/best.chk"
SNOWMOON_CHAR_CONTEXT=12 SNOWMOON_CHAR_DROPOUT=0.4 train --config "$scratch/config.lua" \
    --steps 2 --checkpoint "$latest" --best-checkpoint "$best" > "$scratch/train.log" 2> "$scratch/train.err"
grep -Fq 'context 2 | batch 64 (4 × 16) | dropout 0.25' "$scratch/train.log"
grep -Fq 'Settings override --steps: 4 -> 2' "$scratch/train.err"
grep -Fq 'Settings environment differs for snowmoon: saved old' "$scratch/train.err"
"$runner" -e 'local saved = require("examples.run_settings").read(arg[1])
    assert(saved.steps == 2 and saved.context == 2 and saved.seed == 1337 and saved.device == "cpu")
    assert(saved["completed-update"] == 2 and saved["data-fingerprint"].version == 1)
    assert(saved["data-fingerprint"].algo == "polynomial-257-65599" and saved["data-fingerprint"].value)
    assert(saved.data == "corpus with spaces.txt" and saved["data-base"] == "checkpoint")
    assert(saved.compatibility.checkpoint_format == "native-components" and saved.compatibility.optimizer_format == "named-parameters")
    local initial = saved.runtime_segments[1]
    assert(#saved.runtime_segments == 1 and initial.from_update == 0 and initial.to_update == 2)
    assert(initial.environment.luajit and initial.environment.gc64 and initial.environment.compute_precision == "float32")
    assert(saved.sources.steps == "flag" and saved.sources.dropout == "config" and saved.sources.seed == "default")
    assert(saved.checkpoint == nil and saved.resume == nil and saved["best-checkpoint"] == nil)
    assert(table.concat(saved.overrides, ",") == "best-checkpoint,checkpoint,steps")
    local best = require("examples.run_settings").read(arg[2])
    assert(best["completed-update"] == 2 and best["data-fingerprint"].value == saved["data-fingerprint"].value)' \
    - "$latest.settings.lua" "$best.settings.lua" </dev/null
test -s "$best"
cp "$latest" "$scratch/original.chk"
cp "$latest.settings.lua" "$scratch/original.settings.lua"
printf 'protect this sidecar\n' > "$scratch/orphan.chk.settings.lua"
reject 'already exists; pass --overwrite' --config "$latest.settings.lua" --checkpoint "$scratch/orphan.chk"
test ! -e "$scratch/orphan.chk"
grep -Fxq 'protect this sidecar' "$scratch/orphan.chk.settings.lua"
reject 'already exists; pass --overwrite' --config "$latest.settings.lua" --checkpoint "$latest"
ln -s "$scratch/absent.chk" "$scratch/dangling.chk"
reject 'already exists; pass --overwrite' --config "$latest.settings.lua" --checkpoint "$scratch/dangling.chk"
test -L "$scratch/dangling.chk"
reject 'checkpoint output would replace the input settings' --config "$latest.settings.lua" \
    --checkpoint "$latest.settings.lua" --overwrite
reject 'use --overwrite to replace --resume' --config "$latest.settings.lua" --resume "$latest" \
    --checkpoint "$scratch/./latest.chk"
reject 'checkpoint outputs must be separate' --config "$latest.settings.lua" --overwrite \
    --checkpoint "$scratch/collide.chk" --best-checkpoint "$scratch/collide.chk.settings.lua"
reject 'checkpoint recipe mismatch' --config "$latest.settings.lua" --resume "$latest" --context 3 \
    --checkpoint "$latest" --overwrite
cmp "$latest" "$scratch/original.chk"
cmp "$latest.settings.lua" "$scratch/original.settings.lua"

"$runner" -e 'require("snowmoon")
    local files = require("snowmoon.core.checkpoint_file")
    local codec = require("snowmoon.checkpoint.codec")
    local states = files.with_file(arg[1], "rb", codec.read)
    local function write(name)
        files.with_file(arg[2] .. "/" .. name .. ".chk", "wb", function(file) codec.write(file, states) end)
    end
    local moments = states["optimizer.1"].states["model.tokens.weight"]
    moments.step = states.training.step + 1
    write("named-wrong-step")
    moments.step = states.training.step
    local weights = states.model["tokens.weight"]
    states.model["tokens.weight"] = weights:reshape({ weights:numel() })
    states.model["positions.weight"] = states.model["positions.weight"]:cast("bfloat16")
    write("named-wrong-layout")' - "$latest" "$scratch" </dev/null
printf 'SNOWMOON CHECKPOINT WITH SETTINGS V4\n' > "$scratch/old-version.chk"
reject 'unsupported Snowmoon checkpoint format' --resume "$scratch/old-version.chk" --checkpoint "$scratch/rejected.chk"
reject 'training steps differ' --resume "$scratch/named-wrong-step.chk" --checkpoint "$scratch/rejected.chk"
reject 'module state is incompatible' --resume "$scratch/named-wrong-layout.chk" --checkpoint "$scratch/rejected.chk"
grep -Fq 'tokens.weight: shape mismatch' "$scratch/error"
grep -Fq 'positions.weight: dtype mismatch' "$scratch/error"
test ! -e "$scratch/rejected.chk"
test ! -e "$scratch/rejected.chk.settings.lua"
printf '%s\n' 'PASS CPU Shakespeare CLI settings precedence and checkpoint rejection'

reject '--resume and --init-from are mutually exclusive' --resume "$latest" --init-from "$latest"
reject 'checkpoint outputs must be separate' --config "$scratch/config.lua" --init-from "$latest" --checkpoint "$latest" --overwrite
train --config "$scratch/config.lua" --init-from "$latest" --steps 1 --checkpoint "$scratch/initialized.chk" \
    > "$scratch/initialized.log"
grep -Fq 'Validation 0 |' "$scratch/initialized.log"
grep -Fq 'Validation 1 |' "$scratch/initialized.log"
mkdir -p "$scratch/weights/shards"
"$runner" -e 'local sm = require("snowmoon")
    local files = require("snowmoon.core.checkpoint_file")
    local codec = require("snowmoon.checkpoint.codec")
    local json = require("snowmoon.checkpoint.header_json")
    local model = files.with_file(arg[1], "rb", codec.read).model
    local index, tokens = {}, { ["tokens.weight"] = assert(model["tokens.weight"]) }
    model["tokens.weight"] = nil
    sm.checkpoint.write_tensors(arg[2] .. "/tokens.safetensors", tokens)
    sm.checkpoint.write_tensors(arg[2] .. "/weights/shards/rest.safetensors", model)
    index[#index + 1] = [["tokens.weight":"shards/tokens.safetensors"]]
    for name in pairs(model) do
        index[#index + 1] = json.quote(name) .. [[:"shards/rest.safetensors"]]
    end
    files.with_file(arg[2] .. "/weights/model.safetensors.index.json", "w", function(file)
        assert(file:write([[{"weight_map":{]], table.concat(index, ","), "}}\n"))
    end)' - "$latest" "$scratch" </dev/null
ln -s ../../tokens.safetensors "$scratch/weights/shards/tokens.safetensors"
ln -s shards/rest.safetensors "$scratch/weights/model.safetensors"
train --config "$scratch/config.lua" --init-from "$scratch/weights/model.safetensors.index.json" --steps 1 \
    --checkpoint "$scratch/shards.chk" > "$scratch/shards.log"
"$runner" -e 'local files = require("snowmoon.core.checkpoint_file")
    local codec = require("snowmoon.checkpoint.codec")
    local native = files.with_file(arg[1], "rb", codec.read)
    assert(native.training.step == 1 and native.training.position == 4)
    for _, moment in pairs(native["optimizer.1"].states) do assert(moment.step == 1) end
    local function training_bytes(path, checkpoint)
        checkpoint.training.settings = nil
        files.with_file(path, "wb", function(file) codec.write(file, checkpoint) end)
        return files.with_file(path, "rb", function(file) return file:read("*a") end)
    end
    local sharded = files.with_file(arg[2], "rb", codec.read)
    assert(training_bytes(arg[1] .. ".state", native) == training_bytes(arg[2] .. ".state", sharded),
        "initializing from shards changed training state")' \
    - "$scratch/initialized.chk" "$scratch/shards.chk" </dev/null
"$runner" -e 'local files = require("snowmoon.core.checkpoint_file")
    local corpus = files.with_file(arg[1], "rb", function(file) return file:read("*a") end)
    io.write((corpus:gsub("a", "z")))' - "$corpus" </dev/null > "$scratch/different-vocabulary.txt"
reject 'checkpoint character vocabulary mismatch' --init-from "$latest" --config "$scratch/config.lua" \
    --data "$scratch/different-vocabulary.txt"
printf '%s\n' 'PASS CPU Shakespeare weights-only initialization with a fresh optimizer and data position'

next="$scratch/next.chk"
train --config "$latest.settings.lua" --resume "$latest" --checkpoint "$next" --steps 3 > "$scratch/next.log"
cmp "$latest" "$scratch/original.chk"
cmp "$latest.settings.lua" "$scratch/original.settings.lua"
train --config "$latest.settings.lua" --resume "$latest" --checkpoint "$latest" --steps 3 --overwrite \
    > "$scratch/overwrite.log"
"$runner" -e 'local codec = require("snowmoon.checkpoint.codec")
    local files = require("snowmoon.core.checkpoint_file")
    local function state(path)
        local state = files.with_file(path, "rb", codec.read)
        state.training.settings = nil
        return state
    end
    for i = 1, 2 do
        files.with_file(arg[i] .. ".state", "wb", function(file) codec.write(file, state(arg[i])) end)
    end
    local function bytes(path)
        return files.with_file(path .. ".state", "rb", function(file) return file:read("*a") end)
    end
    assert(bytes(arg[1]) == bytes(arg[2]), "merely changing the output mode changed training state")
    local settings = require("examples.run_settings").read(arg[1] .. ".settings.lua")
    local history = settings.runtime_segments
    assert(#history == 2 and history[1].from_update == 0 and history[1].to_update == 2)
    assert(history[2].from_update == 2 and history[2].to_update == 3)
    local change = history[2].changes[1]
    assert(change.field == "steps" and change.old == 2 and change.new == 3 and change.source == "flag")' \
    - "$latest" "$next" </dev/null
printf '%s\n' 'PASS CPU Shakespeare CLI separate output and explicit in-place resume'

cp "$corpus" "$scratch/relocated.txt"
train --resume "$latest" --data "$scratch/relocated.txt" > "$scratch/relocated.log"
grep -Fq 'Validation 3 |' "$scratch/relocated.log"
"$runner" -e 'local f = assert(io.open(arg[1], "rb"))
    local data = f:read("*a")
    assert(f:close())
    local i = math.floor(#data / 2)
    io.write(data:sub(1, i - 1), data:sub(i, i) == "a" and "s" or "a", data:sub(i + 1))' \
    - "$corpus" </dev/null > "$scratch/edited.txt"
test "$(wc -c < "$scratch/edited.txt")" -eq "$(wc -c < "$corpus")"
reject 'checkpoint corpus fingerprint mismatch' --resume "$latest" --data "$scratch/edited.txt" \
    --checkpoint "$scratch/rejected.chk"
test ! -e "$scratch/rejected.chk"
printf '%s\n' 'PASS CPU Shakespeare corpus relocation and same-length edit rejection'

crash="$scratch/crash.chk"
cp "$scratch/original.chk" "$crash"
cp "$scratch/original.settings.lua" "$crash.settings.lua"
for phase in before after; do
    status=0
    (export SNOWMOON_TEST_CRASH="$phase"
     train --resume "$crash" --steps 3 --checkpoint "$crash" --overwrite) \
        > "$scratch/crash-$phase.log" 2>&1 || status=$?
    test "$status" -eq 73 || { cat "$scratch/crash-$phase.log" >&2; exit 1; }
    if [ "$phase" = before ]; then cmp "$crash" "$scratch/original.chk"; fi
    cmp "$crash.settings.lua" "$scratch/original.settings.lua"
    train --resume "$crash" > "$scratch/recover-$phase.log"
done
grep -Fq 'Validation 2 |' "$scratch/recover-before.log"
grep -Fq 'Validation 3 |' "$scratch/recover-after.log"
reject 'config differs from the checkpoint' --resume "$crash" --config "$crash.settings.lua"
grep -Fq 'completed-update: checkpoint 3, config 2' "$scratch/error"
grep -Fq 'steps: checkpoint 3, config 2' "$scratch/error"
rm "$crash.settings.lua"
train --resume "$crash" > "$scratch/recover-without-export.log"
grep -Fq 'Validation 3 |' "$scratch/recover-without-export.log"
train --export-settings "$crash"
"$runner" -e 'local c = require("examples.tiny_gpt.shakespeare_checkpoint")
    local files = require("snowmoon.core.checkpoint_file")
    local source = files.with_file(arg[1] .. ".settings.lua", "rb", function(file) return file:read("*a") end)
    assert(source == c.settings(arg[1]))' - "$crash" </dev/null
train --config "$crash.settings.lua" --resume "$crash" > "$scratch/recover-with-export.log"
grep -Fq 'Validation 3 |' "$scratch/recover-with-export.log"
printf '%s\n' 'PASS CPU interrupted checkpoint publication, stale export rejection and export recovery'
