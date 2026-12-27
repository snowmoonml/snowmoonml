#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
runner=$1
root=$(mktemp -d)
first=
second=
cleanup() {
    if [ -n "$first" ]; then kill "$first" 2>/dev/null || true; fi
    if [ -n "$second" ]; then kill "$second" 2>/dev/null || true; fi
    rm -rf "$root"
}
trap cleanup EXIT
trap 'exit 1' INT TERM

await() {
    for attempt in $(seq 100); do
        if [ -f "$root/$1" ]; then return; fi
        sleep 0.05
    done
    echo "Timed out waiting for $1" >&2
    exit 1
}

cat > "$root/worker.lua" <<'LUA'
local sm = require("snowmoon")
local files = require("snowmoon.core.checkpoint_file")
local root, mode = arg[1], arg[2]
local index = files.destination(root .. "/model.safetensors.index.json")

if mode == "read" then
    local tensors, metadata = sm.checkpoint.read_tensors(index, { mmap = true })
    assert(metadata.producer == "winner" and metadata.total_size == 24)
    for offset, name in ipairs({ "alpha", "beta", "gamma" }) do
        assert(tensors[name]:get(1) == offset and tensors[name]:get(2) == offset + 3)
    end
    return
end

local write_file = files.atomic_write_with_path
files.atomic_write_with_path = function(path, write, ...)
    if path == index then
        local write_index = write
        write = function(file, temporary)
            write_index(file, temporary)
            files.with_file(root .. "/" .. mode .. ".ready", "wb", function() end)
            for _ = 1, 200 do
                if files.exists(root .. "/" .. mode .. ".go") then return end
                os.execute("sleep 0.05")
            end
            error("timed out waiting to publish " .. mode)
        end
    end
    return write_file(path, write, ...)
end
local winner = mode == "winner"
local tensors = {}
for offset, name in ipairs({ "alpha", "beta", "gamma" }) do
    local value = winner and offset or offset + 10
    tensors[name] = sm.tensor({ value, value + 3 }, { 2 })
end
local ok, problem = pcall(sm.checkpoint.write_tensors, index, tensors,
    { max_shard_size = winner and 8 or 64, metadata = { producer = mode } })
if winner then assert(ok, problem) else assert(not ok and tostring(problem):find("already exists", 1, true)) end
LUA

"$runner" "$root/worker.lua" "$root" winner &
first=$!
await winner.ready
"$runner" "$root/worker.lua" "$root" loser &
second=$!
await loser.ready
test -f "$root/model-00001-of-00001.safetensors"
test -f "$root/model-00003-of-00003.safetensors"
test ! -e "$root/model.safetensors.index.json"
touch "$root/winner.go"
wait "$first"
first=
"$runner" "$root/worker.lua" "$root" read
touch "$root/loser.go"
wait "$second"
second=
test ! -e "$root/model-00001-of-00001.safetensors"
"$runner" "$root/worker.lua" "$root" read
test -z "$(find "$root" -maxdepth 1 -name '*.partial.*' -print)"
echo 'PASS concurrent sharded publication kept the winning index and all three shards and removed the losing shard'
