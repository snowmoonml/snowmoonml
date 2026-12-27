#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
runner=$1
root=$(mktemp -d)
worker=
cleanup() {
    if [ -n "$worker" ]; then kill "$worker" 2>/dev/null || true; fi
    rm -rf "$root"
}
trap cleanup EXIT
trap 'exit 1' INT TERM

cat > "$root/worker.lua" <<'LUA'
local sm = require("snowmoon")
local ffi = require("ffi")
local files = require("snowmoon.core.checkpoint_file")
ffi.cdef("int pause(void);")

local root, mode, stem = arg[1], arg[2], arg[3]
local index = files.destination(root .. "/" .. stem .. ".safetensors.index.json")
local overwrite = arg[4] == "overwrite"
if mode == "read" then
    local tensors = sm.checkpoint.read_tensors(index, { mmap = true })
    assert(tensors.alpha:get(1) == tonumber(arg[4]) and tensors.beta:get(1) == 2)
    return
end

local transaction
local write = files.atomic_write_with_path
files.atomic_write_with_path = function(path, operation, replace, durable, on_publish, staging)
    if path == index and staging then transaction = staging.directory:match("^(.*)/files$") end
    return write(path, operation, replace, durable, on_publish, staging)
end
local function hold()
    files.atomic_write(root .. "/ready", function(file) assert(file:write(transaction or "legacy")) end, false)
    while true do ffi.C.pause() end
end
local sync_parent = files.sync_parent
files.sync_parent = function(path)
    if mode == "pause-shard" and path:match("%-00001%-of%-00002%.safetensors$") then hold() end
    if mode == "pause-visible" and path == index then hold() end
    return sync_parent(path)
end
local link = files.link_new
files.link_new = function(source, path)
    if mode == "pause-before-link" and path:match("%-00001%-of%-00002%.safetensors$") then hold() end
    if mode == "pause-sealed" and path == index then hold() end
    return link(source, path)
end

sm.checkpoint.write_tensors(index, {
    alpha = sm.tensor({ mode == "write" and 1 or 9 }, { 1 }),
    beta = sm.tensor({ 2 }, { 1 }),
}, { max_shard_size = 4, overwrite = overwrite })
LUA

run() { "$runner" "$root/worker.lua" "$root" "$@"; }
interrupt() {
    rm -f "$root/ready"
    "$runner" "$root/worker.lua" "$root" "$@" &
    worker=$!
    for attempt in $(seq 100); do
        if [ -f "$root/ready" ]; then break; fi
        sleep 0.05
    done
    test -f "$root/ready"
    kill -KILL "$worker"
    wait "$worker" 2>/dev/null || true
    worker=
    transaction=$(cat "$root/ready")
}

interrupt pause-shard model
aborted="$transaction"
test -f "$root/model-00001-of-00002.safetensors"
test ! -e "$root/model.safetensors.index.json"
run write model
test ! -e "$aborted"
run read model 1

interrupt pause-before-link unpublished
aborted="$transaction"
test -f "$aborted/files/owner-1"
test ! -e "$root/unpublished-00001-of-00002.safetensors"
run write unpublished
test ! -e "$aborted"
run read unpublished 1

interrupt pause-shard other
other_transaction="$transaction"
interrupt pause-shard switched
aborted="$transaction"
mv "$root/switched-00001-of-00002.safetensors" "$root/held.safetensors"
printf 'unrelated\n' > "$root/switched-00001-of-00002.safetensors"
foreign="$root/.snowmoon-shards-copied"
mkdir "$foreign"
cp "$aborted/intent" "$foreign/intent"
run write switched overwrite
test -d "$other_transaction"
test ! -e "$aborted"
test -f "$foreign/intent"
test "$(cat "$root/switched-00001-of-00002.safetensors")" = unrelated
run read switched 1
run write other
test ! -e "$other_transaction"
run read other 1

interrupt pause-visible active
active="$transaction"
test -f "$active/sealed"
run read active 9
cp "$root/active.safetensors.index.json" "$root/snapshot.safetensors.index.json"
run write active overwrite
test ! -e "$active"
run read active 1
run read snapshot 9

interrupt pause-sealed uncertain
sealed="$transaction"
test -f "$sealed/sealed"
test ! -e "$root/uncertain.safetensors.index.json"
run write uncertain overwrite
test ! -e "$sealed"
test -f "$root/uncertain-00001-of-00002.safetensors"
test -f "$root/uncertain-00002-of-00002.safetensors"
run read uncertain 1

echo 'PASS sharded writer process recovery, inode ownership, target scoping, and retained published generations'
