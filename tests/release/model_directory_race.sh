#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
runner=$1
root=$(mktemp -d)
child=
writer=
cleanup() {
    if [ -n "$child" ]; then kill "$child" 2>/dev/null || true; fi
    if [ -n "$writer" ]; then kill "$writer" 2>/dev/null || true; fi
    rm -rf "$root"
}
trap cleanup EXIT
trap 'exit 1' INT TERM
export ROOT_MODEL_TEST="$root"

await_file() {
    for attempt in $(seq 100); do
        if [ -f "$1" ]; then return; fi
        sleep 0.05
    done
    echo "Timed out waiting for $1" >&2
    exit 1
}

cat > "$root/worker.lua" <<'LUA'
local paths = require("snowmoon.core.checkpoint_file")
local root = assert(os.getenv("ROOT_MODEL_TEST"))
local model = root .. "/" .. (arg[4] or "model")
local mode, value = arg[1], arg[2]
local mono, index = "model.safetensors", "model.safetensors.index.json"

local function put(path, content)
    paths.with_file(path, "wb", function(file) assert(file:write(content)) end)
end
local function get(path)
    return paths.with_file(path, "rb", function(file) return assert(file:read("*a")) end)
end
local function get_weights(directory)
    local has_mono = paths.exists(directory .. "/" .. mono)
    local has_index = paths.exists(directory .. "/" .. index)
    assert(has_mono ~= has_index, "expected exactly one canonical weight layout")
    return get(directory .. "/" .. (has_mono and mono or index))
end
local function wait_for(name)
    for _ = 1, 200 do
        if paths.exists(root .. "/" .. name) then return end
        os.execute("sleep 0.05")
    end
    error("timed out waiting for " .. name)
end

local stage_path
local ffi = require("ffi")
if mode == "interrupt-after-swap" or mode == "fail-sync-after-swap" then
    -- Observe the new target at the first fsync after the atomic exchange.
    local c = setmetatable({
        fsync = function(fd)
            local config = model .. "/config.json"
            if stage_path and paths.exists(config) and get(config) == value then
                if mode == "fail-sync-after-swap" then
                    ffi.errno(5)
                    return -1
                end
                put(root .. "/interrupt.ready", stage_path)
                wait_for("unused")
            end
            return ffi.C.fsync(fd)
        end,
    }, { __index = function(_, name) return ffi.C[name] end })
    package.loaded.ffi = setmetatable({ C = c }, { __index = ffi })
end
local dirs = require("snowmoon.core.model_directory")
package.loaded.ffi = ffi

local function publish()
    dirs.publish(model, true, function(stage)
        stage_path = stage
        put(stage .. "/config.json", value)
        local weight_path = dirs.weight_output(stage, arg[3] == "sharded" and index or mono, true)
        if mode == "interrupt" then
            put(root .. "/interrupt.ready", stage)
            wait_for("unused")
        end
        if mode == "fail-write" then error("injected write error") end
        put(weight_path, value)
    end)
end

if mode == "read" then
    dirs.read(model, function(directory)
        local before = get(directory .. "/config.json")
        put(root .. "/reader.ready", before)
        wait_for("reader.continue")
        assert(before == get_weights(directory))
    end)
elseif mode == "new-conflict" then
    local fresh = root .. "/conflict"
    local ok, problem = pcall(dirs.publish, fresh, false, function(stage)
        put(stage .. "/weights", "from publisher")
        assert(os.execute("mkdir '" .. fresh .. "'") == 0)
    end)
    assert(not ok and tostring(problem):find("appeared during publication", 1, true), tostring(problem))
    assert(not paths.exists(fresh .. "/weights"))
elseif mode == "scan" then
    for _ = 1, 400 do
        dirs.read(model, function(directory)
            assert(get(directory .. "/config.json") == get_weights(directory))
        end)
    end
elseif mode == "fail-sync-after-swap" then
    local success, problem = pcall(publish)
    assert(not success and tostring(problem):find("cannot sync", 1, true))
    put(root .. "/sync-failed", stage_path)
elseif mode == "fail-write" then
    local success, problem = pcall(publish)
    assert(not success and tostring(problem):find("injected write error", 1, true))
elseif mode == "fail-cleanup" then
    local execute = os.execute
    os.execute = function(command)
        if stage_path and command:sub(1, 6) == "rm -rf" then return 1 end
        return execute(command)
    end
    local success, problem = pcall(publish)
    os.execute = execute
    assert(success, problem)
    put(root .. "/cleanup-failed", stage_path)
else
    if mode == "queued" then put(root .. "/writer.ready", value) end
    publish()
end
LUA

interrupt_write() {
    rm -f "$root/interrupt.ready"
    "$runner" "$root/worker.lua" "$@" &
    child=$!
    await_file "$root/interrupt.ready"
    kill -KILL "$child"
    wait "$child" 2>/dev/null || true
    child=
}

legacy="$root/.snowmoon-model-legacy"
foreign="$root/.snowmoon-model-txn-other0"
linked="$root/.snowmoon-model-txn-linked"
copied="$root/.snowmoon-model-txn-copied"
mkdir -p "$legacy" "$foreign/model" "$copied/model"
echo keep > "$legacy/file"
echo keep > "$foreign/model/file"
echo keep > "$copied/model/file"
ln -s "$foreign" "$linked"
ln -s "$copied/model/file" "$foreign/intent"

"$runner" "$root/worker.lua" write first
interrupt_write interrupt incomplete sharded
stage=$(cat "$root/interrupt.ready")
transaction=$(dirname "$stage")
test -f "$transaction/intent"
cp "$transaction/intent" "$copied/intent"
test "$(cat "$root/model/config.json")" = first
test "$(cat "$root/model/model.safetensors")" = first
test ! -e "$root/model/model.safetensors.index.json"
interrupt_write interrupt other-incomplete monolithic other-model
other_transaction=$(dirname "$(cat "$root/interrupt.ready")")
"$runner" "$root/worker.lua" write recovered sharded
test ! -e "$transaction"
test -d "$other_transaction"
test ! -e "$root/other-model"
"$runner" "$root/worker.lua" write created monolithic other-model
test ! -e "$other_transaction"
test "$(cat "$root/other-model/model.safetensors")" = created
test "$(cat "$legacy/file")" = keep
test "$(cat "$foreign/model/file")" = keep
test "$(cat "$copied/model/file")" = keep
test -L "$linked"
test -L "$foreign/intent"

interrupt_write interrupt-after-swap after-swap sharded crash-after-swap
created_transaction=$(dirname "$(cat "$root/interrupt.ready")")
test "$(cat "$root/crash-after-swap/model.safetensors.index.json")" = after-swap
test -f "$created_transaction/intent"
test ! -e "$created_transaction/model"
"$runner" "$root/worker.lua" write created-retry monolithic crash-after-swap
test ! -e "$created_transaction"

"$runner" "$root/worker.lua" write old monolithic replacement
interrupt_write interrupt-after-swap replacement-committed sharded replacement
swap_transaction=$(dirname "$(cat "$root/interrupt.ready")")
test "$(cat "$root/replacement/model.safetensors.index.json")" = replacement-committed
test "$(cat "$swap_transaction/model/model.safetensors")" = old
mv "$root/replacement" "$root/replacement-held"
"$runner" "$root/worker.lua" write another monolithic replacement
test "$(cat "$swap_transaction/model/model.safetensors")" = old
test "$(cat "$root/replacement-held/model.safetensors.index.json")" = replacement-committed
"$runner" "$root/worker.lua" fail-write unrelated sharded replacement
test -d "$swap_transaction"
mv "$root/replacement" "$root/replacement-other"
mv "$root/replacement-held" "$root/replacement"
mv "$swap_transaction/model" "$root/payload-held"
mkdir "$swap_transaction/model"
echo keep > "$swap_transaction/model/unrelated"
"$runner" "$root/worker.lua" fail-write unrelated sharded replacement
test "$(cat "$swap_transaction/model/unrelated")" = keep
mv "$swap_transaction/model" "$root/payload-other"
mv "$root/payload-held" "$swap_transaction/model"
"$runner" "$root/worker.lua" write recovered-replacement sharded replacement
test ! -e "$swap_transaction"

"$runner" "$root/worker.lua" fail-sync-after-swap sync-failure sharded replacement
sync_transaction=$(dirname "$(cat "$root/sync-failed")")
test -f "$sync_transaction/intent"
test "$(cat "$root/replacement/model.safetensors.index.json")" = sync-failure
"$runner" "$root/worker.lua" fail-cleanup cleanup-failure monolithic replacement
cleanup_transaction=$(dirname "$(cat "$root/cleanup-failed")")
test ! -e "$sync_transaction"
test -f "$cleanup_transaction/intent"
test "$(cat "$root/replacement/model.safetensors")" = cleanup-failure
"$runner" "$root/worker.lua" write recovered-cleanup sharded replacement
test ! -e "$cleanup_transaction"

odd_name="model ' with
newline"
"$runner" "$root/worker.lua" write old monolithic "$odd_name"
interrupt_write interrupt incomplete sharded "$odd_name"
odd_transaction=$(dirname "$(cat "$root/interrupt.ready")")
"$runner" "$root/worker.lua" write recovered sharded "$odd_name"
test ! -e "$odd_transaction"
test "$(cat "$root/$odd_name/model.safetensors.index.json")" = recovered

"$runner" "$root/worker.lua" read &
child=$!
await_file "$root/reader.ready"
"$runner" "$root/worker.lua" queued next &
writer=$!
await_file "$root/writer.ready"
sleep 0.3
test "$(cat "$root/model/config.json")" = recovered
touch "$root/reader.continue"
wait "$child"
child=
wait "$writer"
writer=
test "$(cat "$root/model/config.json")" = next
test "$(cat "$root/model/model.safetensors")" = next
test ! -e "$root/model/model.safetensors.index.json"
"$runner" "$root/worker.lua" new-conflict

"$runner" "$root/worker.lua" scan &
child=$!
for layout in sharded monolithic sharded monolithic sharded; do
    "$runner" "$root/worker.lua" write "$layout" "$layout"
done
wait "$child"
child=
echo 'PASS model-directory recovery before and after swaps, target scoping, retained records, reader/writer consistency, and retry'
