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
local dirs = require("snowmoon.core.model_directory")
local paths = require("snowmoon.core.checkpoint_file")
local root = assert(os.getenv("ROOT_MODEL_TEST"))
local model = root .. "/model"
local mode, value = arg[1], arg[2]

local function put(path, content)
    paths.with_file(path, "wb", function(file) assert(file:write(content)) end)
end
local function get(path)
    return paths.with_file(path, "rb", function(file) return assert(file:read("*a")) end)
end
local function wait_for(name)
    for _ = 1, 200 do
        if paths.exists(root .. "/" .. name) then return end
        os.execute("sleep 0.05")
    end
    error("timed out waiting for " .. name)
end

if mode == "read" then
    dirs.read(model, function(directory)
        local before = get(directory .. "/config.json")
        put(root .. "/reader.ready", before)
        wait_for("reader.continue")
        assert(before == get(directory .. "/weights"))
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
            assert(get(directory .. "/config.json") == get(directory .. "/weights"))
        end)
    end
else
    if mode == "queued" then put(root .. "/writer.ready", value) end
    dirs.publish(model, true, function(stage)
        put(stage .. "/config.json", value)
        if mode == "interrupt" then
            put(root .. "/interrupt.ready", value)
            wait_for("unused")
        end
        put(stage .. "/weights", value)
    end)
end
LUA

"$runner" "$root/worker.lua" write first
"$runner" "$root/worker.lua" interrupt incomplete &
child=$!
await_file "$root/interrupt.ready"
kill -KILL "$child"
wait "$child" 2>/dev/null || true
child=
test "$(cat "$root/model/config.json")" = first
test "$(cat "$root/model/weights")" = first
"$runner" "$root/worker.lua" write recovered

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
test "$(cat "$root/model/weights")" = next
"$runner" "$root/worker.lua" new-conflict

"$runner" "$root/worker.lua" scan &
child=$!
for replacement in one two three four five; do
    "$runner" "$root/worker.lua" write "$replacement"
done
wait "$child"
child=
echo 'PASS model-directory process interruption, exclusive creation, reader/writer consistency, and retry'
