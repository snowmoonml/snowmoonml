-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local files = require("snowmoon.core.checkpoint_file")
local json = require("snowmoon.core.json")
local inputs = require("benchmarks.stage4.tinystories_inputs")

local source, reference_dir, mode, target = unpack(arg)
assert(#arg == 2 or (#arg == 4 and (mode == "--stage-model" or mode == "--stage-tokenizer")),
    "Usage: luajit benchmarks/stage4/verify_tinystories.lua SOURCE REFERENCES [--stage-model|--stage-tokenizer DEST]")
local model_dir = source

local function quote(path)
    return "'" .. path:gsub("'", "'\\''") .. "'"
end

local function read_reference(name)
    return files.with_file(reference_dir .. "/" .. name, "rb", function(file)
        return json.decode(assert(file:read("*a")))
    end)
end

local base = read_reference("tinystories_reference.json")
if mode ~= "--stage-tokenizer" then
    for _, name in ipairs({ "tinystories_finetune_reference.json", "tinystories_long_reference.json" }) do
        local other = read_reference(name)
        assert(other.model == base.model and other.revision == base.revision,
            name .. " comes from a different model or revision")
    end
end

if target then
    model_dir = files.destination(target)
    assert(os.execute("mkdir -m 700 -- " .. quote(model_dir)) == 0, "cannot create TinyStories input snapshot")
else
    inputs.assert_unshadowed(model_dir)
end

local function check_input(name)
    local path = model_dir .. "/" .. name
    if target then
        local input = quote(source .. "/" .. name)
        assert(os.execute("test -f " .. input .. " && cp -- " .. input .. " " .. quote(path)) == 0,
            "cannot stage TinyStories input " .. name)
    end
    local digest = inputs.sha256(path)
    assert(digest == base.files_sha256[name], "TinyStories SHA-256 mismatch for " .. path)
    print(digest, path)
end
for _, name in ipairs(inputs.tokenizer) do check_input(name) end
if mode ~= "--stage-tokenizer" then
    for _, name in ipairs(inputs.model) do check_input(name) end
end
print(("PASS pinned TinyStories %s %s@%s"):format(mode == "--stage-tokenizer" and "tokenizer" or "inputs",
    base.model, base.revision))
