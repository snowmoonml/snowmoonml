-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local files = require("snowmoon.core.checkpoint_file")
local json = require("snowmoon.core.json")

assert(#arg == 2, "Usage: luajit benchmarks/stage4/verify_tinystories.lua MODEL_DIR REFERENCE_DIR")
local model_dir, reference_dir = unpack(arg)
local function read_reference(name)
    return files.with_file(reference_dir .. "/" .. name, "rb", function(file)
        return json.decode(assert(file:read("*a")))
    end)
end

local base = read_reference("tinystories_reference.json")
for _, name in ipairs({ "tinystories_finetune_reference.json", "tinystories_long_reference.json" }) do
    local other = read_reference(name)
    assert(other.model == base.model and other.revision == base.revision,
        name .. " comes from a different model or revision")
end
for _, name in ipairs({ "model.safetensors", "model.safetensors.index.json", "added_tokens.json" }) do
    assert(not files.exists(model_dir .. "/" .. name), name .. " shadows or extends the pinned TinyStories inputs")
end

local function checksum(path)
    local quoted = "'" .. path:gsub("'", "'\\''") .. "'"
    local command = "if command -v sha256sum >/dev/null 2>&1; then sha256sum; else shasum -a 256; fi < " .. quoted
    local file = assert(io.popen(command, "r"))
    local output = file:read("*a")
    assert(file:close())
    return output:match("^([0-9a-f]+)")
end

for _, name in ipairs({ "config.json", "engine.safetensors", "vocab.json", "merges.txt",
    "tokenizer_config.json", "special_tokens_map.json" }) do
    local path = model_dir .. "/" .. name
    local digest = checksum(path)
    assert(digest and digest == base.files_sha256[name], "TinyStories SHA-256 mismatch for " .. path)
    print(digest, path)
end
print(("PASS pinned TinyStories inputs %s@%s"):format(base.model, base.revision))
