-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local files = require("snowmoon.core.checkpoint_file")
local json = require("snowmoon.core.json")

local inputs = {
    tokenizer = { "vocab.json", "merges.txt", "tokenizer_config.json", "special_tokens_map.json" },
    model = { "config.json", "engine.safetensors" },
}

function inputs.sha256(path)
    local quoted = "'" .. path:gsub("'", "'\\''") .. "'"
    local command = "if command -v sha256sum >/dev/null 2>&1; then sha256sum; else shasum -a 256; fi < " .. quoted
    local output = files.with_open_file(assert(io.popen(command, "r")), function(file) return assert(file:read("*a")) end)
    local value = output:match("^([0-9a-f]+) [ *]%-\n$")
    assert(value and #value == 64, "cannot read SHA-256 for " .. path)
    return value
end

function inputs.assert_unshadowed(directory)
    for _, name in ipairs({ "model.safetensors", "model.safetensors.index.json", "added_tokens.json", "vocab.txt",
        "tokenizer.model", "spiece.model", "sentencepiece.bpe.model", "spm.model", "vocabulary.spm" }) do
        assert(not files.exists(directory .. "/" .. name), name .. " shadows or extends the pinned TinyStories inputs")
    end
end

function inputs.verify_pinned_model(directory, reference_path)
    inputs.assert_unshadowed(directory)
    local reference = files.with_file(reference_path, "rb", function(file)
        return json.decode(assert(file:read("*a")))
    end)
    for _, group in ipairs({ inputs.tokenizer, inputs.model }) do
        for _, name in ipairs(group) do
            local path = directory .. "/" .. name
            assert(inputs.sha256(path) == reference.files_sha256[name], "TinyStories SHA-256 mismatch for " .. path)
        end
    end
    return reference.files_sha256["engine.safetensors"]
end

return inputs
