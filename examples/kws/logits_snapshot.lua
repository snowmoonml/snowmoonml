-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local files = require("snowmoon.core.checkpoint_file")
local json = require("snowmoon.core.json")
local fingerprint = require("snowmoon.data.fingerprint")

local snapshot = {}

function snapshot.write(path, metadata, write_logits)
    metadata.format = 2
    metadata.logits_format = "float32-le"
    files.atomic_write_with_path(path, function(file, staged)
        write_logits(file)
        assert(file:flush())
        metadata.logits_fingerprint = files.with_file(staged, "rb", function(input)
            return fingerprint(function()
                local chunk, problem = input:read(65536)
                assert(problem == nil, problem)
                return chunk
            end)
        end)
    end, true, true)
    files.atomic_write(path .. ".json", function(file)
        assert(file:write(json.encode(metadata), "\n"))
    end, true, true)
end

function snapshot.read(path, expected)
    assert(ffi.abi("le"), "expected little-endian logits")
    local metadata = files.with_file(path .. ".json", "rb", function(file)
        return json.decode(assert(file:read("*a")))
    end)
    assert(type(metadata) == "table" and (metadata.format == 1 or metadata.format == 2)
        and metadata.logits_format == "float32-le", "invalid KWS logits metadata format")
    for _, key in ipairs({ "split", "steps", "class_count", "clip_count", "feature_identity", "model_identity" }) do
        assert(metadata[key] == expected[key], "KWS logits metadata " .. key .. " mismatch")
    end
    assert(type(metadata.classes) == "table" and #metadata.classes == #expected.classes,
        "KWS logits metadata classes mismatch")
    for index, class in ipairs(expected.classes) do
        assert(metadata.classes[index] == class, "KWS logits metadata class order mismatch at index " .. index)
    end
    return files.with_file(path, "rb", function(file)
        local count = expected.class_count * expected.clip_count
        local bytes = assert(file:read("*a"))
        assert(#bytes == count * ffi.sizeof("float"), "wrong KWS logits snapshot size")
        if metadata.format == 2 then
            local remaining = bytes
            local identity = fingerprint(function()
                local chunk = remaining
                remaining = nil
                return chunk
            end)
            assert(identity == metadata.logits_fingerprint, "KWS logits payload fingerprint mismatch")
        end
        local result = ffi.new("float[?]", count)
        ffi.copy(result, bytes, #bytes)
        return result
    end)
end

return snapshot
