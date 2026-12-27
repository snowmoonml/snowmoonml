-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local protocol = {}

function protocol.contexts(csv)
    local lengths = {}
    for token in csv:gmatch("[^,]+") do
        local length = tonumber(token)
        assert(token:match("^%d+$") and length and length > (lengths[#lengths] or 0) and length < 2^53,
            "expected strictly increasing context-extension evaluation lengths")
        lengths[#lengths + 1] = length
    end
    assert(#lengths >= 2 and table.concat(lengths, ",") == csv, "invalid context-extension evaluation lengths")
    return lengths
end

function protocol.is_digest(value)
    return type(value) == "string" and #value == 64 and value:match("^[0-9a-f]+$") ~= nil
end

return protocol
