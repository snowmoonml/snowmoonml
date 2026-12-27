-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local prefixes = { 16, 64, 256 }
local batch, capacity, steps = 3, 260, 4

local function number(fields, key, minimum)
    local value = tonumber(fields[key])
    assert(value and value >= minimum and value < math.huge, "invalid pretrained cache field: " .. key)
    return value
end

return function(path, device, reference)
    assert(device == "cpu" or device == "cuda", "expected cpu or cuda for pretrained cache validation")
    local tolerance = device == "cpu" and 4e-4 or 1e-3
    local vocab, window = reference.config.vocab_size, reference.config.window_size
    local row = 0
    for line in io.lines(path) do
        local record = line:match("^STAGE4 pretrained_cache_result (.+)$")
        if record then
            row = row + 1
            local fields = {}
            for token in record:gmatch("%S+") do
                local key, value = token:match("^([%w_]+)=(%S+)$")
                assert(key and not fields[key], "invalid or repeated pretrained cache field: " .. token)
                fields[key] = value
            end
            assert(fields.passed == "true" and fields.device == device
                and fields.model == reference.model and fields.revision == reference.revision,
                "pretrained cache result does not match the pinned model or device")
            local prefix = number(fields, "prefix", 1)
            assert(prefixes[row] == prefix, "unexpected pretrained cache prefix order or count")
            assert(number(fields, "batch", 1) == batch and number(fields, "capacity", 1) == capacity
                and number(fields, "window", 1) == window and number(fields, "decode_steps", 1) == steps,
                "pretrained cache workload geometry changed")
            local limit = number(fields, "tolerance", 0)
            assert(limit <= tolerance and number(fields, "max_error", 0) <= limit
                and number(fields, "prefill_max_error", 0) <= limit, "pretrained cache parity exceeds tolerance")
            assert(number(fields, "full_logits", 1) == batch * prefix * vocab
                and number(fields, "last_logits", 1) == batch * vocab,
                "pretrained cache prefill output budget differs from the fixture")
            local slots = number(fields, "final_slots", prefix + steps)
            assert(number(fields, "prefill_slots", 1) == prefix and slots <= capacity and slots % 1 == 0,
                "pretrained cache backing allocation differs from its populated prefix")
            for _, metric in ipairs({ "prefill_ms", "last_prefill_ms", "reorder_ms", "decode_ms" }) do
                number(fields, metric, 0.001)
            end
        end
    end
    assert(row == #prefixes, "incomplete pretrained cache prefix coverage")
end
