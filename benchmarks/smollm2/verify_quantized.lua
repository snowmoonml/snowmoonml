-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local build = require("benchmarks.smollm2.model")

local path, fixture, device = arg[1], arg[2], arg[3] or "cpu"
assert(path and fixture, "usage: verify_quantized.lua MODEL.safetensors TOKENS.txt [cpu|cuda] [INT4_GROUP]")
local int4_group = arg[4] and assert(tonumber(arg[4]), "INT4 group size must be a number") or 64
io.stdout:setvbuf("line")
local file = assert(io.open(fixture, "r"))
local tokens, labels, width, batch = {}, {}, nil, 0
for line in file:lines() do
    local row = {}
    for token in line:gmatch("%d+") do row[#row + 1] = tonumber(token) + 1 end
    width = width or #row - 1
    assert(width > 0 and #row == width + 1, "expected equally sized token sequences")
    for i = 1, width do
        tokens[#tokens + 1], labels[#labels + 1] = row[i], row[i + 1]
    end
    batch = batch + 1
end
assert(file:close())
local options = { device = device }
local input = sm.indices(tokens, { batch, width }, options)
local targets = sm.indices(labels, nil, options)
local expected_bytes = { [8] = 0, [4] = 0 }

local function run(bits, group_size)
    local model = build(path, width, device, false, false, bits and { bits = bits, group_size = group_size }):eval()
    local packed_bytes, projection_count = 0, 0
    for _, layer in model:named_modules() do
        if layer.packed_weight_bytes then
            packed_bytes = packed_bytes + layer:packed_weight_bytes()
            projection_count = projection_count + 1
        elseif layer.weight and layer.weight:shape()[2] then
            -- Only transformer projections are quantized. The tied embedding and head use the same weight.
            if layer ~= model.lm_head and layer ~= model.model.embed_tokens then
                packed_bytes = packed_bytes + 4 * layer.weight:numel()
                projection_count = projection_count + 1
                local output, features = unpack(layer.weight:shape())
                expected_bytes[8] = expected_bytes[8] + 4 * output * (math.ceil(features / 4) + 1)
                expected_bytes[4] = expected_bytes[4] + 4 * output *
                    (math.ceil(features / 8) + math.ceil(features / int4_group))
            end
        end
    end
    local logits = sm.no_grad(function() return model(input) end)
    local loss = sm.nn.cross_entropy(logits, targets):get()
    assert(projection_count == 210 and loss > 0 and loss < math.huge)
    return logits, loss, packed_bytes / 2^20
end

local baseline, expected_loss, expected_size = run()
print(("FP32 | %d token positions | loss %.6f | projection weights %.2f MiB"):format(#tokens, expected_loss, expected_size))
local expected_top = baseline:argmax(2):to_table()
for _, bits in ipairs(arg[4] and { 4 } or { 8, 4 }) do
    collectgarbage("collect")
    collectgarbage("collect")
    local group_size = bits == 4 and int4_group or nil
    local logits, loss, size = run(bits, group_size)
    local difference = logits - baseline
    local relative = math.sqrt((difference * difference):sum():get() / (baseline * baseline):sum():get())
    local top, matched = logits:argmax(2):to_table(), 0
    for i, token in ipairs(top) do if token == expected_top[i] then matched = matched + 1 end end
    print(("INT%d | group %s | loss %.6f | delta %+.6f | relative logit error %.3f%% | top token matches %d/%d | projection weights %.2f MiB")
        :format(bits, group_size or "row", loss, loss - expected_loss, 100 * relative, matched, #top, size))
    assert(size == expected_bytes[bits] / 2^20, "unexpected packed projection size")
    assert(relative < (bits == 8 and 0.1 or 0.4), "quantized logits differ from FP32 reference")
end
