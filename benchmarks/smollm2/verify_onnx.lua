-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local build = require("benchmarks.smollm2.model")
local files = require("snowmoon.core.checkpoint_file")
local payload = require("snowmoon.core.tensor_bytes")

local checkpoint, fixture, directory = arg[1], arg[2], arg[3]
assert(checkpoint and fixture and directory, "usage: verify_onnx.lua MODEL.safetensors TOKENS.txt OUTPUT_DIRECTORY")
local tokens = files.with_file(fixture, "r", function(file)
    local result = {}
    for i = 1, 6 do result[i] = assert(file:read("*n")) + 1 end
    return result
end)
local model = build(checkpoint, #tokens, "cpu", false, false):eval()
local input = sm.indices(tokens, { 1, #tokens })
local function forward(ids) return (model(ids)) end
sm.export_onnx(directory .. "/model.onnx", forward, { input }, { input_names = { "tokens" }, output_names = { "logits" } })
local expected = sm.no_grad(forward, input)
files.with_file(directory .. "/input1.bin", "wb", function(file) payload.write(file, input) end)
files.with_file(directory .. "/output1.bin", "wb", function(file) payload.write(file, expected) end)
print(("Exported SmolLM2-135M and %d reference logits"):format(expected:numel()))
