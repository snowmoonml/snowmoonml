-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local data = require("examples.tiny_gpt.shakespeare_data")(assert(arg[1]))
local model = require("examples.tiny_gpt.shakespeare_char_model")
local tensor = require("snowmoon.core.tensor")
local steps, evaluations = assert(tonumber(arg[3])), assert(tonumber(arg[4]))
assert(data.vocabulary == 65, "expected the Tiny Shakespeare corpus")
local context = tonumber(os.getenv("SNOWMOON_CHAR_CONTEXT") or "256")
assert(context and context > 0 and context % 1 == 0, "expected positive integer context")
local config = { layers = 6, heads = 6, width = 384, context = context, dropout = 0.2 }
local network
if arg[5] then
    assert(steps == 0, "checkpoint export requires a validation-only fixture")
    local training = require("examples.tiny_gpt.shakespeare_char_training")
    local checkpoint = require("examples.tiny_gpt.shakespeare_checkpoint")
    local run = training(data, config, "cpu", 64, 8)
    run:load(arg[5], 5000, checkpoint.settings(arg[5]))
    assert(run.step == 5000, "expected the completed checkpoint")
    network = run.model
else
    network = model(65, config, "cpu")
end
local file = assert(io.open(assert(arg[2]), "wb"))

local function write(value)
    local state = tensor.state(value)
    assert(state.offset == 0)
    local bytes = state.buffer.data
    if value:dtype() == "int32" then
        -- The LibTorch fixture stores all records as floats.
        bytes = ffi.new("float[?]", state.count)
        for index = 0, state.count - 1 do bytes[index] = state.buffer.data[index] end
    else
        assert(value:dtype() == "float32")
    end
    assert(file:write(ffi.string(bytes, state.count * 4)))
end

for _, parameter in ipairs(network:parameters()) do write(parameter) end
for _, settings in ipairs({ { "validation", 1433, evaluations }, { "train", 1337, steps } }) do
    local next_batch = data:batches(settings[1], 64, context, settings[2], "cpu")
    for _ = 1, settings[3] do
        local inputs, targets = next_batch()
        write(inputs)
        write(targets)
    end
end
assert(file:close())
