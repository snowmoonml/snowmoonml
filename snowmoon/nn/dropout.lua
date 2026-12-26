-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local binding = require("snowmoon.nn.parameter_binding")
local capture = require("snowmoon.core.capture")
local dropout = require("snowmoon.ops.composites.dropout")
local plan = require("snowmoon.ops.dropout_plan")
local prng = require("snowmoon.core.prng")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

local fields = { seed = true, generator = true }

local function forward(self, input, source)
    local mode = self:training_mode()
    local state = tensor.state(input)
    local format = state and state.buffer.dtype
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "Dropout expects a float32, float64, or bfloat16 tensor")
    if mode == false or self.probability == 0 or state.count == 0 then return input end
    if source ~= nil then
        assert(prng.is_key(source) or prng.is_generator(source), "Dropout expects a random generator or key")
    end
    return dropout(input, self.probability, source or self.generator)
end

return function(probability, options)
    capture.require_eager("creating a Dropout module")
    replay.reject("creating a Dropout module")
    if probability == nil then probability = 0.5 end
    plan.validate_probability(probability)
    if options == nil then options = {} end
    binding.options(options, fields, "Dropout")
    local generator = options.generator
    if generator ~= nil then
        assert(options.seed == nil, "Dropout accepts either seed or generator")
        assert(prng.is_generator(generator), "Dropout generator must be a random generator")
    else
        local seed = options.seed
        if seed == nil then seed = math.random(0, 2^53 - 1) end
        generator = prng.generator(seed)
    end
    local layer = Module(forward)
    layer.probability, layer.generator = probability, generator
    return layer
end
