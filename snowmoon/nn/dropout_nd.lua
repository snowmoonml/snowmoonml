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

local function make(name, rank, description)
    local function forward(self, input, source)
        local mode = self:training_mode()
        local state = tensor.state(input)
        assert(state, name .. " expects a tensor")
        local format = state.buffer.dtype
        assert(format == "float32" or format == "float64" or format == "bfloat16",
            name .. " expects a float32, float64, or bfloat16 tensor")
        assert(#state.shape == rank, name .. " expects " .. description .. " input")
        if mode == false or self.probability == 0 or state.count == 0 then return input end
        if source ~= nil then
            assert(prng.is_key(source) or prng.is_generator(source),
                name .. " expects a random generator or key")
        end
        local mask_shape
        if rank == 3 then
            mask_shape = { state.shape[1], 1, state.shape[3] }
        elseif rank == 4 then
            mask_shape = { state.shape[1], 1, 1, state.shape[4] }
        else
            mask_shape = { state.shape[1], 1, 1, 1, state.shape[5] }
        end
        local ones = tensor.full(mask_shape, 1, { device = state.buffer.device,
            dtype = format == "float64" and "float64" or "float32" })
        local mask = dropout(ones, self.probability, source or self.generator)
        if format == "bfloat16" then
            return (input:cast("float32") * mask):cast("bfloat16")
        end
        return input * mask
    end
    return function(probability, options)
        capture.require_eager("creating a " .. name .. " module")
        replay.reject("creating a " .. name .. " module")
        if probability == nil then probability = 0.5 end
        plan.validate_probability(probability)
        if options == nil then options = {} end
        binding.options(options, fields, name)
        local generator = options.generator
        if generator ~= nil then
            assert(options.seed == nil, name .. " accepts either seed or generator")
            assert(prng.is_generator(generator), name .. " generator must be a random generator")
        else
            local seed = options.seed
            if seed == nil then seed = math.random(0, 2^53 - 1) end
            generator = prng.generator(seed)
        end
        local layer = Module(forward)
        layer.probability, layer.generator = probability, generator
        return layer
    end
end

return {
    Dropout1d = make("Dropout1d", 3, "{batch, time, channels}"),
    Dropout2d = make("Dropout2d", 4, "{batch, height, width, channels}"),
    Dropout3d = make("Dropout3d", 5, "{batch, depth, height, width, channels}"),
}
