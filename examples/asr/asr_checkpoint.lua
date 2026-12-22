-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local checkpoint = require("examples.training_checkpoint")

local legacy_header = "SNOWMOON ASR CONV CTC V1"
local legacy_shapes = { "64,25,40", "64", "64,64", "64", "64,64", "64", "29,64", "29" }

local function legacy_weights(path, parameters)
    assert(#parameters == #legacy_shapes, "legacy speech checkpoint shape mismatch")
    return checkpoint.with_file(path, "rb", function(file)
        assert(file:read("*l") == legacy_header, "invalid legacy speech checkpoint")
        local weights = {}
        for index, parameter in ipairs(parameters) do
            local shape = parameter:shape()
            assert(parameter:dtype() == "float32" and table.concat(shape, ",") == legacy_shapes[index]
                and tonumber(file:read("*l")) == parameter:numel(), "legacy speech checkpoint shape mismatch")
            local values = {}
            for i = 1, parameter:numel() do
                local value = tonumber(file:read("*l"))
                assert(value and math.abs(value) <= 3.4028235e38, "invalid legacy speech checkpoint weight")
                values[i] = value
            end
            weights[index] = sm.tensor(values, shape, { device = parameter:device() })
        end
        assert(file:read(1) == nil, "unexpected data in legacy speech checkpoint")
        return weights
    end)
end

return {
    save = checkpoint.save,
    load = function(path, parameters, optimizer)
        local first = checkpoint.with_file(path, "rb", function(file) return file:read("*l") end)
        if first ~= legacy_header then return checkpoint.load(path, parameters, optimizer) end
        assert(not optimizer, "legacy speech checkpoint has no optimizer state")
        sm.no_grad(function()
            local weights = legacy_weights(path, parameters)
            for index, parameter in ipairs(parameters) do parameter:copy_(weights[index]) end
        end)
        return 0
    end,
}
