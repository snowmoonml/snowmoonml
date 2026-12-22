-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local tensor = require("snowmoon.core.tensor")

local inference = {}
local fields = { shape = true, dtype = true, strides = true, offset = true }

local function metadata(state, source)
    return {
        shape = state.shape, strides = state.strides, dtype = state.buffer.dtype, device = state.buffer.device,
        offset = state.offset - (source and source.offset or 0),
    }
end

local function describe(spec, name, alias, source, args, device, default_dtype)
    local state = tensor.state(spec)
    if state then
        assert(state.buffer.symbolic, name .. " infer must return metadata or a symbolic tensor")
        assert(state.buffer.device == device, name .. " infer output must be on the input device")
        if source then
            assert(state.buffer == source.buffer, name .. " infer did not return its declared alias")
            assert((spec == args[alias.input]) == (alias.kind == "identity"),
                name .. " infer returned the wrong kind of alias")
        else
            for i = 1, args.count do
                local input = tensor.state(args[i])
                assert(not input or input.buffer ~= state.buffer, name .. " infer returned an undeclared input alias")
            end
        end
        return metadata(state, source), state.count
    end

    assert(type(spec) == "table" and getmetatable(spec) == nil, name .. " infer must return metadata or a symbolic tensor")
    for key in pairs(spec) do assert(fields[key], name .. " unknown infer field: " .. tostring(key)) end
    layout.dense_length(spec.shape, name .. " infer shape")
    local shape = layout.copy(spec.shape)
    local strides, count = layout.contiguous(shape)
    if spec.strides ~= nil then
        assert(layout.dense_length(spec.strides, name .. " infer strides") == #shape,
            name .. " infer requires one stride per dimension")
        strides = layout.copy(spec.strides)
        for _, stride in ipairs(strides) do
            assert(stride >= 0 and stride < 2^53 and stride % 1 == 0, name .. " infer strides must be non-negative integers")
        end
    end
    local format = spec.dtype == nil and (source and source.buffer.dtype or default_dtype) or dtype.resolve(spec.dtype).name
    assert(not source or source.buffer.dtype == format, name .. " infer cannot change the dtype of an alias")
    local offset = spec.offset == nil and 0 or spec.offset
    assert(type(offset) == "number" and math.abs(offset) < 2^53 and offset % 1 == 0,
        name .. " infer offset must be an integer")
    return { shape = shape, strides = strides, dtype = format, device = device, offset = offset }, count
end

function inference.verify(name, expected, state, source)
    local offset = state.offset - (source and source.offset or 0)
    local function mismatch(field, wanted, actual)
        error(("%s output %s mismatch with infer (expected %s, got %s)"):format(name, field, wanted, actual), 3)
    end
    if not layout.same_shape(state.shape, expected.shape) then
        mismatch("shape", "{" .. table.concat(expected.shape, ", ") .. "}", "{" .. table.concat(state.shape, ", ") .. "}")
    end
    if state.buffer.dtype ~= expected.dtype then mismatch("dtype", expected.dtype, state.buffer.dtype) end
    if state.buffer.device ~= expected.device then mismatch("device", expected.device, state.buffer.device) end
    if not layout.same_shape(state.strides, expected.strides) then
        mismatch("strides", "{" .. table.concat(expected.strides, ", ") .. "}", "{" .. table.concat(state.strides, ", ") .. "}")
    end
    if offset ~= expected.offset then mismatch("offset", expected.offset, offset) end
end

function inference.capture(name, infer, alias, args, device, default_dtype)
    local aliased = alias and args[alias.input]
    local source = tensor.state(aliased)
    local identity = alias and alias.kind == "identity"
    if not infer then
        assert(identity, name .. " is unavailable inside sm.jit without an infer function")
        return aliased, metadata(source, source)
    end

    -- Infer may use built-in tensor operations on symbolic inputs. Their nodes stay out of the replay.
    local function discard() end
    local function run()
        local function one(...)
            assert(select("#", ...) == 1, name .. " infer must return one output description")
            return (...)
        end
        return one(infer(unpack(args, 1, args.count)))
    end
    local spec = capture.run("operator inference", discard, run)
    local plan, count = describe(spec, name, alias, source, args, device, default_dtype)
    if identity then
        inference.verify(name, plan, source, source)
        return aliased, plan
    end
    if source then
        return tensor.alias(source, plan.shape, plan.strides, source.offset + plan.offset, count), plan
    end
    return tensor.symbolic(plan.shape, plan.device, plan.dtype, plan.strides, count, plan.offset), plan
end

return inference
