-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local backward = require("snowmoon.autograd.backward")
local capture = require("snowmoon.core.capture")
local custom = require("snowmoon.autograd.custom_gradient")
local contracts = require("snowmoon.autograd.custom_operator").contracts
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local memory = require("snowmoon.core.memory")
local replay = require("snowmoon.core.replay")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local testing = {}

local function options_for(options, allowed)
    if options == nil then return {} end
    assert(type(options) == "table", "expected testing options")
    for key in pairs(options) do assert(allowed[key], "unknown testing option: " .. tostring(key)) end
    return options
end

local function setup(operation, inputs, label)
    capture.require_eager(label)
    replay.reject(label)
    assert(type(operation) == "function", label .. " expects a function")
    layout.dense_length(inputs, label .. " inputs", function(value)
        return tensor.state(value) ~= nil or custom.is_scalar(value)
    end)
end

local function copy_inputs(inputs)
    local buffers, copies, copied = {}, {}, {}
    for _, value in ipairs(inputs) do
        local state = tensor.state(value)
        if state and state.count > 0 then
            local buffer = state.buffer
            local last = state.offset + layout.offset(state.count - 1, state.shape, state.strides, 0)
            local span = buffers[buffer]
            if span then
                span.first, span.last = math.min(span.first, state.offset), math.max(span.last, last)
            else
                buffers[buffer] = { first = state.offset, last = last }
            end
        end
    end
    for index, value in ipairs(inputs) do
        local state = tensor.state(value)
        if not state then
            copies[index] = value
        elseif copied[value] then
            copies[index] = copied[value]
        else
            local buffer = state.buffer
            local span = buffers[buffer] or { first = 0, last = -1 }
            buffers[buffer] = span
            if not span.copy then
                local count = span.last - span.first + 1
                span.copy = tensor.state(tensor.empty({ count }, buffer.device, buffer.dtype))
                if count > 0 then
                    memory.copy(span.copy.buffer.data, buffer.device, buffer.data + span.first,
                        buffer.device, count * dtype.resolve(buffer.dtype).bytes, buffer)
                end
            end
            local offset = state.count == 0 and 0 or state.offset - span.first
            local copy = tensor.alias(span.copy, state.shape, state.strides, offset, state.count)
            copied[value], copies[index] = copy, copy
        end
    end
    return copies
end

local function bytes(value)
    local state = tensor.state(value)
    if state.count == 0 then return "" end
    local host = tensor.state(value:to("cpu"))
    return ffi.string(host.buffer.data, host.count * dtype.resolve(host.buffer.dtype).bytes)
end

local function supports_gradcheck(state)
    return state and (state.buffer.dtype == "float32" or state.buffer.dtype == "float64")
end

local function selected_inputs(inputs, argnums)
    local selected, owners = {}, {}
    for _, value in ipairs(inputs) do
        local state = tensor.state(value)
        if state then owners[state.buffer] = (owners[state.buffer] or 0) + 1 end
    end
    if argnums == nil then
        argnums = {}
        for index, value in ipairs(inputs) do
            local state = tensor.state(value)
            if supports_gradcheck(state) then argnums[#argnums + 1] = index end
        end
    end
    assert(layout.dense_length(argnums, "gradcheck argnums") > 0, "gradcheck needs at least one float32 or float64 input")
    for _, index in ipairs(argnums) do
        layout.index(index, #inputs, "gradcheck argnums position")
        assert(not selected[index], "gradcheck argnums must be unique")
        selected[index] = true
        local state = tensor.state(inputs[index])
        assert(supports_gradcheck(state), "gradcheck selected inputs must be float32 or float64 tensors")
        assert(owners[state.buffer] == 1, "gradcheck selected inputs must not share storage with other arguments")
        local offsets = {}
        for i = 0, state.count - 1 do
            local offset = layout.offset(i, state.shape, state.strides, 0)
            assert(not offsets[offset], "gradcheck selected input has overlapping storage")
            offsets[offset] = true
        end
    end
    return argnums
end

local function checked_forward(fn, inputs)
    local versions = {}
    for i, value in ipairs(inputs) do
        if tensor.state(value) then versions[i] = value:version() end
    end
    local outputs = custom.pack(fn(unpack(inputs)))
    for i, version in pairs(versions) do
        assert(inputs[i]:version() == version, "gradcheck function modified input " .. i)
    end
    local result = tensor.state(outputs[1])
    assert(outputs.count == 1 and supports_gradcheck(result), "gradcheck expects one float32 or float64 tensor result")
    return outputs[1]
end

local function coordinates(shape, index)
    local result = {}
    for axis = #shape, 1, -1 do
        result[axis] = index % shape[axis] + 1
        index = math.floor(index / shape[axis])
    end
    return result
end

local function same_metadata(a, b)
    return a:dtype() == b:dtype() and a:device() == b:device() and layout.same_shape(a:shape(), b:shape())
end

local function finite(value)
    return type(value) == "number" and math.abs(value) < math.huge
end

local function close(actual, expected, atol, rtol)
    return finite(actual) and finite(expected)
        and math.abs(actual - expected) <= atol + rtol * math.abs(expected)
end

local function numerical(fn, args, value, index, output, eps)
    local axes = coordinates(value:shape(), index - 1)
    local original = value:get(unpack(axes))
    assert(finite(original), "gradcheck inputs must be finite")
    local step = eps * math.max(1, math.abs(original))
    value:set_(original + step, unpack(axes))
    local high = value:get(unpack(axes))
    local plus = checked_forward(fn, args)
    assert(same_metadata(output, plus), "gradcheck output metadata changed under perturbation")
    local upper = plus:to_table({ flat = true })
    value:set_(original - step, unpack(axes))
    local low = value:get(unpack(axes))
    assert(finite(high) and finite(low) and high > low, "gradcheck perturbation is not representable in " .. value:dtype())
    local minus = checked_forward(fn, args)
    assert(same_metadata(output, minus), "gradcheck output metadata changed under perturbation")
    local lower = minus:to_table({ flat = true })
    value:set_(original, unpack(axes))
    for row, entry in ipairs(upper) do upper[row] = (entry - lower[row]) / (high - low) end
    return upper
end

function testing.gradcheck(fn, inputs, options)
    setup(fn, inputs, "gradcheck")
    options = options_for(options, { argnums = true, eps = true, atol = true, rtol = true })
    local eps = options.eps
    local atol, rtol = options.atol, options.rtol
    assert(eps == nil or (finite(eps) and eps > 0), "gradcheck eps must be positive and finite")
    assert((atol == nil or (finite(atol) and atol >= 0)) and (rtol == nil or (finite(rtol) and rtol >= 0)),
        "gradcheck tolerances must be finite and nonnegative")
    local argnums = selected_inputs(inputs, options.argnums)
    local graph, active, probes = {}, copy_inputs(inputs), copy_inputs(inputs)
    local output = tape.scope(graph, true, function()
        for _, index in ipairs(argnums) do tape.require_grad(active[index], true) end
        return checked_forward(fn, active)
    end)
    local use_double = output:dtype() == "float64"
    for _, index in ipairs(argnums) do use_double = use_double and inputs[index]:dtype() == "float64" end
    eps = eps or (use_double and 1e-5 or 0.002)
    atol = atol or (use_double and 1e-8 or 0.001)
    rtol = rtol or (use_double and 1e-6 or 0.003)
    return tape.scope(graph, false, function()
        local base = checked_forward(fn, probes)
        assert(same_metadata(output, base), "gradcheck output metadata differs with gradient recording")
        local actual_base, expected_base = output:to_table({ flat = true }), base:to_table({ flat = true })
        for i, value in ipairs(actual_base) do
            assert(close(value, expected_base[i], atol, rtol), "gradcheck forward differs with gradient recording at output " .. i)
        end
        local rows, shape = {}, output:shape()
        local seed = tensor.full_like(output, 0, dtype.gradient(output:dtype()))
        for row = 0, output:numel() do
            local axes
            if row > 0 then
                axes = coordinates(shape, row - 1)
                seed:set_(1, unpack(axes))
            end
            local gradients = backward.run(graph, output, seed)
            rows[row] = {}
            for _, index in ipairs(argnums) do
                local gradient = gradients[active[index]]
                local values = gradient and gradient:to_table({ flat = true }) or {}
                if row == 0 then
                    for _, value in ipairs(values) do
                        assert(close(value, 0, atol, 0), "gradcheck backward must return zero for a zero cotangent")
                    end
                end
                rows[row][index] = values
            end
            if axes then seed:set_(0, unpack(axes)) end
        end
        for _, index in ipairs(argnums) do
            local value = probes[index]
            for column = 1, value:numel() do
                local expected = numerical(fn, probes, value, column, base, eps)
                for row, numeric in ipairs(expected) do
                    local analytic = rows[row][index][column] or 0
                    assert(close(analytic, numeric, atol, rtol),
                        ("gradcheck input %d element %d, output element %d: analytic %.8g, numerical %.8g")
                            :format(index, column, row, analytic, numeric))
                end
            end
        end
        return true
    end)
end

function testing.opcheck(operation, inputs, options)
    setup(operation, inputs, "opcheck")
    local contract = assert(contracts[operation], "opcheck expects an operator returned by sm.register_op")
    options = options_for(options, { backward = true })
    assert(options.backward == nil or type(options.backward) == "boolean", "opcheck backward must be a boolean")
    local eager, training = copy_inputs(inputs), copy_inputs(inputs)
    local function forward(args)
        local saved = {}
        for index, value in ipairs(args) do
            if tensor.state(value) and not contract.mutates[index] then saved[index] = { value:version(), bytes(value) } end
        end
        local output = operation(unpack(args))
        for index, previous in pairs(saved) do
            assert(args[index]:version() == previous[1] and bytes(args[index]) == previous[2],
                contract.name .. " modified undeclared input " .. index)
        end
        return output
    end
    local output = tape.no_grad(forward, eager)
    if options.backward == false or (options.backward == nil and not contract.backward) then return true end
    local graph = {}
    return tape.scope(graph, true, function()
        local selected = false
        for _, value in ipairs(training) do
            local state = tensor.state(value)
            if state and dtype.is_floating(state.buffer.dtype) then
                tape.require_grad(value, true)
                selected = true
            end
        end
        assert(selected, "opcheck backward needs a floating-point tensor input")
        local tracked = forward(training)
        assert(tape.node(graph, tracked), contract.name .. " did not register a backward node")
        local seed = tensor.full_like(tracked, 1, "float32")
        return tape.no_grad(function()
            assert(same_metadata(output, tracked), contract.name .. " output metadata differs with gradient recording")
            backward.run(graph, tracked, seed)
            return true
        end)
    end)
end

return testing
