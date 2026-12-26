-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.grad_clip")
local cuda = require("snowmoon.backend.cuda.grad_clip")
local capture = require("snowmoon.core.capture")
local layout = require("snowmoon.core.layout")
local replay = require("snowmoon.core.replay")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local clip = {}

local function validate_limit(max_norm)
    assert(type(max_norm) == "number" and max_norm >= 0 and max_norm < math.huge,
        "max_norm must be a finite non-negative number")
    capture.require_eager("clipping gradients")
    replay.reject("clipping gradients")
end

local function gradient_state(value)
    local state = tensor.state(value)
    assert(state and state.buffer.dtype == "float32", "gradient clipping expects float32 tensors")
    assert(state.buffer.device == "cpu" or state.buffer.device == "cuda",
        "gradient clipping is unavailable on " .. state.buffer.device)
    return state
end

local function validate_norm_type(norm_type)
    if norm_type == nil then return 2 end
    assert(type(norm_type) == "number" and norm_type == norm_type
        and (norm_type == math.huge or (norm_type > 0 and norm_type < math.huge)),
        "norm_type must be positive finite or math.huge")
    return norm_type
end

local function total_norm(gradients, norm_type)
    norm_type = validate_norm_type(norm_type)
    if norm_type ~= 2 then
        local sum, maximum = 0, 0
        for _, value in ipairs(gradients) do
            if value ~= false then
                local input = tensor.state(value)
                if input.count > 0 then
                    local absolute = value:detach():abs()
                    if norm_type == math.huge then
                        local current = absolute:max():get()
                        if current > maximum then maximum = current end
                    elseif norm_type == 1 then
                        sum = sum + absolute:sum():get()
                    else
                        sum = sum + (absolute ^ norm_type):sum():get()
                    end
                end
            end
        end
        local norm
        if norm_type == math.huge then norm = maximum
        elseif norm_type == 1 then norm = sum
        else norm = sum ^ (1 / norm_type) end
        assert(norm == norm and norm >= 0 and norm < math.huge, "non-finite gradient norm")
        return norm
    end
    local total, gpu = 0, {}
    for _, value in ipairs(gradients) do
        if value ~= false then
            local input = tensor.state(value)
            if input.count > 0 then
                if input.buffer.device == "cuda" then
                    gpu[#gpu + 1] = input
                else
                    total = total + cpu.sum_squares(input)
                end
            end
        end
    end
    if #gpu > 0 then total = total + cuda.sum_squares(gpu) end
    local norm = math.sqrt(total)
    assert(norm >= 0 and norm < math.huge, "non-finite gradient norm")
    return norm
end

local function scale(gradient, factor, inplace)
    local input = tensor.state(gradient)
    if input.count == 0 then return gradient end
    local output = inplace and gradient or tensor.empty(input.shape, input.buffer.device, "float32")
    local backend = input.buffer.device == "cuda" and cuda or cpu
    backend.scale(input, tensor.state(output), factor)
    if inplace then tensor.bump(input) end
    return output
end

function clip.grad_norm(parameters, norm_type)
    norm_type = validate_norm_type(norm_type)
    capture.require_eager("computing gradient norm")
    replay.reject("computing gradient norm")
    layout.dense_length(parameters, "grad_norm parameters", tensor.state)
    local targets, seen, gradients = {}, {}, {}
    for _, parameter in ipairs(parameters) do
        local state = tensor.state(parameter)
        assert(state and (state.buffer.dtype == "float32" or state.buffer.dtype == "bfloat16")
            and not tape.node(tape.graph(), parameter),
            "grad_norm parameters must be float32/bfloat16 leaf tensors")
        targets[state.buffer] = true
    end
    for _, parameter in ipairs(parameters) do
        local gradient = rawget(parameter, "grad")
        if gradient ~= nil and not seen[parameter] then
            local target, source = tensor.state(parameter), gradient_state(gradient)
            assert(layout.same_shape(target.shape, source.shape) and target.buffer.device == source.buffer.device,
                "gradient shape and device must match its parameter")
            if source.count > 0 then
                assert(not targets[source.buffer], "grad_norm requires separate parameter and gradient storage")
                targets[source.buffer] = true
                seen[parameter] = true
                gradients[#gradients + 1] = gradient
            end
        end
    end
    return total_norm(gradients, norm_type)
end

function clip.clip_grad_norm_(parameters, max_norm, norm_type)
    norm_type = validate_norm_type(norm_type)
    validate_limit(max_norm)
    layout.dense_length(parameters, "clip_grad_norm_ parameters", tensor.state)
    local targets, seen, gradients = {}, {}, {}
    for _, parameter in ipairs(parameters) do
        local state = tensor.state(parameter)
        assert(state and (state.buffer.dtype == "float32" or state.buffer.dtype == "bfloat16")
            and not tape.node(tape.graph(), parameter),
            "clip_grad_norm_ parameters must be float32/bfloat16 leaf tensors")
        targets[state.buffer] = true
    end
    for _, parameter in ipairs(parameters) do
        local gradient = rawget(parameter, "grad")
        if gradient ~= nil and not seen[parameter] then
            local target, source = tensor.state(parameter), gradient_state(gradient)
            assert(layout.same_shape(target.shape, source.shape) and target.buffer.device == source.buffer.device,
                "gradient shape and device must match its parameter")
            if source.count > 0 then
                assert(not targets[source.buffer], "gradient clipping requires separate parameter and gradient storage")
                targets[source.buffer] = true
                tensor.assert_writable(source)
                tape.assert_writes_allowed(gradient)
            end
            gradients[#gradients + 1], seen[parameter] = gradient, true
        end
    end
    local norm = total_norm(gradients, norm_type)
    if norm > max_norm then
        local factor = max_norm / norm
        for _, gradient in ipairs(gradients) do scale(gradient, factor, true) end
    end
    return norm
end

function clip.clip_grad_value_(parameters, max_value)
    validate_limit(max_value)
    layout.dense_length(parameters, "clip_grad_value_ parameters", tensor.state)
    local targets, seen, gradients = {}, {}, {}
    for _, parameter in ipairs(parameters) do
        local state = tensor.state(parameter)
        assert(state and (state.buffer.dtype == "float32" or state.buffer.dtype == "bfloat16")
            and not tape.node(tape.graph(), parameter),
            "clip_grad_value_ parameters must be float32/bfloat16 leaf tensors")
        targets[state.buffer] = true
    end
    for _, parameter in ipairs(parameters) do
        local gradient = rawget(parameter, "grad")
        if gradient ~= nil and not seen[parameter] then
            local target, source = tensor.state(parameter), gradient_state(gradient)
            assert(layout.same_shape(target.shape, source.shape) and target.buffer.device == source.buffer.device,
                "gradient shape and device must match its parameter")
            if source.count > 0 then
                assert(not targets[source.buffer], "gradient clipping requires separate parameter and gradient storage")
                targets[source.buffer] = true
                tensor.assert_writable(source)
                tape.assert_writes_allowed(gradient)
            end
            gradients[#gradients + 1], seen[parameter] = gradient, true
        end
    end
    for _, gradient in ipairs(gradients) do
        local source = tensor.state(gradient)
        if source.count > 0 then
            local backend = source.buffer.device == "cuda" and cuda or cpu
            backend.clamp(source, source, max_value)
            tensor.bump(source)
        end
    end
end

function clip.clip_by_global_value(gradients, max_value)
    validate_limit(max_value)
    layout.dense_length(gradients, "clip_by_global_value gradients", function(value)
        return value == false or tensor.state(value)
    end)
    for _, value in ipairs(gradients) do
        if value ~= false then gradient_state(value) end
    end
    local result = {}
    for index, value in ipairs(gradients) do
        if value == false then
            result[index] = false
        else
            local input = tensor.state(value)
            if input.count == 0 then
                result[index] = value
            else
                local output = tensor.empty(input.shape, input.buffer.device, "float32")
                local backend = input.buffer.device == "cuda" and cuda or cpu
                backend.clamp(input, tensor.state(output), max_value)
                result[index] = output
            end
        end
    end
    return result
end

function clip.clip_by_global_norm(gradients, max_norm, norm_type)
    norm_type = validate_norm_type(norm_type)
    validate_limit(max_norm)
    layout.dense_length(gradients, "clip_by_global_norm gradients", function(value)
        return value == false or tensor.state(value)
    end)
    for _, value in ipairs(gradients) do
        if value ~= false then gradient_state(value) end
    end
    local norm = total_norm(gradients, norm_type)
    if norm <= max_norm then return layout.copy(gradients), norm end

    local result, factor = {}, max_norm / norm
    for index, value in ipairs(gradients) do
        result[index] = value ~= false and scale(value, factor, false) or false
    end
    return result, norm
end

function clip.zero_grad(parameters)
    capture.require_eager("clearing gradients")
    replay.reject("clearing gradients")
    layout.dense_length(parameters, "zero_grad parameters", tensor.state)
    for _, parameter in ipairs(parameters) do
        local state = tensor.state(parameter)
        assert(state and (state.buffer.dtype == "float32" or state.buffer.dtype == "bfloat16")
            and not tape.node(tape.graph(), parameter),
            "zero_grad parameters must be float32/bfloat16 leaf tensors")
    end
    for _, parameter in ipairs(parameters) do rawset(parameter, "grad", nil) end
end

return clip
