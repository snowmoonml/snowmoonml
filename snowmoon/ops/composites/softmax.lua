-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.softmax")
local cpu_bf16 = require("snowmoon.backend.cpu.softmax_bf16")
local log_softmax_cpu = require("snowmoon.backend.cpu.log_softmax")
local cuda = require("snowmoon.backend.cuda.softmax")
local capture = require("snowmoon.core.capture")
local dropout_plan = require("snowmoon.ops.dropout_plan")
local layout = require("snowmoon.core.layout")
local precision = require("snowmoon.core.precision")
local reduction = require("snowmoon.ops.reduction")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

local function default_axis(rank, axis)
    if axis == nil and rank > 0 then
        return rank
    end
    if type(axis) == "number" and axis == axis and axis < 0
        and math.abs(axis) < 2^53 and axis % 1 == 0 then
        axis = rank + axis + 1
    end
    if axis ~= nil then return layout.index(axis, rank, "softmax dimension") end
end

local function shape(inputs, axis)
    local input = inputs[1]
    axis = default_axis(#input.shape, axis)
    local groups = reduction(input, axis)
    assert(groups.reduction_count > 0, "softmax requires a non-empty reduction dimension")
    local strides = layout.contiguous(input.shape)
    return {
        shape = input.shape, groups = groups.shape, group_strides = groups.output_strides,
        width = groups.reduction_count, axis = axis, input_stride = axis and input.strides[axis] or 0,
        output_stride = axis and strides[axis] or 1,
    }
end

local function reference(input, axis)
    axis = default_axis(#input:shape(), axis)
    local weights = (input - input:max(axis, true)):exp()
    return weights / weights:sum(axis, true)
end

local function softmax_backward(gradient, node)
    local axis = node.plan.axis
    local output = registry.call("softmax", node.arguments[1], axis)
    local total = (gradient * output):sum(axis, true)
    return output * (gradient - total)
end

registry.define{
    name = "softmax", arity = 1, parameters = 1, internal = true,
    shape = shape, forward = { cpu = cpu, cuda = cuda.forward },
    save_inputs = { 1 }, higher_order = true,
    jvp = function(d, output, plan)
        local tangent = d[1] or tensor.full_like(output, 0)
        local total = (tangent * output):sum(plan.axis, true)
        return output * (tangent - total)
    end,
    backward = softmax_backward,
}

registry.define{
    name = "softmax_bf16_cpu_rows", arity = 1, parameters = 1, internal = true,
    bfloat16 = true, mixed_dtypes = true,
    shape = function(inputs, axis)
        local shape = inputs[1].shape
        local rank = #shape
        assert(rank >= 1 and axis == rank, "softmax_bf16_cpu_rows expects the last axis")
        return { shape = shape, width = shape[rank], axis = rank, rows = inputs[1].count / shape[rank] }
    end,
    forward = { cpu = cpu_bf16.forward },
    save_inputs = { 1 },
    backward = function(gradient, node)
        local input = node.arguments[1]
        local gradient_state = tensor.state(gradient)
        if gradient_state.buffer.dtype ~= "float32" then gradient = gradient:cast("float32") end
        if not layout.is_contiguous(tensor.state(gradient)) then gradient = gradient:to("cpu") end
        local result = tensor.empty(node.plan.shape, "cpu", "float32")
        cpu_bf16.backward(tensor.state(result), node.plan, tensor.state(input), tensor.state(gradient))
        return result
    end,
    jvp = false,
}

registry.define{
    name = "softmax_rows", arity = 1, parameters = 3, internal = true, save_inputs = { 1 },
    bfloat16 = true, mixed_dtypes = true,
    autocast_output = function(plan) return plan.divisor ~= nil end,
    shape = function(inputs, divisor, probability, seed)
        local dims = inputs[1].shape
        if probability ~= nil then
            assert(divisor, "softmax dropout requires causal rows")
            local plan = dropout_plan.seeded(dims, probability, seed)
            plan.width, plan.divisor = dims[#dims], divisor
            return plan
        end
        return { shape = dims, width = dims[#dims], divisor = divisor }
    end,
    forward = { cuda = cuda.forward_rows },
    backward = function(gradient, node)
        local result = tensor.empty(node.plan.shape, "cuda", "float32")
        cuda.backward_rows(tensor.state(result), node.plan, tensor.state(node.arguments[1]), tensor.state(gradient))
        return result
    end,
}

registry.define{
    name = "log_softmax_cpu", arity = 1, parameters = 1, internal = true,
    shape = function(inputs, axis)
        local shape = inputs[1].shape
        return { shape = shape, width = shape[axis], axis = axis }
    end,
    forward = { cpu = log_softmax_cpu.forward },
    save_inputs = { 1 },
    backward = function(gradient, node)
        local value = gradient
        if not layout.is_contiguous(tensor.state(value)) then value = value:to(value:device()) end
        local result = tensor.empty(node.plan.shape, "cpu", "float32")
        log_softmax_cpu.backward(tensor.state(result), node.plan, tensor.state(value),
            tensor.state(node.arguments[1]))
        return result
    end,
}

local function storage_cast(output, input)
    local state = tensor.state(output)
    if state and state.buffer.device == "cuda" and state.buffer.dtype == "float32"
        and not capture.current() and not replay.current()
        and not registry.higher_order() and not registry.forward_active() then
        local storage = precision.get("activations")
        if storage == "bfloat16" or storage == "float16" then return output:cast(storage) end
    end
    return output
end

local function softmax_values(input, axis)
    local state = tensor.state(input)
    if state then axis = default_axis(#state.shape, axis) end
    if state and state.buffer.dtype == "bfloat16" then
        if state.buffer.device == "cpu"
            and not capture.current() and not replay.current()
            and not registry.higher_order() and not registry.forward_active()
            and state.count > 0 and layout.is_contiguous(state) then
            local rank = #state.shape
            local resolved = default_axis(rank, axis)
            if resolved and resolved == rank and state.shape[rank] >= 8 then
                return registry.call("softmax_bf16_cpu_rows", input, resolved)
            end
        end
        if state.buffer.device == "cuda" and precision.get("activations") == "bfloat16"
            and not capture.current() and not replay.current()
            and not registry.higher_order() and not registry.forward_active()
            and state.count > 0 and layout.is_contiguous(state) then
            local rank = #state.shape
            local resolved = default_axis(rank, axis)
            if rank >= 1 and rank <= 4 and resolved and resolved == rank
                and state.shape[rank] <= 256 then
                return registry.call("softmax_rows", input)
            end
        end
        return softmax_values(input:cast("float32"), axis):cast("bfloat16")
    end
    if state and (state.buffer.dtype == "float64" or state.buffer.device == "metal" or state.buffer.device == "rocm") then
        return reference(input, axis)
    end
    if state and state.buffer.device == "cuda" and state.buffer.dtype == "float32"
        and not capture.current() and not registry.higher_order() then
        local rank = #state.shape
        if rank >= 1 and rank <= 4 and (axis == nil or axis == rank) and state.count > 0
            and state.shape[rank] <= 256 and layout.is_contiguous(state) then
            return registry.call("softmax_rows", input)
        end
    end
    if state and state.buffer.device == "cpu" and state.buffer.dtype == "float32"
        and registry.tracked(input) then
        local resolved = default_axis(#state.shape, axis)
        local width = resolved and state.shape[resolved] or 0
        if width < 8 then return reference(input, axis) end
    end
    return registry.call("softmax", input, axis)
end

local function softmax(input, axis)
    return storage_cast(softmax_values(input, axis), input)
end

registry.define{
    name = "log_softmax_cuda", arity = 1, parameters = 1, internal = true,
    shape = function(inputs, axis)
        local shape = inputs[1].shape
        return { shape = shape, width = shape[axis], axis = axis }
    end,
    forward = { cuda = cuda.forward_log },
    save_output = true,
    backward = function(gradient, node, output)
        local value = gradient
        if not layout.is_contiguous(tensor.state(value)) then value = value:to(value:device()) end
        local result = tensor.empty(node.plan.shape, "cuda", "float32")
        cuda.backward_log(tensor.state(result), node.plan, tensor.state(value), tensor.state(output))
        return result
    end,
    higher_order = function(gradient, node)
        local logits = node.arguments[1]
        local axis = node.plan.axis
        local probabilities = registry.call("softmax", logits, axis)
        return gradient - probabilities * gradient:sum(axis, true)
    end,
    jvp = function(d, output, plan)
        local tangent = d[1] or tensor.full_like(output, 0)
        local probabilities = output:exp()
        local total = (tangent * probabilities):sum(plan.axis, true)
        return tangent - total
    end,
}

local function log_softmax_values(input, axis)
    local state = tensor.state(input)
    if state then axis = default_axis(#state.shape, axis) end
    if state and state.buffer.dtype == "bfloat16" then
        return log_softmax_values(input:cast("float32"), axis):cast("bfloat16")
    end
    if state and state.buffer.device == "cuda" and state.buffer.dtype == "float32"
        and state.count > 0 and layout.is_contiguous(state)
        and not capture.current() and not replay.current()
        and not registry.higher_order() and not registry.forward_active() then
        local rank = #state.shape
        local resolved = default_axis(rank, axis)
        if resolved and resolved == rank and state.shape[rank] <= 1024 then
            return registry.call("log_softmax_cuda", input, resolved)
        end
    end
    if state and state.buffer.device == "cpu" and state.buffer.dtype == "float32"
        and state.count > 0 and layout.is_contiguous(state) then
        local rank = #state.shape
        local resolved = default_axis(rank, axis)
        if resolved and resolved == rank then
            local width = state.shape[rank]
            if width >= 8 or not registry.tracked(input) then
                if not capture.current() and not registry.higher_order() then
                    return registry.call("log_softmax_cpu", input, resolved)
                end
            end
        end
    end
    axis = default_axis(#input:shape(), axis)
    local shifted = input - input:max(axis, true)
    return shifted - shifted:exp():sum(axis, true):log()
end

local function log_softmax(input, axis)
    return storage_cast(log_softmax_values(input, axis), input)
end

return { softmax = softmax, log_softmax = log_softmax }
