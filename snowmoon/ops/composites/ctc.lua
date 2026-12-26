-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local logsumexp = require("snowmoon.ops.composites.logsumexp")
local cpu = require("snowmoon.backend.cpu.ctc")
local ctc_shape = require("snowmoon.ops.ctc_shape")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local memory = require("snowmoon.core.memory")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")
local op = registry.call
local cuda = os.getenv("SNOWMOON_CTC_CUDA") == "1" and require("snowmoon.backend.cuda.ctc") or nil

local function shape(inputs, targets, lengths, blank)
    local plan = ctc_shape(inputs[1], lengths, blank)
    local batch = #plan.frames
    assert(type(targets) == "table" and #targets == batch, "CTC needs one target sequence per sample")
    for index in pairs(targets) do layout.index(index, batch, "CTC target sample") end
    plan.labels, plan.skip, plan.scales = {}, {}, {}
    for index, frames in ipairs(plan.frames) do
        local sequence = targets[index]
        local count = layout.dense_length(sequence, "CTC target sequence")
        local labels, skip, minimum = { plan.blank - 1 }, {}, count
        for position, label in ipairs(sequence) do
            layout.index(label, plan.classes, "CTC target label")
            assert(label ~= plan.blank, "CTC target sequences cannot contain blanks")
            if label == sequence[position - 1] then minimum = minimum + 1 end
            labels[2 * position], labels[2 * position + 1] = label - 1, plan.blank - 1
            skip[2 * position] = position > 1 and label ~= sequence[position - 1]
        end
        assert(frames >= minimum, "CTC input is too short for its target sequence")
        plan.labels[index], plan.skip[index] = labels, skip
        plan.scales[index] = 1 / (batch * math.max(1, count))
    end
    return plan
end

local function ensure_derivatives(input_state, plan)
    if plan.derivatives ~= nil then return end
    local backend = assert(input_state.buffer.device == "cuda" and cuda or cpu, "CTC backend is unavailable")
    local scratch = tensor.empty({}, input_state.buffer.device, input_state.buffer.dtype)
    backend.forward_tracked(tensor.state(scratch), plan, { input_state })
end

local function logit_gradient(input, output, plan, upstream)
    ensure_derivatives(tensor.state(input), plan)
    local gradient = tensor.full_like(input, 0, input:dtype())
    if input:device() == "cuda" then
        cuda.gradient(tensor.state(gradient), plan, tensor.state(upstream))
    else
        cpu.gradient(tensor.state(gradient), plan, upstream:get())
    end
    return gradient
end

local function ctc_gradient_forward(output, plan, inputs)
    local input = inputs[1]
    local source = plan.source
    ensure_derivatives(input, source)
    memory.zero(output.buffer.data, output.buffer.device,
        output.count * dtype.resolve(output.buffer.dtype).bytes, output.buffer)
    if output.buffer.device == "cuda" then
        local upstream = tensor.full({}, 1, { device = "cuda", dtype = output.buffer.dtype })
        cuda.gradient(output, source, tensor.state(upstream))
    else
        cpu.gradient(output, source, 1)
    end
end

registry.define{
    name = "ctc_logit_gradient", arity = 1, parameters = 1, internal = true, float64 = true,
    shape = function(inputs, source)
        assert(type(source) == "table" and type(source.frames) == "table",
            "ctc_logit_gradient requires a CTC plan")
        assert(#inputs[1].shape == 3 and source.classes == inputs[1].shape[3]
            and #source.frames == inputs[1].shape[1], "ctc_logit_gradient plan does not match logits")
        return { shape = layout.copy(inputs[1].shape), dtype = inputs[1].buffer.dtype, source = source }
    end,
    forward = { cpu = ctc_gradient_forward, cuda = cuda and ctc_gradient_forward },
    backward = function()
        error("reverse-mode differentiation of ctc_loss forward-mode JVP is unavailable", 0)
    end,
    higher_order = function()
        error("higher-order differentiation of ctc_loss is unavailable", 0)
    end,
}

registry.define{
    name = "ctc_loss", arity = 1, parameters = 3, internal = true, float64 = true,
    shape = shape, forward = { cpu = cpu.forward, cuda = cuda and cuda.forward }, save_inputs = { 1 },
    forward_tracked = { cpu = cpu.forward_tracked, cuda = cuda and cuda.forward_tracked },
    jvp = function(tangents, output, plan, input)
        local tangent = tangents[1]
        if tangent == nil then return tensor.full_like(output, 0, output:dtype()) end
        local gradient = registry.call("ctc_logit_gradient", input, plan)
        return (gradient * tangent):sum()
    end,
    backward = function(g, node, output)
        return logit_gradient(node.arguments[1], output, node.plan, g)
    end,
}

local function ctc_loss_tensor(logits, targets, lengths, blank)
    local state = assert(tensor.state(logits), "CTC expects a logits tensor")
    local plan = shape({ state }, targets, lengths, blank)
    local log_probs = logits - logsumexp.apply(logits, 3, true)
    local anchor = log_probs:select(1, 1):select(1, 1):select(1, 1)
    local zero = op("mul", anchor, 0)
    local neg_inf = op("sub", zero, 1e30)
    local batch = #plan.frames
    local total
    for b = 1, batch do
        local sequence, skip, frames = plan.labels[b], plan.skip[b], plan.frames[b]
        if frames > 0 then
            local states = #sequence
            local first_probs = log_probs:select(1, b):select(1, 1)
            local alpha = {}
            for s = 1, states do
                if s == 1 then
                    alpha[s] = first_probs:select(1, sequence[1] + 1)
                elseif s == 2 then
                    alpha[s] = first_probs:select(1, sequence[2] + 1)
                else
                    alpha[s] = neg_inf
                end
            end
            for frame = 2, frames do
                local frame_probs = log_probs:select(1, b):select(1, frame)
                local next_alpha = {}
                for s = 1, states do
                    local path = alpha[s]
                    if s > 1 then path = op("logaddexp", path, alpha[s - 1]) end
                    if s > 2 and skip[s] then path = op("logaddexp", path, alpha[s - 2]) end
                    next_alpha[s] = op("add", path, frame_probs:select(1, sequence[s] + 1))
                end
                alpha = next_alpha
            end
            local likelihood = states > 1 and op("logaddexp", alpha[states], alpha[states - 1])
                or alpha[1]
            local contribution = op("mul", likelihood, -plan.scales[b])
            total = total and op("add", total, contribution) or contribution
        else
            total = total and op("add", total, zero) or zero
        end
    end
    return total or zero
end

return function(logits, targets, lengths, blank)
    local record, transform = capture.current()
    if record then
        assert(transform == "ONNX export",
            "CTC loss with dynamic targets is unavailable inside " .. tostring(transform))
        return ctc_loss_tensor(logits, targets, lengths, blank)
    end
    if registry.higher_order() then
        return ctc_loss_tensor(logits, targets, lengths, blank)
    end
    local state = assert(tensor.state(logits), "CTC expects a logits tensor")
    local device = state.buffer.device
    if device == "cuda" and cuda and state.buffer.dtype == "float32" and (state.shape[1] or 0) <= 65535 then
        return registry.call("ctc_loss", logits, targets, lengths, blank)
    end
    local host = device == "cpu" and logits or logits:to("cpu")
    local result = registry.call("ctc_loss", host, targets, lengths, blank)
    return device == "cpu" and result or result:to(device)
end
