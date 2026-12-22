-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local cpu = require("snowmoon.backend.cpu.ctc")
local ctc_shape = require("snowmoon.ops.ctc_shape")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")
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

registry.define{
    name = "ctc_loss", arity = 1, parameters = 3, internal = true,
    shape = shape, forward = { cpu = cpu.forward, cuda = cuda and cuda.forward }, save_inputs = { 1 },
    forward_tracked = { cpu = cpu.forward_tracked, cuda = cuda and cuda.forward_tracked },
    backward = function(g, node)
        local input = node.arguments[1]
        if input:device() == "cuda" then
            local gradient = tensor.empty(input:shape(), "cuda", "float32")
            cuda.gradient(tensor.state(gradient), node.plan, tensor.state(g))
            return gradient
        end
        local gradient = tensor.full_like(input, 0)
        cpu.gradient(tensor.state(gradient), node.plan, g:get())
        return gradient
    end,
}

return function(logits, targets, lengths, blank)
    capture.require_eager("CTC loss with dynamic targets")
    local state = assert(tensor.state(logits), "CTC expects a logits tensor")
    local device = state.buffer.device
    if device == "cuda" and cuda and (state.shape[1] or 0) <= 65535 then
        return registry.call("ctc_loss", logits, targets, lengths, blank)
    end
    local host = device == "cpu" and logits or logits:to("cpu")
    local result = registry.call("ctc_loss", host, targets, lengths, blank)
    return device == "cpu" and result or result:to(device)
end
