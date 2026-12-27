-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local policy = require("snowmoon.autograd.remat_policy")
local registry = require("snowmoon.ops.registry")
local remat = require("snowmoon.autograd.remat")
local replay = require("snowmoon.core.replay")
local softmax_ops = require("snowmoon.ops.composites.softmax")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local softmax = {}

local function rematerializable(input, axis, core)
    local state = tensor.state(input)
    if state and state.buffer.device == "cuda" and state.count > 0
        and not capture.current() and not replay.current()
        and not registry.higher_order() and not registry.forward_active()
        and tape.recording() and tape.requires_grad(input) then
        local bytes = state.count * dtype.resolve(state.buffer.dtype).bytes
        if policy.select("softmax", bytes) then
            local wrapped = remat.wrap(function(value) return core(value, axis) end)
            return wrapped(input)
        end
    end
    return nil
end

function softmax.softmax(input, axis)
    local output = rematerializable(input, axis, softmax_ops.softmax)
    if output ~= nil then return output end
    return softmax_ops.softmax(input, axis)
end

function softmax.log_softmax(input, axis)
    local output = rematerializable(input, axis, softmax_ops.log_softmax)
    if output ~= nil then return output end
    return softmax_ops.log_softmax(input, axis)
end

return softmax
