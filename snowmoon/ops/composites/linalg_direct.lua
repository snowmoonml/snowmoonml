-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local cpu_lstsq = require("snowmoon.backend.cpu.lstsq")
local cpu_pinv = require("snowmoon.backend.cpu.pinv")
local layout = require("snowmoon.core.layout")
local replay = require("snowmoon.core.replay")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local direct = {}

local function batches_of(batch_shape)
    local batches = 1
    for index = 1, #batch_shape do batches = batches * batch_shape[index] end
    return batches
end

function direct.lstsq(input, right_hand_side, state, rhs_state, rows, columns, batch_shape, vector, refine, options)
    if refine ~= 0 or (options ~= nil and (type(options) ~= "table" or next(options) ~= nil))
        or rows < columns or state.buffer.device ~= "cpu"
        or not layout.is_contiguous(state) or not layout.is_contiguous(rhs_state)
        or capture.current() or replay.current()
        or registry.tracked(input) or registry.tracked(right_hand_side)
        or registry.forward_active() or registry.higher_order() then
        return nil
    end
    local batch_rank = #batch_shape
    local shape, width = {}, 1
    for index = 1, batch_rank do shape[index] = batch_shape[index] end
    shape[#shape + 1] = columns
    if not vector then
        width = rhs_state.shape[batch_rank + 2]
        shape[#shape + 1] = width
    end
    local solution = tensor.empty(shape, "cpu", state.buffer.dtype)
    if cpu_lstsq.run(state, rhs_state, tensor.state(solution), batches_of(batch_shape),
        rows, columns, width) then
        return solution
    end
end

function direct.pinv(input, state, input_rows, input_columns, batch_shape, relative, atol, svd_options, hermitian)
    if hermitian or svd_options.sweeps ~= nil or svd_options.tol ~= nil
        or state.buffer.device ~= "cpu" or not layout.is_contiguous(state)
        or capture.current() or replay.current()
        or registry.tracked(input) or registry.forward_active() or registry.higher_order() then
        return nil
    end
    local shape = {}
    for index = 1, #batch_shape do shape[index] = batch_shape[index] end
    shape[#shape + 1], shape[#shape + 2] = input_columns, input_rows
    local result = tensor.empty(shape, "cpu", state.buffer.dtype)
    if cpu_pinv.run(state, tensor.state(result), batches_of(batch_shape),
        input_rows, input_columns, relative, atol) then
        return result
    end
end

return direct
