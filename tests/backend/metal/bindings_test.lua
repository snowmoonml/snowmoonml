-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local check = require("tests.check")
local metal = require("snowmoon.backend.metal.device")
local ops = require("snowmoon.backend.metal.ops")

local function state(handle, shape, strides, offset, count, dtype)
    return { buffer = { native = ffi.cast("void *", handle), dtype = dtype or "float32" },
        shape = shape, strides = strides, offset = offset, count = count }
end

local a = state(1, { 2, 2 }, { 2, 1 }, 0, 4)
local b = state(1, { 2, 2 }, { 1, 2 }, 3, 4)
local output = state(2, { 2, 2 }, { 2, 1 }, 0, 4)
local c = state(3, { 2, 2 }, { 2, 1 }, 0, 4)
local mask = state(4, { 2, 2 }, { 2, 1 }, 0, 4, "bool")
local plan = { shape = a.shape, input_strides = { a.strides, b.strides, c.strides } }

-- Reject repeated native addresses before loading the bridge.
check.fails("Metal shader buffer bindings overlap", function()
    metal.dispatch("unused", { a.buffer, b.buffer }, ffi.new("float[1]"), 4)
end)
check.fails("missing Metal buffer", function()
    metal.dispatch("unused", { { native = ffi.cast("void *", 0) } }, ffi.new("float[1]"), 4)
end)

local dispatch, matmul = metal.dispatch, metal.matmul
local call
metal.dispatch = function(name, buffers, parameters, count, groups)
    call = { name = name, buffers = buffers, parameters = parameters, count = count, groups = groups }
    for index, buffer in ipairs(buffers) do
        for previous = 1, index - 1 do
            assert(buffer.native ~= buffers[previous].native, "duplicate device binding")
        end
    end
end
metal.matmul = function()
    call = { name = "MPS" }
end

local function verify()
    ops.pointwise("add")(output, plan, { a, { scalar = 3 } })
    assert(call.name == "pointwise_1" and #call.buffers == 2 and call.count == 4)
    assert(call.buffers[1] == a.buffer and call.buffers[2] == output.buffer)
    assert(call.parameters.scalar_mask == 6 and call.parameters.scalars[1] == 3)

    ops.pointwise("mul")(output, plan, { a, b })
    assert(call.name == "pointwise_1" and #call.buffers == 2)
    assert(call.parameters.bindings[0] == 0 and call.parameters.bindings[1] == 0)
    assert(call.parameters.offsets[1] == 3 and call.parameters.inputs[1].strides[1] == 2)

    ops.pointwise("where")(output, plan, { mask, a, b })
    assert(call.name == "pointwise_2" and #call.buffers == 3)
    assert(call.parameters.boolean_mask == 1 and call.parameters.bindings[0] == 0)
    assert(call.parameters.bindings[1] == 1 and call.parameters.bindings[2] == 1)

    ops.pointwise("where")(output, plan, { mask, a, c })
    assert(call.name == "pointwise_3" and #call.buffers == 4)
    assert(call.parameters.bindings[0] == 0 and call.parameters.bindings[1] == 1 and call.parameters.bindings[2] == 2)

    local matrix_plan = { batches = 1, batch_shape = {}, left_batch_strides = {}, right_batch_strides = {},
        rows = 2, columns = 2, inner = 2, left_row_stride = 2, left_inner_stride = 1,
        right_inner_stride = 1, right_column_stride = 2 }
    ops.matmul(output, matrix_plan, { a, b })
    assert(call.name == "matmul_shared" and #call.buffers == 2 and call.parameters.b_offset == 3)
    ops.matmul(output, matrix_plan, { a, c })
    assert(call.name == "MPS")

    local empty = state(nil, { 2, 0 }, { 1, 1 }, 0, 0)
    local reduced = state(2, { 2 }, { 1 }, 0, 2)
    ops.reduction(0)(reduced, { reduction_count = 0 }, { empty })
    assert(call.name == "fill_fp32" and #call.buffers == 1 and call.parameters[0] == 0)
    ops.reduction(1)(reduced, { reduction_count = 0 }, { empty })
    assert(call.name == "fill_fp32" and call.parameters[0] ~= call.parameters[0])
end

local ok, issue = pcall(verify)
metal.dispatch, metal.matmul = dispatch, matmul
assert(ok, issue)
print("PASS Metal shader argument slots and storage aliasing with a mock device")
