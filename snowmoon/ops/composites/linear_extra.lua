-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local joining = require("snowmoon.ops.primitives.concat")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local linear = {}

local function state(value, label)
    return assert(tensor.state(value), label .. " expects tensors")
end

local function coefficients(options, label)
    assert(options == nil or type(options) == "table", label .. " options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "beta" or key == "alpha", "unknown " .. label .. " option: " .. tostring(key))
    end
    local beta = options.beta == nil and 1 or options.beta
    local alpha = options.alpha == nil and 1 or options.alpha
    assert(type(beta) == "number" and beta == beta and math.abs(beta) < math.huge,
        label .. " beta must be finite")
    assert(type(alpha) == "number" and alpha == alpha and math.abs(alpha) < math.huge,
        label .. " alpha must be finite")
    return beta, alpha
end

local function add_scaled(product, input, beta, alpha)
    local result = alpha == 1 and product or product * alpha
    if beta ~= 0 then
        local extra = beta == 1 and input or input * beta
        result = result + extra
    end
    return result
end

function linear.addmm(input, mat1, mat2, options)
    state(input, "addmm")
    local left, right = state(mat1, "addmm"), state(mat2, "addmm")
    local beta, alpha = coefficients(options, "addmm")
    assert(#left.shape == 2 and #right.shape == 2, "addmm mat1 and mat2 must be rank-2 tensors")
    assert(left.shape[2] == right.shape[1], "addmm inner dimensions must match")
    local product = registry.call("matmul", mat1, mat2)
    return add_scaled(product, input, beta, alpha)
end

function linear.addmv(input, mat, vec, options)
    state(input, "addmv")
    local matrix, vector = state(mat, "addmv"), state(vec, "addmv")
    local beta, alpha = coefficients(options, "addmv")
    assert(#matrix.shape == 2, "addmv mat must be a rank-2 tensor")
    assert(#vector.shape == 1, "addmv vec must be a rank-1 tensor")
    assert(matrix.shape[2] == vector.shape[1], "addmv inner dimensions must match")
    local product = registry.call("matmul", mat, vec)
    return add_scaled(product, input, beta, alpha)
end

function linear.addbmm(input, batch1, batch2, options)
    state(input, "addbmm")
    local left, right = state(batch1, "addbmm"), state(batch2, "addbmm")
    local beta, alpha = coefficients(options, "addbmm")
    assert(#left.shape == 3 and #right.shape == 3, "addbmm batch1 and batch2 must be rank-3 tensors")
    assert(left.shape[1] == right.shape[1], "addbmm batch dimensions must match")
    assert(left.shape[3] == right.shape[2], "addbmm inner dimensions must match")
    local product = registry.call("matmul", batch1, batch2)
    local summed = product:sum(1, false)
    return add_scaled(summed, input, beta, alpha)
end

function linear.baddbmm(input, batch1, batch2, options)
    local target = state(input, "baddbmm")
    local left, right = state(batch1, "baddbmm"), state(batch2, "baddbmm")
    local beta, alpha = coefficients(options, "baddbmm")
    assert(#left.shape == 3 and #right.shape == 3, "baddbmm batch1 and batch2 must be rank-3 tensors")
    assert(left.shape[1] == right.shape[1], "baddbmm batch dimensions must match")
    assert(left.shape[3] == right.shape[2], "baddbmm inner dimensions must match")
    assert(#target.shape == 3 and target.shape[1] == left.shape[1]
        and target.shape[2] == left.shape[2] and target.shape[3] == right.shape[3],
        "baddbmm input shape must match the batched product")
    local product = registry.call("matmul", batch1, batch2)
    return add_scaled(product, input, beta, alpha)
end

function linear.cdist(x1, x2, options)
    local first, second = state(x1, "cdist"), state(x2, "cdist")
    assert(#first.shape == 3 and #second.shape == 3, "cdist expects rank-3 {batch, rows, features} tensors")
    assert(first.shape[1] == second.shape[1] and first.shape[3] == second.shape[3],
        "cdist batch and feature dimensions must match")
    assert(dtype.is_floating(first.buffer.dtype) and dtype.is_floating(second.buffer.dtype),
        "cdist expects floating-point tensors")
    assert(first.buffer.dtype == second.buffer.dtype, "cdist inputs must share dtype")
    assert(options == nil or type(options) == "table", "cdist options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "p", "unknown cdist option: " .. tostring(key))
    end
    local p = options.p == nil and 2 or options.p
    assert(type(p) == "number" and p == p and p > 0, "cdist p must be positive or infinity")
    local narrow = first.buffer.dtype == "bfloat16"
    if narrow then
        x1, x2 = x1:cast("float32"), x2:cast("float32")
    end
    local batch, rows, features = first.shape[1], first.shape[2], first.shape[3]
    local columns = second.shape[2]
    local difference = x1:reshape({ batch, rows, 1, features }) - x2:reshape({ batch, 1, columns, features })
    local distance
    if p == math.huge then
        distance = difference:abs():max(4, false)
    elseif p == 1 then
        distance = difference:abs():sum(4, false)
    elseif p == 2 then
        distance = (difference * difference):sum(4, false):sqrt()
    else
        distance = difference:abs():pow(p):sum(4, false):pow(1 / p)
    end
    if narrow then distance = distance:cast("bfloat16") end
    return distance
end

function linear.inner(a, b)
    local left, right = state(a, "inner"), state(b, "inner")
    assert(#left.shape >= 1 and #right.shape >= 1, "inner expects tensors with at least one dimension")
    assert(left.shape[#left.shape] == right.shape[#right.shape], "inner final dimensions must match")
    return linear.tensordot(a, b, { { #left.shape }, { #right.shape } })
end

function linear.ger(a, b)
    local left, right = state(a, "ger"), state(b, "ger")
    assert(#left.shape == 1 and #right.shape == 1, "ger vectors must be rank-1 tensors")
    assert(left.buffer.dtype == right.buffer.dtype and left.buffer.device == right.buffer.device,
        "ger vectors must share dtype and device")
    local narrow = left.buffer.dtype == "bfloat16"
    local first, second = a, b
    if narrow then first, second = first:cast("float32"), second:cast("float32") end
    local result = first:reshape({ left.shape[1], 1 }) * second:reshape({ 1, right.shape[1] })
    return narrow and result:cast("bfloat16") or result
end

function linear.mm(a, b)
    local left, right = state(a, "mm"), state(b, "mm")
    assert(#left.shape == 2 and #right.shape == 2, "mm expects rank-2 matrices")
    assert(left.shape[2] == right.shape[1], "mm inner dimensions must match")
    return registry.call("matmul", a, b)
end

function linear.mv(a, b)
    local matrix, vector = state(a, "mv"), state(b, "mv")
    assert(#matrix.shape == 2, "mv matrix must be rank 2")
    assert(#vector.shape == 1, "mv vector must be rank 1")
    assert(matrix.shape[2] == vector.shape[1], "mv inner dimensions must match")
    return registry.call("matmul", a, b)
end

function linear.bmm(a, b)
    local left, right = state(a, "bmm"), state(b, "bmm")
    assert(#left.shape == 3 and #right.shape == 3, "bmm expects rank-3 batched matrices")
    assert(left.shape[1] == right.shape[1], "bmm batch dimensions must match")
    assert(left.shape[3] == right.shape[2], "bmm inner dimensions must match")
    return registry.call("matmul", a, b)
end

function linear.addr(input, vec1, vec2, options)
    state(input, "addr")
    local first, second = state(vec1, "addr"), state(vec2, "addr")
    assert(#first.shape == 1 and #second.shape == 1, "addr vectors must be rank-1 tensors")
    local beta, alpha = coefficients(options, "addr")
    local outer = vec1:reshape({ first.shape[1], 1 }) * vec2:reshape({ 1, second.shape[1] })
    return add_scaled(outer, input, beta, alpha)
end

function linear.kron(a, b)
    local left, right = state(a, "kron"), state(b, "kron")
    local left_rank, right_rank = #left.shape, #right.shape
    assert(left_rank == right_rank, "kron inputs must share rank")
    assert(left.buffer.dtype == right.buffer.dtype, "kron inputs must share dtype")
    if left_rank == 0 then return a * b end
    local narrow = left.buffer.dtype == "bfloat16"
    local lv, rv = a, b
    if narrow then lv, rv = lv:cast("float32"), rv:cast("float32") end
    local left_view, right_view, output_shape = {}, {}, {}
    for axis = 1, left_rank do
        local le, re = left.shape[axis], right.shape[axis]
        left_view[#left_view + 1] = le
        left_view[#left_view + 1] = 1
        right_view[#right_view + 1] = 1
        right_view[#right_view + 1] = re
        output_shape[#output_shape + 1] = le * re
    end
    local result = lv:reshape(left_view) * rv:reshape(right_view)
    result = result:reshape(output_shape)
    if narrow then result = result:cast("bfloat16") end
    return result
end

function linear.block_diag(tensors)
    assert(type(tensors) == "table", "block_diag expects a dense array of rank-2 tensors")
    local count = 0
    for key in pairs(tensors) do
        assert(type(key) == "number" and key >= 1 and key <= #tensors and key % 1 == 0,
            "block_diag expects a dense array of rank-2 tensors")
        count = count + 1
    end
    assert(count == #tensors and count > 0, "block_diag requires a non-empty dense array of tensors")
    local states, rows, columns = {}, 0, 0
    for index = 1, count do
        local current = state(tensors[index], "block_diag")
        assert(#current.shape == 2, "block_diag expects rank-2 tensors")
        if index > 1 then
            assert(current.buffer.dtype == states[1].buffer.dtype and current.buffer.device == states[1].buffer.device,
                "block_diag tensors must share dtype and device")
        end
        states[index] = current
        rows = rows + current.shape[1]
        columns = columns + current.shape[2]
        assert(rows < 2^51 and columns < 2^51, "block_diag output exceeds tensor allocation range")
    end
    local format = states[1].buffer.dtype
    local function zero_block(value, current, width)
        if width == 0 then return nil end
        local height = current.shape[1]
        local base = format == "bool" and value:cast("int64") * 0 or value * 0
        local column = registry.call("sum", base, 2, true)
        return column:expand({ height, width })
    end
    local row_parts, start = {}, 0
    for index = 1, count do
        local current = states[index]
        local height, width = current.shape[1], current.shape[2]
        local parts = {}
        local leading = zero_block(tensors[index], current, start)
        if leading ~= nil then parts[#parts + 1] = leading end
        parts[#parts + 1] = tensors[index]
        local trailing = zero_block(tensors[index], current, columns - start - width)
        if trailing ~= nil then parts[#parts + 1] = trailing end
        row_parts[#row_parts + 1] = #parts == 1 and parts[1] or joining.concat(parts, 2)
        start = start + width
    end
    return #row_parts == 1 and row_parts[1] or joining.concat(row_parts, 1)
end

local function axis_list(value, rank, label)
    assert(type(value) == "table", label .. " expects dense axis arrays")
    local count = 0
    for key in pairs(value) do
        assert(type(key) == "number" and key >= 1 and key <= #value and key % 1 == 0,
            label .. " expects dense axis arrays")
        count = count + 1
    end
    assert(count == #value, label .. " expects dense axis arrays")
    local seen, axes = {}, {}
    for index = 1, #value do
        local axis = value[index]
        assert(type(axis) == "number" and axis % 1 == 0 and math.abs(axis) < 2^53,
            label .. " axes must be exact integers")
        if axis < 0 then axis = rank + axis + 1 end
        assert(axis >= 1 and axis <= rank, label .. " axis is out of range")
        assert(not seen[axis], label .. " axes must be unique")
        seen[axis] = true
        axes[index] = axis
    end
    return axes, seen
end

local function extent(shape, axes)
    local result = 1
    for _, axis in ipairs(axes) do result = result * shape[axis] end
    return result
end

function linear.tensordot(a, b, axes)
    local left, right = state(a, "tensordot"), state(b, "tensordot")
    local left_rank, right_rank = #left.shape, #right.shape
    if axes == nil then axes = 2 end
    local left_axes, right_axes
    if type(axes) == "number" then
        assert(axes == axes and axes % 1 == 0 and axes >= 0 and axes < 2^53,
            "tensordot axes must be a non-negative exact integer")
        assert(axes <= left_rank and axes <= right_rank, "tensordot contraction count exceeds tensor rank")
        left_axes, right_axes = {}, {}
        for index = 1, axes do
            left_axes[index] = left_rank - axes + index
            right_axes[index] = index
        end
    elseif type(axes) == "table" then
        assert(#axes == 2 and type(axes[1]) == "table" and type(axes[2]) == "table",
            "tensordot axes must be an integer or a pair of axis arrays")
        left_axes = axis_list(axes[1], left_rank, "tensordot left")
        right_axes = axis_list(axes[2], right_rank, "tensordot right")
        assert(#left_axes == #right_axes, "tensordot axis arrays must have equal length")
    else
        error("tensordot axes must be an integer or a pair of axis arrays")
    end
    for index = 1, #left_axes do
        assert(left.shape[left_axes[index]] == right.shape[right_axes[index]],
            "tensordot contracted dimensions must match")
    end
    local left_used, right_used = {}, {}
    for _, axis in ipairs(left_axes) do left_used[axis] = true end
    for _, axis in ipairs(right_axes) do right_used[axis] = true end
    local left_free, right_free = {}, {}
    for axis = 1, left_rank do if not left_used[axis] then left_free[#left_free + 1] = axis end end
    for axis = 1, right_rank do if not right_used[axis] then right_free[#right_free + 1] = axis end end
    local left_order, right_order = {}, {}
    for _, axis in ipairs(left_free) do left_order[#left_order + 1] = axis end
    for _, axis in ipairs(left_axes) do left_order[#left_order + 1] = axis end
    for _, axis in ipairs(right_axes) do right_order[#right_order + 1] = axis end
    for _, axis in ipairs(right_free) do right_order[#right_order + 1] = axis end
    local left_perm = left_rank > 0 and a:permute(left_order):contiguous() or a
    local right_perm = right_rank > 0 and b:permute(right_order):contiguous() or b
    local rows, contracted, columns = extent(left.shape, left_free), extent(left.shape, left_axes),
        extent(right.shape, right_free)
    local narrow = left.buffer.dtype == "bfloat16" or right.buffer.dtype == "bfloat16"
    if narrow then
        left_perm, right_perm = left_perm:cast("float32"), right_perm:cast("float32")
    end
    local product = registry.call("matmul", left_perm:reshape({ rows, contracted }),
        right_perm:reshape({ contracted, columns }))
    local output_shape = {}
    for _, axis in ipairs(left_free) do output_shape[#output_shape + 1] = left.shape[axis] end
    for _, axis in ipairs(right_free) do output_shape[#output_shape + 1] = right.shape[axis] end
    local result = product:reshape(output_shape)
    if narrow then result = result:cast("bfloat16") end
    return result
end

return linear
