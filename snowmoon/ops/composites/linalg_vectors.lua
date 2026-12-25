-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")
local joining = require("snowmoon.ops.primitives.concat")
local layout = require("snowmoon.core.layout")
local pad = require("snowmoon.ops.primitives.pad")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local linalg = {}

local function require_float_tensor(value, name)
    local state = assert(tensor.state(value), name .. " expects a tensor")
    local format = state.buffer.dtype
    assert(format == "float32" or format == "float64", name .. " supports float32 and float64 tensors")
    return state
end

function linalg.diag_embed(input, options)
    local state = require_float_tensor(input, "diag_embed")
    if options == nil then options = {} end
    assert(type(options) == "table", "linalg.diag_embed options must be a table")
    for key in pairs(options) do
        assert(key == "offset", "unknown linalg.diag_embed option: " .. tostring(key))
    end
    local offset = options.offset == nil and 0 or options.offset
    assert(type(offset) == "number" and offset > -2^53 and offset < 2^53 and offset % 1 == 0,
        "linalg.diag_embed offset must be an exact integer")
    capture.require_eager("linalg.diag_embed")
    local rank = #state.shape
    assert(rank >= 1 and state.shape[rank] > 0, "linalg.diag_embed expects a nonempty vector on the last axis")
    local length = state.shape[rank]
    local batch_rank = rank - 1
    local batches = 1
    for axis = 1, batch_rank do batches = batches * state.shape[axis] end
    local size = length + math.abs(offset)
    assert(size * size < 2^51, "linalg.diag_embed matrix exceeds the tensor allocation range")
    local start_row = math.max(1, 1 - offset)
    local before = start_row - 1
    local after = size - before - length
    local values = {}
    for _ = 1, size * size do values[#values + 1] = 0 end
    for index = 1, length do
        local row = before + index
        values[(row - 1) * size + row + offset] = 1
    end
    local selector = tensor.new(values, { 1, size, size },
        { device = state.buffer.device, dtype = state.buffer.dtype })
    local padded
    if batch_rank == 0 then
        padded = pad(input, { { before, after } })
    else
        local shape = {}
        for axis = 1, batch_rank do shape[axis] = state.shape[axis] end
        local paddings = {}
        for _ = 1, batch_rank do paddings[#paddings + 1] = { 0, 0 } end
        paddings[#paddings + 1] = { before, after }
        padded = pad(input, paddings)
    end
    local vector = padded:reshape({ batches, size, 1 })
    local result = selector * vector
    local shape = {}
    for axis = 1, batch_rank do shape[axis] = state.shape[axis] end
    shape[#shape + 1], shape[#shape + 2] = size, size
    return result:reshape(shape)
end

function linalg.cross(left, right, options)
    local left_state = require_float_tensor(left, "cross")
    local right_state = require_float_tensor(right, "cross")
    assert(left_state.buffer.device == right_state.buffer.device
        and left_state.buffer.dtype == right_state.buffer.dtype,
        "cross operands must share device and dtype")
    assert(layout.same_shape(left_state.shape, right_state.shape), "cross operands must have matching shapes")
    local rank = #left_state.shape
    assert(rank >= 1, "cross expects at least one dimension")
    local dim = rank
    if options ~= nil then
        if type(options) == "number" then options = { dim = options } end
        assert(type(options) == "table", "cross options must be a table or axis")
        for key in pairs(options) do
            assert(key == "dim", "unknown linalg.cross option: " .. tostring(key))
        end
        if options.dim ~= nil then dim = options.dim end
    end
    assert(type(dim) == "number" and dim >= 1 and dim <= rank and dim % 1 == 0,
        "cross dim must be a valid one-based axis")
    assert(left_state.shape[dim] == 3, "cross operands must have extent 3 on the selected axis")
    local function component(value, index) return value:select(dim, index) end
    local l1, l2, l3 = component(left, 1), component(left, 2), component(left, 3)
    local r1, r2, r3 = component(right, 1), component(right, 2), component(right, 3)
    return joining.stack({ l2 * r3 - l3 * r2, l3 * r1 - l1 * r3, l1 * r2 - l2 * r1 }, dim)
end


function linalg.diagonal(input, options)
    local state = require_float_tensor(input, "diagonal")
    if options == nil then options = {} end
    assert(type(options) == "table", "linalg.diagonal options must be a table")
    for key in pairs(options) do
        assert(key == "offset", "unknown linalg.diagonal option: " .. tostring(key))
    end
    local offset = options.offset == nil and 0 or options.offset
    assert(type(offset) == "number" and offset > -2^53 and offset < 2^53 and offset % 1 == 0,
        "linalg.diagonal offset must be an exact integer")
    local shape = state.shape
    local rank = #shape
    assert(rank >= 2, "linalg.diagonal expects a matrix with at least two dimensions")
    local rows, columns = shape[rank - 1], shape[rank]
    assert(rows > 0 and columns > 0, "linalg.diagonal expects a non-empty trailing matrix")
    local batch_shape = {}
    for axis = 1, rank - 2 do batch_shape[axis] = shape[axis] end
    local first = math.max(1, 1 - offset)
    local last = math.min(rows, columns - offset)
    local length = last >= first and (last - first + 1) or 0
    local output_shape = {}
    for axis = 1, #batch_shape do output_shape[axis] = batch_shape[axis] end
    output_shape[#output_shape + 1] = length
    if length == 0 then
        return tensor.empty(output_shape, state.buffer.device, state.buffer.dtype)
    end
    local entries = {}
    for position = 0, length - 1 do
        local row = first + position
        local entry = input:select(rank - 1, row):select(rank - 1, row + offset)
        entries[#entries + 1] = entry
    end
    return joining.stack(entries, #batch_shape + 1)
end

function linalg.vector_norm(input, options)
    local state = require_float_tensor(input, "vector_norm")
    if options == nil then options = {} end
    assert(type(options) == "table", "linalg.vector_norm options must be a table")
    for key in pairs(options) do
        assert(key == "ord" or key == "axis" or key == "keepdim",
            "unknown linalg.vector_norm option: " .. tostring(key))
    end
    local ord = options.ord == nil and 2 or options.ord
    assert(ord == 1 or ord == 2 or ord == math.huge or ord == -math.huge,
        "linalg.vector_norm ord must be 1, 2, inf, or -inf")
    local axis = options.axis
    local keepdim = options.keepdim
    if keepdim == nil then keepdim = false end
    assert(type(keepdim) == "boolean", "linalg.vector_norm keepdim must be a boolean")
    if axis ~= nil then
        assert(type(axis) == "number" and axis >= 1 and axis <= #state.shape and axis % 1 == 0,
            "linalg.vector_norm axis must be a valid one-based axis")
    elseif keepdim then
        error("linalg.vector_norm keepdim requires axis", 0)
    end
    local magnitude = registry.call("abs", input)
    if axis == nil then
        if ord == 1 then return magnitude:sum() end
        if ord == 2 then
            return registry.call("sqrt", registry.call("mul", input, input):sum())
        end
        if ord == math.huge then return magnitude:max() end
        return registry.call("neg", registry.call("max", registry.call("neg", magnitude)))
    end
    if ord == 1 then return magnitude:sum(axis, keepdim) end
    if ord == 2 then
        return registry.call("sqrt", registry.call("mul", input, input):sum(axis, keepdim))
    end
    if ord == math.huge then return magnitude:max(axis, keepdim) end
    return registry.call("neg", registry.call("max", registry.call("neg", magnitude), axis, keepdim))
end

function linalg.polar(input)
    local state = require_float_tensor(input, "polar")
    local shape = state.shape
    local rank = #shape
    assert(rank >= 2 and shape[rank - 1] > 0 and shape[rank] > 0,
        "linalg.polar expects a non-empty matrix with at least two dimensions")
    local linalg_main = require("snowmoon.ops.composites.linalg")
    local left, values, right = linalg_main.svd(input)
    local unitary = left:matmul(right)
    local row_axis, column_axis = rank - 1, rank
    local scaled_right = right * values:unsqueeze(rank)
    local hermitian = right:transpose(row_axis, column_axis):matmul(scaled_right)
    return unitary, hermitian
end

function linalg.vander(input, options)
    local state = require_float_tensor(input, "vander")
    assert(#state.shape == 1, "linalg.vander expects a 1D tensor")
    if options == nil then options = {} end
    assert(type(options) == "table", "linalg.vander options must be a table")
    for key in pairs(options) do
        assert(key == "N" or key == "increasing", "unknown linalg.vander option: " .. tostring(key))
    end
    local columns = options.N == nil and state.shape[1] or options.N
    assert(type(columns) == "number" and columns >= 1 and columns < 2^53 and columns % 1 == 0,
        "linalg.vander N must be a positive exact integer")
    local increasing = options.increasing
    if increasing == nil then increasing = false end
    assert(type(increasing) == "boolean", "linalg.vander increasing must be a boolean")
    local format = state.buffer.dtype
    local entries = {}
    for column = 1, columns do
        local exponent = increasing and (column - 1) or (columns - column)
        if exponent == 0 then
            entries[column] = input * 0 + 1
        else
            entries[column] = registry.call("pow", input, exponent)
        end
    end
    return joining.stack(entries, 2)
end

function linalg.matrix_exp(input)
    local state = require_float_tensor(input, "matrix_exp")
    local shape = state.shape
    local rank = #shape
    assert(rank >= 2 and shape[rank - 1] == shape[rank] and shape[rank] > 0,
        "linalg.matrix_exp expects a non-empty square matrix on the trailing two dimensions")
    capture.require_eager("linalg.matrix_exp")
    replay.reject("linalg.matrix_exp")
    local n = shape[rank]
    local batch_shape = {}
    for axis = 1, rank - 2 do batch_shape[axis] = shape[axis] end
    local format = state.buffer.dtype
    local norm = input:abs():max():get()
    local scaling = 0
    local scaled_norm = norm
    while scaled_norm > 0.5 do
        scaling = scaling + 1
        scaled_norm = scaled_norm / 2
    end
    local scaled = input / (2 ^ scaling)
    local linalg_main = require("snowmoon.ops.composites.linalg")
    local result = linalg_main.eye(n, { dtype = format, device = state.buffer.device })
    if #batch_shape > 0 then
        local expanded = {}
        for axis = 1, #batch_shape do expanded[axis] = batch_shape[axis] end
        expanded[#expanded + 1], expanded[#expanded + 2] = n, n
        result = result:expand(expanded)
    end
    local term = result
    for degree = 1, 18 do
        term = term:matmul(scaled) / degree
        result = result + term
    end
    for _ = 1, scaling do result = result:matmul(result) end
    return result
end

function linalg.tensorinv(input, options)
    local state = require_float_tensor(input, "tensorinv")
    local shape = state.shape
    local rank = #shape
    assert(rank >= 2, "linalg.tensorinv expects a tensor with at least two dimensions")
    local ind = 2
    if options ~= nil then
        if type(options) == "number" then
            ind = options
        else
            assert(type(options) == "table", "linalg.tensorinv options must be a number or table")
            for key in pairs(options) do
                assert(key == "ind", "unknown linalg.tensorinv option: " .. tostring(key))
            end
            if options.ind ~= nil then ind = options.ind end
        end
    end
    assert(type(ind) == "number" and ind >= 2 and ind <= rank and ind % 1 == 0,
        "linalg.tensorinv ind must be an exact integer between 2 and the tensor rank")
    local head, tail = {}, {}
    local head_product, tail_product = 1, 1
    for axis = 1, rank do
        local extent = shape[axis]
        assert(extent >= 1, "linalg.tensorinv expects positive dimensions")
        if axis <= ind then
            head[#head + 1] = extent
            head_product = head_product * extent
        else
            tail[#tail + 1] = extent
            tail_product = tail_product * extent
        end
    end
    assert(head_product == tail_product,
        "linalg.tensorinv splits must describe a square matrix")
    local source = layout.is_contiguous(state) and input or input:contiguous()
    local matrix = source:reshape({ head_product, tail_product })
    local inverse = require("snowmoon.ops.composites.linalg").inv(matrix)
    if not layout.is_contiguous(tensor.state(inverse)) then inverse = inverse:contiguous() end
    local result_shape = {}
    for _, extent in ipairs(tail) do result_shape[#result_shape + 1] = extent end
    for _, extent in ipairs(head) do result_shape[#result_shape + 1] = extent end
    return inverse:reshape(result_shape)
end

function linalg.multi_dot(tensors)
    local count = layout.dense_length(tensors, "linalg.multi_dot tensors", tensor.state)
    assert(count >= 2, "linalg.multi_dot requires at least two matrices")
    local dims = {}
    local first = require_float_tensor(tensors[1], "multi_dot")
    local device, format = first.buffer.device, first.buffer.dtype
    for index = 1, count do
        local state = require_float_tensor(tensors[index], "multi_dot")
        assert(#state.shape == 2, "linalg.multi_dot expects two-dimensional matrices")
        assert(state.buffer.device == device and state.buffer.dtype == format,
            "linalg.multi_dot matrices must share device and dtype")
        local rows, columns = state.shape[1], state.shape[2]
        assert(rows >= 1 and columns >= 1, "linalg.multi_dot expects positive dimensions")
        if index == 1 then
            dims[1], dims[2] = rows, columns
        else
            assert(dims[index] == rows,
                "linalg.multi_dot matrix inner dimensions must match")
            dims[index + 1] = columns
        end
    end
    local cost, split = {}, {}
    for index = 1, count do
        cost[index], split[index] = {}, {}
        cost[index][index] = 0
    end
    for span = 2, count do
        for left = 1, count - span + 1 do
            local right = left + span - 1
            local best, best_split = nil, nil
            for middle = left, right - 1 do
                local candidate = cost[left][middle] + cost[middle + 1][right]
                    + dims[left] * dims[middle + 1] * dims[right + 1]
                if best == nil or candidate < best then
                    best, best_split = candidate, middle
                end
            end
            cost[left][right] = best
            split[left][right] = best_split
        end
    end
    local function combine(left, right)
        if left == right then return tensors[left] end
        local middle = split[left][right]
        return combine(left, middle):matmul(combine(middle + 1, right))
    end
    return combine(1, count)
end

function linalg.matrix_norm(input, options)
    local state = require_float_tensor(input, "matrix_norm")
    if options == nil then options = {} end
    assert(type(options) == "table", "linalg.matrix_norm options must be a table")
    for key in pairs(options) do
        assert(key == "ord", "unknown linalg.matrix_norm option: " .. tostring(key))
    end
    local ord = options.ord == nil and "fro" or options.ord
    assert(ord == "fro" or ord == 1 or ord == -1 or ord == math.huge or ord == -math.huge,
        "linalg.matrix_norm ord must be 'fro', 1, -1, inf, or -inf")
    local shape = state.shape
    local rank = #shape
    assert(rank >= 2 and shape[rank - 1] > 0 and shape[rank] > 0,
        "linalg.matrix_norm expects a non-empty trailing matrix")
    local magnitude = registry.call("abs", input)
    if ord == "fro" then
        local squares = registry.call("mul", input, input)
        local row_sums = squares:sum(rank, false)
        local total = row_sums:sum(rank - 1, false)
        return registry.call("sqrt", total)
    end
    if ord == 1 or ord == -1 then
        local sums = magnitude:sum(rank - 1, false)
        if ord == 1 then return sums:max(rank - 1, false) end
        return registry.call("neg", registry.call("max", registry.call("neg", sums), rank - 1, false))
    end
    local sums = magnitude:sum(rank, false)
    if ord == math.huge then return sums:max(rank - 1, false) end
    return registry.call("neg", registry.call("max", registry.call("neg", sums), rank - 1, false))
end

function linalg.cg(matrix, right_hand_side, options)
    capture.require_eager("linalg.cg")
    replay.reject("linalg.cg")
    local matrix_state = require_float_tensor(matrix, "linalg.cg")
    local rhs_state = require_float_tensor(right_hand_side, "linalg.cg")
    assert(#matrix_state.shape == 2 and matrix_state.shape[1] == matrix_state.shape[2]
        and matrix_state.shape[1] > 0, "linalg.cg matrix must be a nonempty square 2D tensor")
    local size = matrix_state.shape[1]
    assert(#rhs_state.shape == 1 and rhs_state.shape[1] == size,
        "linalg.cg right_hand_side must be a vector matching the matrix")
    assert(matrix_state.buffer.device == rhs_state.buffer.device
        and matrix_state.buffer.dtype == rhs_state.buffer.dtype,
        "linalg.cg inputs must share dtype and device")
    if options == nil then options = {} end
    assert(type(options) == "table", "linalg.cg options must be a table")
    for key in pairs(options) do
        assert(key == "max_iterations" or key == "tolerance", "unknown linalg.cg option: " .. tostring(key))
    end
    local max_iterations = options.max_iterations == nil and math.max(1, 4 * size) or options.max_iterations
    assert(type(max_iterations) == "number" and max_iterations >= 1 and max_iterations < 2^53
        and max_iterations % 1 == 0, "linalg.cg max_iterations must be a positive exact integer")
    local tolerance = options.tolerance == nil and 1e-6 or options.tolerance
    assert(type(tolerance) == "number" and tolerance > 0 and tolerance < math.huge,
        "linalg.cg tolerance must be positive and finite")
    local function dot(left, right)
        return (left * right):sum():get()
    end
    local x = tensor.full({ size }, 0, { device = matrix_state.buffer.device, dtype = matrix_state.buffer.dtype })
    local residual = right_hand_side
    local direction = residual
    local residual_squared = dot(residual, residual)
    local rhs_norm = math.sqrt(dot(right_hand_side, right_hand_side))
    if rhs_norm == 0 then return x, 0, 0 end
    local iterations, final_residual = 0, math.sqrt(residual_squared)
    for iteration = 1, max_iterations do
        iterations = iteration
        local product = registry.call("matmul", matrix, direction)
        local denominator = dot(direction, product)
        assert(denominator == denominator and denominator > 0 and denominator < math.huge,
            "linalg.cg matrix must be symmetric positive definite")
        local alpha = residual_squared / denominator
        x = x + direction * alpha
        residual = residual - product * alpha
        local next_squared = dot(residual, residual)
        final_residual = math.sqrt(next_squared)
        if final_residual <= tolerance * rhs_norm then
            residual_squared = next_squared
            break
        end
        local beta = next_squared / residual_squared
        direction = residual + direction * beta
        residual_squared = next_squared
    end
    return x, iterations, final_residual
end

return linalg
