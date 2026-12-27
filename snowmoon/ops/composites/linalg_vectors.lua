-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local einsum = require("snowmoon.ops.composites.einsum")
local replay = require("snowmoon.core.replay")
local joining = require("snowmoon.ops.primitives.concat")
local layout = require("snowmoon.core.layout")
local order = require("snowmoon.ops.primitives.order")
local pad = require("snowmoon.ops.primitives.pad")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local linalg_direct = require("snowmoon.ops.composites.linalg_direct")
local openblas = require("snowmoon.backend.cpu.openblas")

local function direct_level1(left_state, right_state)
    if not openblas then return false end
    if left_state.buffer.device ~= "cpu" or not layout.is_contiguous(left_state) then return false end
    if right_state ~= nil and (right_state.buffer.device ~= "cpu"
        or not layout.is_contiguous(right_state)
        or right_state.buffer.dtype ~= left_state.buffer.dtype) then return false end
    return true
end

local function level1_untracked(...)
    if capture.current() or replay.current() or registry.higher_order() or registry.forward_active() then return false end
    for _, value in ipairs({ ... }) do
        if registry.tracked(value) then return false end
    end
    return true
end

local linalg = {}

local function normalize_axis(value, rank)
    if type(value) == "number" and value % 1 == 0 and value < 0 and math.abs(value) < 2^53 then
        return rank + value + 1
    end
    return value
end

local function require_float_tensor(value, name)
    local state = assert(tensor.state(value), name .. " expects a tensor")
    local format = state.buffer.dtype
    assert(format == "float32" or format == "float64", name .. " supports float32 and float64 tensors")
    return state
end

function linalg.trace(input, options)
    local state = require_float_tensor(input, "trace")
    local shape = state.shape
    assert(#shape >= 2, "trace expects a tensor with at least two dimensions")
    if options == nil then
        assert(shape[#shape - 1] == shape[#shape], "trace requires equal trailing matrix dimensions")
        return einsum("...ii->...", input)
    end
    assert(type(options) == "table", "linalg.trace options must be a table")
    for key in pairs(options) do
        assert(key == "offset" or key == "dim1" or key == "dim2",
            "unknown linalg.trace option: " .. tostring(key))
    end
    local offset = options.offset == nil and 0 or options.offset
    assert(type(offset) == "number" and offset > -2^53 and offset < 2^53 and offset % 1 == 0,
        "linalg.trace offset must be an exact integer")
    if options.dim1 ~= nil or options.dim2 ~= nil then
        assert(options.dim1 ~= nil and options.dim2 ~= nil,
            "linalg.trace dim1 and dim2 must be provided together")
        local diagonal = linalg.diagonal(input, { offset = offset, dim1 = options.dim1, dim2 = options.dim2 })
        return diagonal:sum(#diagonal:shape(), false)
    end
    if offset == 0 and shape[#shape - 1] == shape[#shape] then return einsum("...ii->...", input) end
    local diagonal = linalg.diagonal(input, { offset = offset })
    return diagonal:sum(#diagonal:shape(), false)
end

function linalg.diag_embed(input, options)
    local state = require_float_tensor(input, "diag_embed")
    if options == nil then options = {} end
    assert(type(options) == "table", "linalg.diag_embed options must be a table")
    for key in pairs(options) do
        assert(key == "offset" or key == "dim1" or key == "dim2",
            "unknown linalg.diag_embed option: " .. tostring(key))
    end
    local offset = options.offset == nil and 0 or options.offset
    assert(type(offset) == "number" and offset > -2^53 and offset < 2^53 and offset % 1 == 0,
        "linalg.diag_embed offset must be an exact integer")
    local rank = #state.shape
    assert(rank >= 1 and state.shape[rank] > 0, "linalg.diag_embed expects a nonempty vector on the last axis")
    local output_rank = rank + 1
    local dim1, dim2 = options.dim1, options.dim2
    if dim1 == nil and dim2 == nil then
        dim1, dim2 = rank, output_rank
    else
        assert(dim1 ~= nil and dim2 ~= nil,
            "linalg.diag_embed dim1 and dim2 must be provided together")
        dim1, dim2 = normalize_axis(dim1, output_rank), normalize_axis(dim2, output_rank)
        assert(type(dim1) == "number" and dim1 >= 1 and dim1 <= output_rank and dim1 % 1 == 0
            and type(dim2) == "number" and dim2 >= 1 and dim2 <= output_rank and dim2 % 1 == 0
            and dim1 ~= dim2, "linalg.diag_embed dim1 and dim2 must be distinct valid one-based axes")
    end
    local length = state.shape[rank]
    local batch_rank = rank - 1
    local batches = 1
    for axis = 1, batch_rank do batches = batches * state.shape[axis] end
    local size = length + math.abs(offset)
    assert(size * size < 2^51, "linalg.diag_embed matrix exceeds the tensor allocation range")
    local start_row = math.max(1, 1 - offset)
    local before = start_row - 1
    local after = size - before - length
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
    local mask
    if batches > 0 then
        local probe = padded:reshape({ batches, size }):select(1, 1)
        local zeros = probe * 0
        local iota = order.argsort(zeros, 1):cast(state.buffer.dtype)
        local rows, columns = iota:unsqueeze(2), iota:unsqueeze(1)
        mask = registry.call("eq", registry.call("sub", columns, rows), offset):cast(state.buffer.dtype)
    else
        capture.require_eager("linalg.diag_embed with an empty batch")
        local values = {}
        for _ = 1, size * size do values[#values + 1] = 0 end
        for index = 1, length do
            local row = before + index
            values[(row - 1) * size + row + offset] = 1
        end
        mask = tensor.new(values, { size, size },
            { device = state.buffer.device, dtype = state.buffer.dtype })
    end
    local expanded = padded:reshape({ batches, size, 1 })
    local result = expanded * mask
    result = result:reshape({ batches, size, size })
    local shape = {}
    for axis = 1, batch_rank do shape[axis] = state.shape[axis] end
    shape[#shape + 1], shape[#shape + 2] = size, size
    result = result:reshape(shape)
    if dim1 ~= rank or dim2 ~= output_rank then
        local order = {}
        local batch_position = 0
        for axis = 1, output_rank do
            if axis == dim1 then
                order[axis] = rank
            elseif axis == dim2 then
                order[axis] = output_rank
            else
                batch_position = batch_position + 1
                order[axis] = batch_position
            end
        end
        result = result:permute(order)
    end
    return result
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
    dim = normalize_axis(dim, rank)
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
        assert(key == "offset" or key == "dim1" or key == "dim2",
            "unknown linalg.diagonal option: " .. tostring(key))
    end
    local offset = options.offset == nil and 0 or options.offset
    assert(type(offset) == "number" and offset > -2^53 and offset < 2^53 and offset % 1 == 0,
        "linalg.diagonal offset must be an exact integer")
    local shape = state.shape
    local rank = #shape
    assert(rank >= 2, "linalg.diagonal expects a matrix with at least two dimensions")
    local dim1, dim2 = options.dim1, options.dim2
    if dim1 == nil and dim2 == nil then
        dim1, dim2 = rank - 1, rank
    else
        assert(dim1 ~= nil and dim2 ~= nil,
            "linalg.diagonal dim1 and dim2 must be provided together")
        dim1, dim2 = normalize_axis(dim1, rank), normalize_axis(dim2, rank)
        assert(type(dim1) == "number" and dim1 >= 1 and dim1 <= rank and dim1 % 1 == 0
            and type(dim2) == "number" and dim2 >= 1 and dim2 <= rank and dim2 % 1 == 0
            and dim1 ~= dim2, "linalg.diagonal dim1 and dim2 must be distinct valid one-based axes")
    end
    local rows, columns = shape[dim1], shape[dim2]
    assert(rows > 0 and columns > 0, "linalg.diagonal expects a non-empty matrix")
    local order, batch_shape = {}, {}
    for axis = 1, rank do
        if axis ~= dim1 and axis ~= dim2 then
            order[#order + 1] = axis
            batch_shape[#batch_shape + 1] = shape[axis]
        end
    end
    order[#order + 1], order[#order + 2] = dim1, dim2
    local work = input
    if dim1 ~= rank - 1 or dim2 ~= rank then work = input:permute(order) end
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
        local entry = work:select(rank - 1, row):select(rank - 1, row + offset)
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
    local valid_ord = type(ord) == "number" and ord == ord
        and (math.abs(ord) < math.huge or ord == math.huge or ord == -math.huge)
    assert(valid_ord, "linalg.vector_norm ord must be 0, a finite number, inf, or -inf")
    local axis = options.axis
    local keepdim = options.keepdim
    if keepdim == nil then keepdim = false end
    assert(type(keepdim) == "boolean", "linalg.vector_norm keepdim must be a boolean")
    if type(axis) == "table" then
        assert(#axis > 0, "linalg.vector_norm axis array must not be empty")
        local normalized = {}
        local seen = {}
        for key in pairs(axis) do
            assert(type(key) == "number" and key >= 1 and key <= #axis and key % 1 == 0,
                "linalg.vector_norm axis must be a dense array of valid one-based axes")
        end
        for index = 1, #axis do
            local extent = normalize_axis(axis[index], #state.shape)
            assert(type(extent) == "number" and extent >= 1 and extent <= #state.shape
                and extent % 1 == 0 and not seen[extent],
                "linalg.vector_norm axis must contain unique valid one-based axes")
            seen[extent] = true
            normalized[index] = extent
        end
        axis = normalized
    elseif axis ~= nil then
        axis = normalize_axis(axis, #state.shape)
        assert(type(axis) == "number" and axis >= 1 and axis <= #state.shape and axis % 1 == 0,
            "linalg.vector_norm axis must be a valid one-based axis")
    elseif keepdim then
        error("linalg.vector_norm keepdim requires axis", 0)
    end
    local reduce_axis = axis
    if axis == nil and (ord == 1 or ord == 2) and direct_level1(state) and level1_untracked(input) then
        local norm = ord == 2 and openblas.nrm2 or openblas.asum
        local value = norm(state.buffer.dtype, state.buffer.data, state.offset, state.count)
        if value ~= nil then
            return tensor.new({ value }, {}, { device = "cpu", dtype = state.buffer.dtype })
        end
    end
    if type(axis) == "number" and axis == #state.shape and not keepdim
        and (ord == 1 or ord == 2) and direct_level1(state) and level1_untracked(input) then
        local rank, rows = #state.shape, 1
        for index = 1, #state.shape - 1 do rows = rows * state.shape[index] end
        local width = state.shape[rank]
        local values, valid = {}, true
        local norm = ord == 2 and openblas.nrm2 or openblas.asum
        for row = 0, rows - 1 do
            local offset = state.offset + row * width
            local value = norm(state.buffer.dtype, state.buffer.data, offset, width)
            if value == nil then valid = false break end
            values[row + 1] = value
        end
        if valid then
            local shape = {}
            for index = 1, rank - 1 do shape[index] = state.shape[index] end
            return tensor.new(values, shape, { device = "cpu", dtype = state.buffer.dtype })
        end
    end
    local magnitude = registry.call("abs", input)
    if axis == nil then
        if ord == 0 then
            local nonzero = registry.call("sub", 1, registry.call("eq", input, 0))
            return nonzero:sum():cast(state.buffer.dtype)
        end
        if ord == 1 then return magnitude:sum() end
        if ord == 2 then
            return registry.call("sqrt", registry.call("mul", input, input):sum())
        end
        if ord == math.huge then return magnitude:max() end
        if ord == -math.huge then
            return registry.call("neg", registry.call("max", registry.call("neg", magnitude)))
        end
        return registry.call("pow", registry.call("pow", magnitude, ord):sum(), 1 / ord)
    end
    if ord == 0 then
        local nonzero = registry.call("sub", 1, registry.call("eq", input, 0))
        return nonzero:sum(reduce_axis, keepdim):cast(state.buffer.dtype)
    end
    if ord == 1 then return magnitude:sum(reduce_axis, keepdim) end
    if ord == 2 then
        return registry.call("sqrt", registry.call("mul", input, input):sum(reduce_axis, keepdim))
    end
    if ord == math.huge then return magnitude:max(reduce_axis, keepdim) end
    if ord == -math.huge then
        return registry.call("neg", registry.call("max", registry.call("neg", magnitude), reduce_axis, keepdim))
    end
    return registry.call("pow",
        registry.call("pow", magnitude, ord):sum(reduce_axis, keepdim), 1 / ord)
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

local function matrix_identity(input, n, format)
    local rank = #tensor.state(input).shape
    local row_axis, column_axis = rank - 1, rank
    local probe = input:select(column_axis, 1)
    local zeros = probe * 0
    local iota = order.argsort(zeros, row_axis):cast(format)
    return iota:unsqueeze(column_axis):eq(iota:unsqueeze(row_axis)):cast(format)
end

function linalg.matrix_exp(input, options)
    local state = require_float_tensor(input, "matrix_exp")
    local shape = state.shape
    local rank = #shape
    assert(rank >= 2 and shape[rank - 1] == shape[rank] and shape[rank] > 0,
        "linalg.matrix_exp expects a non-empty square matrix on the trailing two dimensions")
    if options == nil then options = {} end
    assert(type(options) == "table", "linalg.matrix_exp options must be a table")
    for key in pairs(options) do
        assert(key == "scaling" or key == "degree", "unknown linalg.matrix_exp option: " .. tostring(key))
    end
    local explicit_scaling = options.scaling
    if explicit_scaling ~= nil then
        assert(type(explicit_scaling) == "number" and explicit_scaling >= 0 and explicit_scaling < 2^53
            and explicit_scaling % 1 == 0,
            "linalg.matrix_exp scaling must be a non-negative exact integer")
    end
    local degree_limit = options.degree == nil and 18 or options.degree
    assert(type(degree_limit) == "number" and degree_limit >= 0 and degree_limit < 2^53
        and degree_limit % 1 == 0, "linalg.matrix_exp degree must be a non-negative exact integer")
    local format = state.buffer.dtype
    local scaling = explicit_scaling
    if scaling == nil then
        capture.require_eager("linalg.matrix_exp")
        replay.reject("linalg.matrix_exp")
        local norm = input:abs():max():get()
        scaling = 0
        local scaled_norm = norm
        while scaled_norm > 0.5 do
            scaling = scaling + 1
            scaled_norm = scaled_norm / 2
        end
    end
    local scaled = input / (2 ^ scaling)
    local result = matrix_identity(input, shape[rank], format)
    local term = result
    for degree = 1, degree_limit do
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

local function induced_norm(state, ord, keepdim)
    local shape, rank = state.shape, #state.shape
    local rows, columns, batches = shape[rank - 1], shape[rank], 1
    for axis = 1, rank - 2 do batches = batches * shape[axis] end
    local by_column = ord == 1 or ord == -1
    local outer, inner = by_column and columns or rows, by_column and rows or columns
    local outer_stride, inner_stride = by_column and 1 or columns, by_column and columns or 1
    local values, data = {}, state.buffer.data
    for batch = 0, batches - 1 do
        local base = state.offset + batch * rows * columns
        local summary = ord > 0 and 0 or math.huge
        for group = 0, outer - 1 do
            local start, sum = base + group * outer_stride, 0
            for index = 0, inner - 1 do sum = sum + math.abs(data[start + index * inner_stride]) end
            if sum ~= sum or sum == math.huge then return nil end
            if ord > 0 then summary = math.max(summary, sum) else summary = math.min(summary, sum) end
        end
        values[batch + 1] = summary
    end
    local out_shape = {}
    for axis = 1, rank - 2 do out_shape[axis] = shape[axis] end
    if keepdim then out_shape[rank - 1], out_shape[rank] = 1, 1 end
    return tensor.new(values, out_shape, { device = "cpu", dtype = state.buffer.dtype })
end

function linalg.matrix_norm(input, options)
    local state = require_float_tensor(input, "matrix_norm")
    if options == nil then options = {} end
    assert(type(options) == "table", "linalg.matrix_norm options must be a table")
    for key in pairs(options) do
        assert(key == "ord" or key == "keepdim" or key == "dim",
            "unknown linalg.matrix_norm option: " .. tostring(key))
    end
    local ord = options.ord == nil and "fro" or options.ord
    assert(ord == "fro" or ord == "nuc" or ord == 1 or ord == -1 or ord == 2 or ord == -2
        or ord == math.huge or ord == -math.huge,
        "linalg.matrix_norm ord must be 'fro', 'nuc', 1, -1, 2, -2, inf, or -inf")
    local keepdim = options.keepdim
    if keepdim == nil then keepdim = false end
    assert(type(keepdim) == "boolean", "linalg.matrix_norm keepdim must be a boolean")
    local shape = state.shape
    local rank = #shape
    assert(rank >= 2, "linalg.matrix_norm expects at least two dimensions")
    local dim1, dim2 = rank - 1, rank
    if options.dim ~= nil then
        local dim = options.dim
        assert(type(dim) == "table" and #dim == 2,
            "linalg.matrix_norm dim must be a dense array of two axes")
        for key in pairs(dim) do
            assert(type(key) == "number" and key >= 1 and key <= 2 and key % 1 == 0,
                "linalg.matrix_norm dim must be a dense array of two axes")
        end
        dim1, dim2 = normalize_axis(dim[1], rank), normalize_axis(dim[2], rank)
        assert(type(dim1) == "number" and dim1 >= 1 and dim1 <= rank and dim1 % 1 == 0
            and type(dim2) == "number" and dim2 >= 1 and dim2 <= rank and dim2 % 1 == 0
            and dim1 ~= dim2, "linalg.matrix_norm dim must contain two distinct valid one-based axes")
    end
    assert(shape[dim1] > 0 and shape[dim2] > 0,
        "linalg.matrix_norm expects a non-empty trailing matrix")
    local source, restore = input, nil
    if dim1 ~= rank - 1 or dim2 ~= rank then
        local order = {}
        for axis = 1, rank do
            if axis ~= dim1 and axis ~= dim2 then order[#order + 1] = axis end
        end
        order[#order + 1], order[#order + 2] = dim1, dim2
        source = input:permute(order)
        restore = {}
        local position = 0
        for axis = 1, rank do
            if axis == dim1 then restore[axis] = rank - 1
            elseif axis == dim2 then restore[axis] = rank
            else
                position = position + 1
                restore[axis] = position
            end
        end
    end
    local function finish(value)
        if keepdim and restore then return value:permute(restore) end
        return value
    end
    if ord == "nuc" or ord == 2 or ord == -2 then
        local linalg_main = require("snowmoon.ops.composites.linalg")
        local values = linalg_main.svdvals(source)
        local singular_axis = rank - 1
        local result
        if ord == "nuc" then
            result = values:sum(singular_axis, keepdim)
        elseif ord == 2 then
            result = values:max(singular_axis, keepdim)
        else
            result = values:min(singular_axis, keepdim)
        end
        if keepdim then result = result:unsqueeze(rank) end
        return finish(result)
    end
    if restore == nil and (ord == 1 or ord == -1 or ord == math.huge or ord == -math.huge)
        and direct_level1(state) and level1_untracked(input) then
        local result = induced_norm(state, ord, keepdim)
        if result ~= nil then return result end
    end
    local magnitude = registry.call("abs", source)
    if ord == "fro" then
        if restore == nil and direct_level1(state) and level1_untracked(input) then
            local batches, block = 1, shape[dim1] * shape[dim2]
            for axis = 1, rank - 2 do batches = batches * shape[axis] end
            local values, valid = {}, true
            for batch = 0, batches - 1 do
                local value = openblas.nrm2(state.buffer.dtype, state.buffer.data,
                    state.offset + batch * block, block)
                if value == nil then valid = false break end
                values[batch + 1] = value
            end
            if valid then
                local out_shape = {}
                for axis = 1, rank - 2 do out_shape[axis] = shape[axis] end
                if keepdim then out_shape[rank - 1], out_shape[rank] = 1, 1 end
                return tensor.new(values, out_shape, { device = "cpu", dtype = state.buffer.dtype })
            end
        end
        local squares = registry.call("mul", source, source)
        local row_sums = squares:sum(rank, keepdim)
        local total = row_sums:sum(rank - 1, keepdim)
        return finish(registry.call("sqrt", total))
    end
    if ord == 1 or ord == -1 then
        local sums = magnitude:sum(rank - 1, keepdim)
        local reduce_axis = keepdim and rank or rank - 1
        if ord == 1 then return finish(sums:max(reduce_axis, keepdim)) end
        return finish(registry.call("neg", registry.call("max", registry.call("neg", sums), reduce_axis, keepdim)))
    end
    local sums = magnitude:sum(rank, keepdim)
    if ord == math.huge then return finish(sums:max(rank - 1, keepdim)) end
    return finish(registry.call("neg", registry.call("max", registry.call("neg", sums), rank - 1, keepdim)))
end

function linalg.outer(left, right)
    local left_state = require_float_tensor(left, "outer")
    local right_state = require_float_tensor(right, "outer")
    assert(#left_state.shape == 1 and #right_state.shape == 1, "outer expects two 1D tensors")
    return einsum("i,j->ij", left, right)
end

function linalg.dot(left, right)
    local left_state = require_float_tensor(left, "dot")
    local right_state = require_float_tensor(right, "dot")
    assert(#left_state.shape == 1 and #right_state.shape == 1, "dot expects two 1D tensors")
    assert(left_state.shape[1] == right_state.shape[1], "dot tensors must have matching lengths")
    if direct_level1(left_state, right_state) and level1_untracked(left, right) then
        local value = openblas.dot(left_state.buffer.dtype, left_state.buffer.data, left_state.offset,
            right_state.buffer.data, right_state.offset, left_state.count)
        if value ~= nil then
            return tensor.new({ value }, {}, { device = "cpu", dtype = left_state.buffer.dtype })
        end
    end
    return einsum("i,i->", left, right)
end

function linalg.vecdot(left, right, options)
    local left_state = require_float_tensor(left, "linalg.vecdot")
    local right_state = require_float_tensor(right, "linalg.vecdot")
    assert(left_state.buffer.device == right_state.buffer.device
        and left_state.buffer.dtype == right_state.buffer.dtype,
        "linalg.vecdot operands must share device and dtype")
    assert(layout.same_shape(left_state.shape, right_state.shape),
        "linalg.vecdot operands must have matching shapes")
    local rank = #left_state.shape
    assert(rank >= 1, "linalg.vecdot expects at least one dimension")
    if options == nil then options = {} end
    assert(type(options) == "table", "linalg.vecdot options must be a table")
    for key in pairs(options) do
        assert(key == "axis" or key == "keepdim", "unknown linalg.vecdot option: " .. tostring(key))
    end
    local axis = options.axis == nil and rank or normalize_axis(options.axis, rank)
    assert(type(axis) == "number" and axis >= 1 and axis <= rank and axis % 1 == 0,
        "linalg.vecdot axis must be a valid one-based axis")
    local keepdim = options.keepdim
    if keepdim == nil then keepdim = false end
    assert(type(keepdim) == "boolean", "linalg.vecdot keepdim must be a boolean")
    if axis == rank and not keepdim and direct_level1(left_state, right_state) and level1_untracked(left, right) then
        local rows = 1
        for index = 1, rank - 1 do rows = rows * left_state.shape[index] end
        local width = left_state.shape[rank]
        local values, valid = {}, true
        for row = 0, rows - 1 do
            local value = openblas.dot(left_state.buffer.dtype, left_state.buffer.data,
                left_state.offset + row * width, right_state.buffer.data, right_state.offset + row * width, width)
            if value == nil then valid = false break end
            values[row + 1] = value
        end
        if valid then
            local shape = {}
            for index = 1, rank - 1 do shape[index] = left_state.shape[index] end
            return tensor.new(values, shape, { device = "cpu", dtype = left_state.buffer.dtype })
        end
    end
    return registry.call("sum", registry.call("mul", left, right), axis, keepdim)
end

function linalg.matrix_transpose(input)
    local state = assert(tensor.state(input), "linalg.matrix_transpose expects a tensor")
    local rank = #state.shape
    assert(rank >= 2, "linalg.matrix_transpose expects at least two dimensions")
    return registry.call("transpose", input, rank - 1, rank)
end

local function prefix_compatible(shape, prefix, batch_shape)
    if prefix > #batch_shape then return false end
    for axis = 1, #batch_shape do
        local rhs_dimension = axis <= #batch_shape - prefix and 1
            or shape[axis - (#batch_shape - prefix)]
        if rhs_dimension ~= batch_shape[axis] and rhs_dimension ~= 1 then return false end
    end
    return true
end

local function broadcast_rhs(state, batch_shape, n, right_hand_side, name, matrix_only)
    local rhs = assert(tensor.state(right_hand_side), name .. " expects a tensor right-hand side")
    assert(rhs.buffer.dtype == "float32" or rhs.buffer.dtype == "float64",
        name .. " supports float32 and float64 tensors")
    assert(rhs.buffer.device == state.buffer.device and rhs.buffer.dtype == state.buffer.dtype,
        name .. " matrix and right-hand side must share a device and dtype")
    local shape = rhs.shape
    local rank = #shape
    local b = #batch_shape
    local vector_core = not matrix_only and rank >= 1 and shape[rank] == n
    local matrix_core = rank >= 2 and shape[rank - 1] == n
    local vector_ok = vector_core and prefix_compatible(shape, rank - 1, batch_shape)
    local matrix_ok = matrix_core and prefix_compatible(shape, rank - 2, batch_shape)
    local vector
    if rank == b + 1 and vector_core and prefix_compatible(shape, rank - 1, batch_shape) then
        vector = true
    elseif rank == b + 2 and matrix_core and prefix_compatible(shape, rank - 2, batch_shape) then
        vector = false
    elseif matrix_ok then
        vector = false
    elseif vector_ok then
        vector = true
    elseif (rank == 1 or rank == b + 1) and not vector_core then
        error(name .. " right-hand side matrix dimension must match the matrix", 0)
    elseif rank == b + 2 and not matrix_core then
        error(name .. " right-hand side matrix dimension must match the matrix", 0)
    elseif (vector_core or matrix_core) and (rank == 1 or rank <= b + 2) then
        error(name .. " right-hand side batch dimensions must match the matrix", 0)
    else
        error(name .. " right-hand side must be a vector or matrix matching the matrix batch dimensions", 0)
    end
    local prefix = vector and rank - 1 or rank - 2
    local width = vector and 1 or shape[rank]
    if vector then
        assert(shape[rank] == n, name .. " right-hand side matrix dimension must match the matrix")
    else
        assert(shape[rank - 1] == n, name .. " right-hand side matrix dimension must match the matrix")
    end
    local target = {}
    for axis = 1, b do target[axis] = batch_shape[axis] end
    target[b + 1] = n
    if not vector then target[b + 2] = width end
    local need_expand = prefix < b
    for axis = 1, b do
        local rhs_dimension = axis <= b - prefix and 1 or shape[axis - (b - prefix)]
        assert(rhs_dimension == batch_shape[axis] or rhs_dimension == 1,
            name .. " right-hand side batch dimensions must match the matrix")
        if rhs_dimension ~= batch_shape[axis] then need_expand = true end
    end
    local expanded = right_hand_side
    if need_expand then expanded = expanded:expand(target) end
    return expanded, tensor.state(expanded), vector, width
end

local function square_arguments(matrix, right_hand_side, name)
    local state = require_float_tensor(matrix, name)
    local shape = state.shape
    local rank = #shape
    assert(rank >= 2 and shape[rank - 1] == shape[rank],
        name .. " expects a square matrix on the trailing two dimensions")
    local n = shape[rank]
    assert(n > 0, name .. " expects a non-empty matrix")
    local batch_shape = {}
    for axis = 1, rank - 2 do
        assert(shape[axis] > 0, name .. " batch dimensions must be positive")
        batch_shape[axis] = shape[axis]
    end
    if right_hand_side == nil then return state, n, batch_shape end
    local expanded, rhs, vector, width = broadcast_rhs(state, batch_shape, n, right_hand_side, name)
    return state, n, batch_shape, rhs, vector, width, expanded
end
linalg._square_arguments = square_arguments
linalg._broadcast_rhs = broadcast_rhs

local function upper_option(options, name)
    if options == nil then options = {} end
    assert(type(options) == "table", name .. " options must be a table")
    local refine = 0
    for key in pairs(options) do
        assert(key == "upper" or (key == "refine" and name == "linalg.cholesky_solve"),
            "unknown " .. name .. " option: " .. tostring(key))
    end
    local upper = options.upper
    if upper == nil then upper = false end
    assert(type(upper) == "boolean", name .. " upper must be a boolean")
    if name == "linalg.cholesky_solve" and options.refine ~= nil then
        refine = options.refine
        assert(type(refine) == "number" and refine >= 0 and refine < 2^53 and refine % 1 == 0,
            "linalg.cholesky_solve refine must be a non-negative exact integer")
    end
    return upper, refine
end

function linalg.cholesky_solve(matrix, right_hand_side, options)
    local state, n, batch_shape, rhs_state, vector, width, expanded =
        square_arguments(matrix, right_hand_side, "linalg.cholesky_solve")
    local upper, refine = upper_option(options, "linalg.cholesky_solve")
    local direct = linalg_direct.cholesky_solve(matrix, right_hand_side, state, rhs_state, n,
        batch_shape, vector, width, expanded, upper, refine)
    if direct ~= nil then return direct end
    local linalg_main = require("snowmoon.ops.composites.linalg")
    local factor = linalg_main.cholesky(matrix, { upper = upper })
    local rank = #state.shape
    local transpose = factor:transpose(rank - 1, rank)
    local function factor_solve(rhs)
        if upper then
            local intermediate = linalg_main.solve_triangular(transpose, rhs, { upper = false })
            return linalg_main.solve_triangular(factor, intermediate, { upper = true })
        end
        local intermediate = linalg_main.solve_triangular(factor, rhs, { upper = false })
        return linalg_main.solve_triangular(transpose, intermediate, { upper = true })
    end
    local solution = factor_solve(right_hand_side)
    if refine > 0 then
        local expanded_rhs, _, vector_rhs = broadcast_rhs(
            state, batch_shape, n, right_hand_side, "linalg.cholesky_solve")
        for _ = 1, refine do
            local predicted
            if vector_rhs then
                predicted = matrix:matmul(solution:unsqueeze(#batch_shape + 2)):squeeze(#batch_shape + 2)
            else
                predicted = matrix:matmul(solution)
            end
            solution = solution + factor_solve(expanded_rhs - predicted)
        end
    end
    return solution
end

function linalg.cholesky_inverse(factor, options)
    local state, n, batch_shape = square_arguments(factor, nil, "linalg.cholesky_inverse")
    local upper = upper_option(options, "linalg.cholesky_inverse")
    local direct_inverse = linalg_direct.cholesky_inverse(factor, state, n, batch_shape, upper)
    if direct_inverse ~= nil then return direct_inverse end
    local linalg_main = require("snowmoon.ops.composites.linalg")
    local identity = matrix_identity(factor, n, state.buffer.dtype)
    local rank = #state.shape
    local inverse_factor = linalg_main.solve_triangular(factor, identity, { upper = upper })
    local transpose = inverse_factor:transpose(rank - 1, rank)
    if upper then return inverse_factor:matmul(transpose) end
    return transpose:matmul(inverse_factor)
end

function linalg.cov(input, options)
    local state = require_float_tensor(input, "cov")
    local shape, rank = state.shape, #state.shape
    assert(rank <= 2, "linalg.cov expects a scalar, 1D, or 2D tensor")
    if options == nil then options = {} end
    assert(type(options) == "table", "linalg.cov options must be a table")
    for key in pairs(options) do
        assert(key == "correction" or key == "fweights" or key == "aweights",
            "unknown linalg.cov option: " .. tostring(key))
    end
    local correction = options.correction == nil and 1 or options.correction
    assert(type(correction) == "number" and correction >= 0 and correction < 2^53
        and correction % 1 == 0, "linalg.cov correction must be a non-negative exact integer")
    local variables, observations
    local X
    if rank == 0 then
        variables, observations, X = 1, 1, input:reshape({ 1, 1 })
    elseif rank == 1 then
        variables, observations = 1, shape[1]
        X = input:contiguous():reshape({ 1, observations })
    else
        variables, observations, X = shape[1], shape[2], input
    end
    assert(variables >= 1 and observations >= 1,
        "linalg.cov requires non-empty variables and observations")
    local format, device = state.buffer.dtype, state.buffer.device
    local function weight_vector(value, name, integer)
        local weight = assert(tensor.state(value), "linalg.cov " .. name .. " must be a tensor")
        assert(weight.buffer.device == device, "linalg.cov " .. name .. " must share the input device")
        if integer then
            assert(dtype.is_integer(weight.buffer.dtype), "linalg.cov fweights must have an integer dtype")
        else
            assert(weight.buffer.dtype == format, "linalg.cov aweights must match the input dtype")
        end
        assert(#weight.shape == 1 and weight.shape[1] == observations,
            "linalg.cov " .. name .. " must have shape {" .. observations .. "}")
        if not capture.current() and not replay.current() then
            assert(value:min():get() >= 0, "linalg.cov " .. name .. " must be non-negative")
        end
        return integer and registry.call("cast", value, format) or value
    end
    local numerator, denominator
    if options.fweights == nil and options.aweights == nil then
        local centered = X - X:mean(2, true)
        numerator = registry.call("matmul", centered, centered:transpose(1, 2))
        denominator = math.max(0, observations - correction)
    else
        local fweights = options.fweights ~= nil and weight_vector(options.fweights, "fweights", true) or nil
        local aweights = options.aweights ~= nil and weight_vector(options.aweights, "aweights", false) or nil
        local weights = fweights and aweights and registry.call("mul", fweights, aweights) or fweights or aweights
        local total = weights:sum()
        if not capture.current() and not replay.current() then
            assert(total:get() > 0, "linalg.cov requires positive total weight")
        end
        local weighted_a = aweights and registry.call("mul", weights, aweights):sum() or total
        local raw_denominator = total - (weighted_a / total) * correction
        denominator = registry.call("where", registry.call("lt", raw_denominator, 0), 0, raw_denominator)
        local shaped_weights = weights:reshape({ 1, observations })
        local weighted = registry.call("mul", X, shaped_weights)
        local centered = X - weighted:sum(2, true) / total
        numerator = registry.call("matmul", registry.call("mul", centered, shaped_weights),
            centered:transpose(1, 2))
    end
    local result = numerator / denominator
    if rank <= 1 then return result:contiguous():reshape({}) end
    return result
end

function linalg.corrcoef(input)
    local covariance = linalg.cov(input)
    local state = tensor.state(covariance)
    if #state.shape == 0 then
        local magnitude = registry.call("sqrt", registry.call("mul", covariance, covariance))
        return covariance / magnitude
    end
    local diagonal = linalg.diagonal(covariance)
    local standard = registry.call("sqrt", registry.call("abs", diagonal))
    local size = tensor.state(diagonal).shape[1]
    local denominator = registry.call("mul", standard:reshape({ size, 1 }), standard:reshape({ 1, size }))
    local result = covariance / denominator
    local lower = registry.call("lt", result, -1)
    local upper = registry.call("lt", 1, result)
    return registry.call("where", upper, 1, registry.call("where", lower, -1, result))
end

return linalg
